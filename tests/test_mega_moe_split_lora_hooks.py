"""GPU regression tests for opt-in FP8/FP4 MegaMoE split-LoRA, SiTU, and POST_DOWN hooks."""

import math
import os
import socket
import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

import deep_gemm
from deep_gemm.mega import RouteWeightMode, SymmBuffer
from deep_gemm.mega.local import LocalPlan
from deep_gemm.utils import (
    cast_back_from_fp4,
    per_token_cast_to_fp4,
    per_token_cast_to_fp8,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def single_rank_group():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("SM100/SM103 CUDA GPU required")
    created = False
    if not dist.is_initialized():
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(_free_port())
        dist.init_process_group(backend="nccl", rank=0, world_size=1)
        created = True
    group = dist.group.WORLD
    yield group
    if created and dist.is_initialized():
        dist.destroy_process_group()


def _cast_weights_to_fp4(weights: torch.Tensor):
    num_experts, m, k = weights.shape
    q = torch.empty((num_experts, m, k // 2), dtype=torch.int8, device="cuda")
    sf = torch.empty((num_experts, m, k // 32), dtype=torch.float32, device="cuda")
    for e in range(num_experts):
        q[e], sf[e] = per_token_cast_to_fp4(weights[e], use_ue8m0=True, gran_k=32)
    sf = deep_gemm.transform_sf_into_required_layout(sf, m, k, (1, 32), num_experts)
    return q, sf


def _cast_backward_weights(weights: torch.Tensor):
    num_experts, m, k = weights.shape
    q = torch.empty((num_experts, m, k // 2), dtype=torch.int8, device="cuda")
    sf = torch.empty((num_experts, m, k // 32), dtype=torch.float32, device="cuda")
    for e in range(num_experts):
        q[e], sf[e] = per_token_cast_to_fp4(weights[e], use_ue8m0=True, gran_k=32)
    return q.view(torch.float8_e4m3fn), sf


def _dequant_weights_bf16(weights: torch.Tensor) -> torch.Tensor:
    num_experts, m, k = weights.shape
    out = torch.empty((num_experts, m, k), dtype=torch.bfloat16, device="cuda")
    for e in range(num_experts):
        q, sf = per_token_cast_to_fp4(weights[e], use_ue8m0=True, gran_k=32)
        out[e] = cast_back_from_fp4(q, sf, use_ue8m0=True, gran_k=32).bfloat16()
    return out


def _make_problem(group, *, activation='swiglu', num_tokens=64, num_experts=4, num_topk=2, hidden=512, intermediate=256, seed=42):
    torch.manual_seed(seed)
    buf = SymmBuffer(
        group, num_experts, num_tokens, num_topk, hidden, intermediate,
        mma_type='fp8xfp4', activation=activation,
    )
    x_bf16 = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device='cuda') * 0.25
    x_fp8, x_sf = per_token_cast_to_fp8(x_bf16, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
    # Deterministic balanced routing
    topk_idx = torch.zeros((num_tokens, num_topk), dtype=torch.int32, device='cuda')
    for t in range(num_tokens):
        for k in range(num_topk):
            topk_idx[t, k] = (t + k) % num_experts
    topk_weights = (torch.rand((num_tokens, num_topk), dtype=torch.float32, device='cuda') * 0.6 + 0.2)
    l1_bf16 = torch.randn((num_experts, 2 * intermediate, hidden), dtype=torch.bfloat16, device='cuda') * 0.15
    l2_bf16 = torch.randn((num_experts, hidden, intermediate), dtype=torch.bfloat16, device='cuda') * 0.15
    l1_fp4 = _cast_weights_to_fp4(l1_bf16)
    l2_fp4 = _cast_weights_to_fp4(l2_bf16)
    tl1, tl2 = deep_gemm.transform_weights_for_mega_moe(l1_fp4, l2_fp4, activation=activation)
    bwd_l1 = _cast_backward_weights(l1_bf16)
    bwd_l2 = _cast_backward_weights(l2_bf16)
    w13_weights = (
        bwd_l1[0].view(2 * num_experts, intermediate, hidden // 2),
        bwd_l1[1].view(2 * num_experts, intermediate, hidden // 32),
    )
    block_m = deep_gemm._C.get_block_m_for_mega_moe(
        1, num_experts, buf.num_max_tokens_per_rank, num_tokens, num_topk, 'fp8xfp4'
    )
    pool_rows = buf.token_src_metadata.size(0)
    # Build local plan and inspect expert counts + pool layout
    buf.x[:num_tokens].copy_(x_fp8)
    buf.x_sf[:num_tokens].copy_(x_sf)
    buf.topk_idx[:num_tokens].copy_(topk_idx)
    buf.topk_weights[:num_tokens].copy_(topk_weights)
    stats = torch.zeros((num_experts,), dtype=torch.int32, device='cuda')
    saved_l1_preact = torch.zeros((pool_rows, 2 * intermediate), dtype=torch.bfloat16, device='cuda')
    saved_l1_acts = torch.zeros((pool_rows, hidden), dtype=torch.float8_e4m3fn, device='cuda')
    scale_bm = deep_gemm.align(block_m, 128)
    sf_rows = (pool_rows // block_m) * scale_bm
    saved_l1_acts_sf = torch.empty_strided((sf_rows, hidden // 128), (1, sf_rows), dtype=torch.int32, device='cuda')
    saved_l1_acts_sf.zero_()
    y_probe = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device='cuda')
    deep_gemm.fp8_fp4_mega_moe(
        y=y_probe, l1_weights=tl1, l2_weights=tl2, sym_buffer=buf,
        cumulative_local_expert_recv_stats=stats, activation=activation,
        activation_clamp=None, fast_math=False,
        saved_l1_preact=saved_l1_preact,
        saved_l1_acts=saved_l1_acts, saved_l1_acts_sf=saved_l1_acts_sf,
        route_weight_mode=RouteWeightMode.POST_DOWN if activation == 'situ' else RouteWeightMode.PRE_DOWN,
    )
    expert_counts = stats.clone()
    # Build active-row mask, route_weights, and per-row expert index in pool layout
    active_mask = torch.zeros((pool_rows,), dtype=torch.bool, device='cuda')
    pool_route_w = torch.zeros((pool_rows,), dtype=torch.float32, device='cuda')
    pool_expert = torch.full((pool_rows,), -1, dtype=torch.int32, device='cuda')
    meta = buf.token_src_metadata[:pool_rows]
    off = 0
    for e in range(num_experts):
        cnt = int(expert_counts[e].item())
        active_mask[off : off + cnt] = True
        pool_expert[off : off + cnt] = e
        tok_ids = meta[off : off + cnt, 1].long()
        slot_ids = meta[off : off + cnt, 2].long()
        pool_route_w[off : off + cnt] = topk_weights[tok_ids, slot_ids]
        off += ((cnt + block_m - 1) // block_m) * block_m
    num_grid_states = (
        num_experts * ((hidden // 64) * (intermediate // 128) + ((2 * intermediate) // 64) * (hidden // 128)) + 2 + 32
    )
    return dict(
        buf=buf, num_tokens=num_tokens, num_experts=num_experts, num_topk=num_topk,
        hidden=hidden, intermediate=intermediate, block_m=block_m, pool_rows=pool_rows,
        x_fp8=x_fp8, x_sf=x_sf, topk_idx=topk_idx, topk_weights=topk_weights,
        tl1=tl1, tl2=tl2, bwd_l2=bwd_l2, w13_weights=w13_weights,
        expert_counts=expert_counts,
        active_mask=active_mask, pool_route_w=pool_route_w, pool_expert=pool_expert,
        saved_l1_preact=saved_l1_preact, saved_l1_acts=saved_l1_acts, saved_l1_acts_sf=saved_l1_acts_sf,
        num_grid_states=num_grid_states,
    )


def _refill_buf(p):
    p['buf'].x[:p['num_tokens']].copy_(p['x_fp8'])
    p['buf'].x_sf[:p['num_tokens']].copy_(p['x_sf'])
    p['buf'].topk_idx[:p['num_tokens']].copy_(p['topk_idx'])
    p['buf'].topk_weights[:p['num_tokens']].copy_(p['topk_weights'])


def _alloc_bwd(p, grad_ye_in=None):
    pr, h, ih, ne = p['pool_rows'], p['hidden'], p['intermediate'], p['num_experts']
    return dict(
        grad_h=torch.zeros((pr, ih), dtype=torch.bfloat16, device='cuda'),
        grad_gate_up=torch.zeros((pr, 2 * ih), dtype=torch.bfloat16, device='cuda'),
        h_act=torch.zeros((pr, ih), dtype=torch.bfloat16, device='cuda'),
        h_weighted=torch.zeros((pr, ih), dtype=torch.bfloat16, device='cuda'),
        x_pool=torch.zeros((pr, h), dtype=torch.bfloat16, device='cuda'),
        grad_x_pool=torch.zeros((pr, h), dtype=torch.bfloat16, device='cuda'),
        grad_ye=(torch.zeros((pr, h), dtype=torch.bfloat16, device='cuda') if grad_ye_in is None else grad_ye_in.clone()),
        w2_scratch=torch.empty((ne, h, ih), dtype=torch.bfloat16, device='cuda'),
        w13_scratch=torch.empty((ne, 2 * ih, h), dtype=torch.bfloat16, device='cuda'),
        grid=torch.zeros((p['num_grid_states'],), dtype=torch.int32, device='cuda'),
    )


def _unpack_interleaved_preact(preact: torch.Tensor):
    # [rows, 2*H] interleaved in 8-elem chunks -> (gate, up) each [rows, H]
    rows, two_h = preact.shape
    h = two_h // 2
    v = preact.view(rows, h // 8, 2, 8)
    return v[:, :, 0, :].reshape(rows, h), v[:, :, 1, :].reshape(rows, h)


def _situ_ref(gate: torch.Tensor, up: torch.Tensor, grad_h: torch.Tensor, beta: float, linear_beta):
    g = gate.float().detach().requires_grad_(True)
    u = up.float().detach().requires_grad_(True)
    sg = beta * torch.tanh(g / beta) * torch.sigmoid(g)
    su = u if linear_beta is None or math.isinf(linear_beta) else (linear_beta * torch.tanh(u / linear_beta))
    h = sg * su
    dg, du = torch.autograd.grad(h, (g, u), grad_h.float())
    return h.bfloat16(), dg.bfloat16(), du.bfloat16()


def test_validation_contracts(single_rank_group):
    p = _make_problem(single_rank_group, activation='swiglu', seed=101)
    pr, ih = p['pool_rows'], p['intermediate']
    delta = torch.zeros((pr, ih), dtype=torch.bfloat16, device='cuda')
    stats = torch.zeros((p['num_experts'],), dtype=torch.int32, device='cuda')
    y = torch.empty((p['num_tokens'], p['hidden']), dtype=torch.bfloat16, device='cuda')

    # Unpaired l1_delta_gate without l1_delta_up
    with pytest.raises(ValueError, match='together'):
        deep_gemm.fp8_fp4_mega_moe(y=y, l1_weights=p['tl1'], l2_weights=p['tl2'], sym_buffer=p['buf'],
                                   cumulative_local_expert_recv_stats=stats, l1_delta_gate=delta)
    # Non-finite l1_delta_scale
    for bad_scale in (float('nan'), float('inf'), float('-inf')):
        with pytest.raises(ValueError, match='finite'):
            deep_gemm.fp8_fp4_mega_moe(y=y, l1_weights=p['tl1'], l2_weights=p['tl2'], sym_buffer=p['buf'],
                                       cumulative_local_expert_recv_stats=stats,
                                       l1_delta_gate=delta, l1_delta_up=delta, l1_delta_scale=bad_scale)
    # Misaligned pool rows (not multiple of block_m)
    bad_rows = p['block_m'] - 1
    if bad_rows > 0:
        mis = torch.zeros((bad_rows, ih), dtype=torch.bfloat16, device='cuda')
        with pytest.raises(RuntimeError):
            deep_gemm.fp8_fp4_mega_moe(y=y, l1_weights=p['tl1'], l2_weights=p['tl2'], sym_buffer=p['buf'],
                                       cumulative_local_expert_recv_stats=stats, l1_delta_gate=mis, l1_delta_up=mis)
        with pytest.raises(RuntimeError):
            deep_gemm.fp8_fp4_mega_moe(y=y, l1_weights=p['tl1'], l2_weights=p['tl2'], sym_buffer=p['buf'],
                                       cumulative_local_expert_recv_stats=stats, saved_h_weighted=mis)
    # CPU delta/saved_h_weighted/grad_h_extra rejected
    cpu_t = torch.zeros((pr, ih), dtype=torch.bfloat16, device='cpu')
    with pytest.raises(RuntimeError):
        deep_gemm.fp8_fp4_mega_moe(y=y, l1_weights=p['tl1'], l2_weights=p['tl2'], sym_buffer=p['buf'],
                                   cumulative_local_expert_recv_stats=stats, l1_delta_gate=cpu_t, l1_delta_up=cpu_t)
    with pytest.raises(RuntimeError):
        deep_gemm.fp8_fp4_mega_moe(y=y, l1_weights=p['tl1'], l2_weights=p['tl2'], sym_buffer=p['buf'],
                                   cumulative_local_expert_recv_stats=stats, saved_h_weighted=cpu_t)
    # Clamped SiTU rejected in forward and backward
    with pytest.raises(ValueError, match='unclamped'):
        deep_gemm.fp8_fp4_mega_moe(y=y, l1_weights=p['tl1'], l2_weights=p['tl2'], sym_buffer=p['buf'],
                                   cumulative_local_expert_recv_stats=stats, activation='situ', activation_clamp=7.0)
    out = _alloc_bwd(p)
    with pytest.raises(ValueError, match='unclamped'):
        deep_gemm.fp8_fp4_mega_moe_backward_dgrad_swiglu(
            gate_up_output=p['saved_l1_preact'], grad_h_output=out['grad_h'], grad_gate_up_output=out['grad_gate_up'],
            h_act_output=out['h_act'], h_weighted_output=out['h_weighted'], x_pool_output=out['x_pool'],
            grad_x_pool_output=out['grad_x_pool'], l1_acts=p['saved_l1_acts'], l1_acts_sf=p['saved_l1_acts_sf'],
            l1_weights=p['tl1'], grad_ye=out['grad_ye'], route_weights=p['pool_route_w'],
            w2_weights=p['bwd_l2'], w2_dequant_scratch=out['w2_scratch'], w13_weights=p['w13_weights'],
            w13_dequant_scratch=out['w13_scratch'], expert_counts=p['expert_counts'], grid_sync_counter=out['grid'],
            activation_limit=7.0, block_m=p['block_m'], route_weight_mode=RouteWeightMode.POST_DOWN, activation='situ',
        )
    with pytest.raises(RuntimeError):
        deep_gemm.fp8_fp4_mega_moe_backward_dgrad_swiglu(
            gate_up_output=p['saved_l1_preact'], grad_h_output=out['grad_h'], grad_gate_up_output=out['grad_gate_up'],
            h_act_output=out['h_act'], h_weighted_output=out['h_weighted'], x_pool_output=out['x_pool'],
            grad_x_pool_output=out['grad_x_pool'], l1_acts=p['saved_l1_acts'], l1_acts_sf=p['saved_l1_acts_sf'],
            l1_weights=p['tl1'], grad_ye=out['grad_ye'], route_weights=p['pool_route_w'].bfloat16(),
            w2_weights=p['bwd_l2'], w2_dequant_scratch=out['w2_scratch'], w13_weights=p['w13_weights'],
            w13_dequant_scratch=out['w13_scratch'], expert_counts=p['expert_counts'], grid_sync_counter=out['grid'],
            activation_limit=0.0, block_m=p['block_m'], grad_h_extra=cpu_t,
        )


@pytest.mark.parametrize('rw_mode', [RouteWeightMode.PRE_DOWN, RouteWeightMode.POST_DOWN])
def test_forward_l1_delta_saved_h_weighted_and_default_bitwise(single_rank_group, rw_mode):
    p = _make_problem(single_rank_group, activation='swiglu', seed=102)
    pr, ih = p['pool_rows'], p['intermediate']
    act = p['active_mask']

    plan = LocalPlan(p['buf'])
    num_routes = int(p['expert_counts'].sum().item())

    # 1. Default-off baseline twice -> bitwise equal (local_claim gives deterministic pool order)
    def run_fwd(**extra):
        _refill_buf(p)
        plan.plan(p['topk_idx'], p['expert_counts'], num_routes)
        stats = torch.zeros((p['num_experts'],), dtype=torch.int32, device='cuda')
        y = torch.empty((p['num_tokens'], p['hidden']), dtype=torch.bfloat16, device='cuda')
        pre = torch.zeros((pr, 2 * ih), dtype=torch.bfloat16, device='cuda')
        deep_gemm.fp8_fp4_mega_moe(
            y=y, l1_weights=p['tl1'], l2_weights=p['tl2'], sym_buffer=p['buf'],
            cumulative_local_expert_recv_stats=stats, activation='swiglu', activation_clamp=None,
            fast_math=False, saved_l1_preact=pre, route_weight_mode=rw_mode, local_claim=True, **extra,
        )
        return y, pre

    y_def0, pre_def0 = run_fwd()
    y_def1, pre_def1 = run_fwd()
    assert torch.equal(y_def0, y_def1)
    assert torch.equal(pre_def0[act], pre_def1[act])

    # Zero delta + saved_h_weighted matches default-off y and preact bitwise
    z = torch.zeros((pr, ih), dtype=torch.bfloat16, device='cuda')
    hw0 = torch.full((pr, ih), float('nan'), dtype=torch.bfloat16, device='cuda')
    y_z, pre_z = run_fwd(l1_delta_gate=z, l1_delta_up=z, l1_delta_scale=1.5, saved_h_weighted=hw0)
    assert torch.equal(y_z, y_def0)
    assert torch.equal(pre_z[act], pre_def0[act])

    # 2. Non-zero l1_delta_gate / l1_delta_up with scale=1.5
    torch.manual_seed(77)
    dg = torch.randn((pr, ih), dtype=torch.bfloat16, device='cuda') * 0.3
    du = torch.randn((pr, ih), dtype=torch.bfloat16, device='cuda') * 0.3
    scale = 1.5
    hw = torch.full((pr, ih), float('nan'), dtype=torch.bfloat16, device='cuda')
    y_d, pre_d = run_fwd(l1_delta_gate=dg, l1_delta_up=du, l1_delta_scale=scale, saved_h_weighted=hw)

    g0, u0 = _unpack_interleaved_preact(pre_def0[act])
    gd, ud = _unpack_interleaved_preact(pre_d[act])
    exp_g = (g0.float() + scale * dg[act].float()).bfloat16()
    exp_u = (u0.float() + scale * du[act].float()).bfloat16()
    torch.testing.assert_close(gd, exp_g, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(ud, exp_u, rtol=1e-2, atol=2e-2)
    # Verify saved_h_weighted: route-weighted in PRE_DOWN, unweighted in POST_DOWN
    meta = p['buf'].token_src_metadata[:pr]
    rw_act = p['topk_weights'][meta[act, 1].long(), meta[act, 2].long()]
    exp_h = F.silu(gd.float()) * ud.float()
    if rw_mode is RouteWeightMode.PRE_DOWN:
        exp_h = exp_h * rw_act.unsqueeze(-1)
    torch.testing.assert_close(hw[act], exp_h.bfloat16(), rtol=2e-2, atol=2e-2)
    assert not torch.equal(y_d, y_def0)


@pytest.mark.parametrize('separate_h_buffers', [True, False])
def test_backward_grad_h_extra_includes_grad_route(single_rank_group, separate_h_buffers):
    p = _make_problem(single_rank_group, activation='swiglu', seed=103)
    pr, h, ih = p['pool_rows'], p['hidden'], p['intermediate']
    act = p['active_mask']
    torch.manual_seed(88)
    grad_ye = torch.randn((pr, h), dtype=torch.bfloat16, device='cuda') * 0.25
    grad_ye[~act] = 0
    ghe = torch.randn((pr, ih), dtype=torch.bfloat16, device='cuda') * 0.4
    ghe[~act] = 0
    rw_bf16 = p['pool_route_w'].bfloat16()

    def run_bwd(extra):
        out = _alloc_bwd(p, grad_ye_in=grad_ye)
        if not separate_h_buffers:
            out['h_act'] = out['h_weighted']
        gr = torch.zeros((pr,), dtype=torch.float32, device='cuda')
        deep_gemm.fp8_fp4_mega_moe_backward_dgrad_swiglu(
            gate_up_output=p['saved_l1_preact'].clone(), grad_h_output=out['grad_h'],
            grad_gate_up_output=out['grad_gate_up'], h_act_output=out['h_act'],
            h_weighted_output=out['h_weighted'], x_pool_output=out['x_pool'],
            grad_x_pool_output=out['grad_x_pool'], l1_acts=p['saved_l1_acts'], l1_acts_sf=p['saved_l1_acts_sf'],
            l1_weights=p['tl1'], grad_ye=out['grad_ye'], route_weights=rw_bf16,
            w2_weights=p['bwd_l2'], w2_dequant_scratch=out['w2_scratch'],
            w13_weights=p['w13_weights'], w13_dequant_scratch=out['w13_scratch'],
            expert_counts=p['expert_counts'], grid_sync_counter=out['grid'],
            activation_limit=0.0, block_m=p['block_m'], compute_w13_dgrad=True,
            direct_remote_grad_x=False, write_grad_x_pool=True, clear_wgrad_padding=True,
            route_weight_mode=RouteWeightMode.PRE_DOWN, grad_route_output=gr,
            gate_up_prepared=True, grad_h_extra=extra,
        )
        return out, gr

    out_base0, gr_base0 = run_bwd(None)
    out_base1, gr_base1 = run_bwd(None)
    assert torch.equal(out_base0['grad_gate_up'][act], out_base1['grad_gate_up'][act])
    assert torch.equal(gr_base0[act], gr_base1[act])

    out_ext, gr_ext = run_bwd(ghe)
    # Reference: grad_h_w2 + grad_h_extra before activation VJP and grad_route reduction
    g_pre, u_pre = _unpack_interleaved_preact(p['saved_l1_preact'][act])
    h_act_ref = (F.silu(g_pre.float()) * u_pre.float()).bfloat16()
    if separate_h_buffers:
        expected_grad_h = (out_base0['grad_h'][act].float() + ghe[act].float()).bfloat16()
        assert torch.equal(out_ext['grad_h'][act], expected_grad_h)
    # Check grad_route includes grad_h_extra contribution on BOTH separate & aliased h buffers!
    delta_gr_ref = (ghe[act].float() * h_act_ref.float()).sum(dim=-1)
    torch.testing.assert_close(gr_ext[act] - gr_base0[act], delta_gr_ref, rtol=2e-2, atol=2e-2)
    # Check grad_gate / grad_up reflect grad_h_extra
    assert not torch.equal(out_ext['grad_gate_up'][act], out_base0['grad_gate_up'][act])
    assert not torch.equal(out_ext['grad_x_pool'][act], out_base0['grad_x_pool'][act])


def test_backward_write_wgrad_inputs_and_clear_wgrad_padding(single_rank_group):
    p = _make_problem(single_rank_group, activation='swiglu', seed=104)
    pr, h = p['pool_rows'], p['hidden']
    act = p['active_mask']
    torch.manual_seed(99)
    grad_ye = torch.randn((pr, h), dtype=torch.bfloat16, device='cuda') * 0.25
    grad_ye[~act] = 0
    rw_bf16 = p['pool_route_w'].bfloat16()

    def run_cfg(clear_pad: bool, write_wg: bool):
        out = _alloc_bwd(p, grad_ye_in=grad_ye)
        out['x_pool'].fill_(3.25)
        out['h_weighted'].fill_(3.25)
        deep_gemm.fp8_fp4_mega_moe_backward_dgrad_swiglu(
            gate_up_output=p['saved_l1_preact'].clone(), grad_h_output=out['grad_h'],
            grad_gate_up_output=out['grad_gate_up'], h_act_output=out['h_act'],
            h_weighted_output=out['h_weighted'], x_pool_output=out['x_pool'],
            grad_x_pool_output=out['grad_x_pool'], l1_acts=p['saved_l1_acts'], l1_acts_sf=p['saved_l1_acts_sf'],
            l1_weights=p['tl1'], grad_ye=out['grad_ye'], route_weights=rw_bf16,
            w2_weights=p['bwd_l2'], w2_dequant_scratch=out['w2_scratch'],
            w13_weights=p['w13_weights'], w13_dequant_scratch=out['w13_scratch'],
            expert_counts=p['expert_counts'], grid_sync_counter=out['grid'],
            activation_limit=0.0, block_m=p['block_m'], compute_w13_dgrad=True,
            direct_remote_grad_x=False, write_grad_x_pool=True,
            clear_wgrad_padding=clear_pad, write_wgrad_inputs=write_wg,
            route_weight_mode=RouteWeightMode.PRE_DOWN, gate_up_prepared=True,
        )
        return out

    ref = run_cfg(clear_pad=True, write_wg=True)
    no_clear = run_cfg(clear_pad=False, write_wg=True)
    no_wg = run_cfg(clear_pad=False, write_wg=False)

    # clear_wgrad_padding=False with write_wgrad_inputs=True MUST still write valid rows!
    assert torch.equal(no_clear['x_pool'][act], ref['x_pool'][act])
    assert torch.equal(no_clear['h_weighted'][act], ref['h_weighted'][act])
    # write_wgrad_inputs=False skips both writes while keeping dgrad outputs bitwise identical
    assert torch.all(no_wg['x_pool'] == 3.25)
    assert torch.all(no_wg['h_weighted'] == 3.25)
    assert torch.equal(no_wg['grad_gate_up'][act], ref['grad_gate_up'][act])
    assert torch.equal(no_wg['grad_x_pool'][act], ref['grad_x_pool'][act])


@pytest.mark.parametrize('fast_math', [False, True])
@pytest.mark.parametrize('situ_linear_beta', [None, 4.0])
def test_situ_forward_and_backward_parity(single_rank_group, fast_math, situ_linear_beta):
    p = _make_problem(single_rank_group, activation='situ', seed=105)
    pr, h, ih = p['pool_rows'], p['hidden'], p['intermediate']
    act = p['active_mask']
    beta = 4.0

    _refill_buf(p)
    stats = torch.zeros((p['num_experts'],), dtype=torch.int32, device='cuda')
    y = torch.empty((p['num_tokens'], h), dtype=torch.bfloat16, device='cuda')
    pre = torch.zeros((pr, 2 * ih), dtype=torch.bfloat16, device='cuda')
    hw = torch.zeros((pr, ih), dtype=torch.bfloat16, device='cuda')
    deep_gemm.fp8_fp4_mega_moe(
        y=y, l1_weights=p['tl1'], l2_weights=p['tl2'], sym_buffer=p['buf'],
        cumulative_local_expert_recv_stats=stats, activation='situ', activation_clamp=None,
        fast_math=fast_math, saved_l1_preact=pre, saved_h_weighted=hw,
        route_weight_mode=RouteWeightMode.POST_DOWN,
        situ_beta=beta, situ_linear_beta=situ_linear_beta,
    )
    g_pre, u_pre = _unpack_interleaved_preact(pre[act])
    h_ref, _, _ = _situ_ref(g_pre, u_pre, torch.ones_like(g_pre), beta, situ_linear_beta)
    torch.testing.assert_close(hw[act], h_ref, rtol=2e-2, atol=2e-2)

    # Backward with frozen-router POST_DOWN
    torch.manual_seed(123)
    grad_ye_unweighted = torch.randn((pr, h), dtype=torch.bfloat16, device='cuda') * 0.25
    grad_ye_unweighted[~act] = 0
    out = _alloc_bwd(p, grad_ye_in=grad_ye_unweighted)
    deep_gemm.fp8_fp4_mega_moe_backward_dgrad_swiglu(
        gate_up_output=pre.clone(), grad_h_output=out['grad_h'],
        grad_gate_up_output=out['grad_gate_up'], h_act_output=out['h_act'],
        h_weighted_output=out['h_weighted'], x_pool_output=out['x_pool'],
        grad_x_pool_output=out['grad_x_pool'], l1_acts=p['saved_l1_acts'], l1_acts_sf=p['saved_l1_acts_sf'],
        l1_weights=p['tl1'], grad_ye=out['grad_ye'], route_weights=p['pool_route_w'],
        w2_weights=p['bwd_l2'], w2_dequant_scratch=out['w2_scratch'],
        w13_weights=p['w13_weights'], w13_dequant_scratch=out['w13_scratch'],
        expert_counts=p['expert_counts'], grid_sync_counter=out['grid'],
        activation_limit=0.0, block_m=p['block_m'], compute_w13_dgrad=True,
        direct_remote_grad_x=False, write_grad_x_pool=True, clear_wgrad_padding=True,
        route_weight_mode=RouteWeightMode.POST_DOWN, gate_up_prepared=True,
        activation='situ', situ_beta=beta, situ_linear_beta=situ_linear_beta, fast_math=fast_math,
    )
    _, exp_dg, exp_du = _situ_ref(g_pre, u_pre, out['grad_h'][act], beta, situ_linear_beta)
    got_dg = out['grad_gate_up'][act, :ih]
    got_du = out['grad_gate_up'][act, ih:]
    torch.testing.assert_close(got_dg, exp_dg, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(got_du, exp_du, rtol=2e-2, atol=2e-2)


def test_post_down_frozen_router_and_comm_claim_barrier_free(single_rank_group):
    p = _make_problem(single_rank_group, activation='situ', seed=106)
    pr, h = p['pool_rows'], p['hidden']
    act = p['active_mask']
    torch.manual_seed(321)
    grad_ye_unweighted = torch.randn((pr, h), dtype=torch.bfloat16, device='cuda') * 0.25
    grad_ye_unweighted[~act] = 0

    def run_pd(comm_claim: bool):
        out = _alloc_bwd(p, grad_ye_in=grad_ye_unweighted)
        deep_gemm.fp8_fp4_mega_moe_backward_dgrad_swiglu(
            gate_up_output=p['saved_l1_preact'].clone(), grad_h_output=out['grad_h'],
            grad_gate_up_output=out['grad_gate_up'], h_act_output=out['h_act'],
            h_weighted_output=out['h_weighted'], x_pool_output=out['x_pool'],
            grad_x_pool_output=out['grad_x_pool'], l1_acts=p['saved_l1_acts'], l1_acts_sf=p['saved_l1_acts_sf'],
            l1_weights=p['tl1'], grad_ye=out['grad_ye'], route_weights=p['pool_route_w'],
            w2_weights=p['bwd_l2'], w2_dequant_scratch=out['w2_scratch'],
            w13_weights=p['w13_weights'], w13_dequant_scratch=out['w13_scratch'],
            expert_counts=p['expert_counts'], grid_sync_counter=out['grid'],
            activation_limit=0.0, block_m=p['block_m'], compute_w13_dgrad=True,
            direct_remote_grad_x=False, write_grad_x_pool=True, clear_wgrad_padding=True,
            route_weight_mode=RouteWeightMode.POST_DOWN, gate_up_prepared=True,
            comm_claim=comm_claim, activation='situ', situ_beta=4.0, fast_math=False,
        )
        return out

    out_static = run_pd(comm_claim=False)
    out_claim = run_pd(comm_claim=True)

    # Verify in-place grad_ye weighting contract for frozen-router POST_DOWN
    expected_weighted = (grad_ye_unweighted[act].float() * p['pool_route_w'][act].unsqueeze(-1)).bfloat16()
    assert torch.equal(out_static['grad_ye'][act], expected_weighted)
    assert torch.all(out_static['grad_ye'][~act] == 0)

    # Verify comm_claim=True (barrier-free) matches static bitwise
    assert torch.equal(out_claim['grad_ye'], out_static['grad_ye'])
    assert torch.equal(out_claim['grad_h'][act], out_static['grad_h'][act])
    assert torch.equal(out_claim['grad_gate_up'][act], out_static['grad_gate_up'][act])
    assert torch.equal(out_claim['grad_x_pool'][act], out_static['grad_x_pool'][act])
