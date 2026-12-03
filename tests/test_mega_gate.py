from typing import Any

import torch
import torch.nn.functional as F

import deep_gemm
from deep_gemm.testing import (
    assert_bitwise_equal,
    assert_check,
    bench_kineto,
    calc_diff,
    count_bytes,
    get_arch_major,
    test_filter,
)
# `test_filter` is an imported decorator, not a test: keep pytest from collecting it
test_filter.__test__ = False

NUM_TOPK = 6
NUM_SHARED_EXPERTS = 1
ROUTED_SCALING_FACTOR = 1.5
NUM_EXTRA_EXPERTS = 32

GATE_CONFIGS = (
    (64, 2, 6), (72, 1, 6), (96, 2, 6), (108, 2, 6), (128, 2, 6), (144, 2, 6),
    (256, 1, 6), (256, 2, 8), (384, 1, 6), (384, 1, 9), (512, 1, 6),
)


def enumerate_cases():
    yield from ((num_tokens, hidden, 384)
                for num_tokens in (1, 3, 16, 128, 512, 1024, 2048, 4096, 8192, 16384, 32768)
                for hidden in (4096, 5120, 7168))
    yield from (
        (512, 4096, 128), (1024, 4096, 128), (4096, 5120, 128), (32768, 7168, 128),
        (128, 4096, 256), (8192, 4352, 264), (4200, 7168, 256), (8192, 7168, 256),
        (128, 7168, 512), (8192, 4096, 512), (32768, 7168, 512),
        # 4 waves with a K loop that is not a multiple of the pipeline depth: carries the stage position across blocks
        (32768, 4096, 512),
        (4096, 1664, 384), (4096, 2176, 384),
    )


def make_physical_map(num_logical_experts: int) -> tuple[torch.Tensor, torch.Tensor]:
    to_physical_map = torch.full(
        (num_logical_experts, NUM_EXTRA_EXPERTS + 1), -1, dtype=torch.int32, device='cuda')
    logical_count = torch.ones((num_logical_experts,), dtype=torch.int32, device='cuda')
    to_physical_map[:, 0] = torch.arange(num_logical_experts, dtype=torch.int32, device='cuda')
    num_duplicated_experts = min(num_logical_experts, NUM_EXTRA_EXPERTS)
    to_physical_map[:num_duplicated_experts, 1] = (
        num_logical_experts + torch.arange(num_duplicated_experts, dtype=torch.int32, device='cuda'))
    logical_count[:num_duplicated_experts] = 2
    return to_physical_map, logical_count


def make_inputs(num_tokens: int, hidden: int, num_routed_experts: int,
                use_shared_as_routed: bool = False, with_bias: bool = True,
                with_image_bias: bool = False, with_mask: bool = False,
                with_physical_map: bool = True,
                num_shared_experts: int = NUM_SHARED_EXPERTS) -> dict[str, Any]:
    num_logical_experts = num_routed_experts + (num_shared_experts if use_shared_as_routed else 0)
    mask = torch.rand((num_tokens,), device='cuda') >= 0.25 if with_mask else None
    if mask is not None:
        mask[0] = True
    to_physical_map, logical_count = make_physical_map(num_logical_experts) if with_physical_map else (None, None)
    return dict(
        x=torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device='cuda'),
        weight=torch.randn((num_routed_experts, hidden), dtype=torch.bfloat16, device='cuda').mul_(hidden ** -0.5),
        mask=mask,
        bias=torch.randn((num_routed_experts,), dtype=torch.float32, device='cuda') if with_bias else None,
        image_bias=torch.randn((num_routed_experts,), dtype=torch.float32, device='cuda') if with_image_bias else None,
        image_token_mask=torch.rand((num_tokens,), device='cuda') < 0.5 if with_image_bias else None,
        to_physical_map=to_physical_map,
        logical_count=logical_count,
    )


def make_outputs(inputs: dict[str, Any], use_shared_as_routed: bool = False,
                 with_unmapped_topk_idx: bool = False, num_topk: int = NUM_TOPK,
                 num_shared_experts: int = NUM_SHARED_EXPERTS) -> dict[str, torch.Tensor | None]:
    shape = (inputs['x'].shape[0], num_topk + (num_shared_experts if use_shared_as_routed else 0))
    return dict(
        topk_idx=torch.zeros(shape, dtype=torch.int64, device='cuda'),
        topk_weights=torch.zeros(shape, dtype=torch.float32, device='cuda'),
        unmapped_topk_idx=(torch.zeros((shape[0], num_topk), dtype=torch.int64, device='cuda')
                           if with_unmapped_topk_idx else None),
    )


def run_mega_gate(inputs: dict[str, Any], outputs: dict[str, torch.Tensor | None],
                  use_shared_as_routed: bool = False,
                  num_topk: int = NUM_TOPK, num_shared_experts: int = NUM_SHARED_EXPERTS,
                  **overrides: Any) -> tuple[torch.Tensor, torch.Tensor]:
    kwargs = {**inputs, **overrides}
    x, weight = kwargs.pop('x'), kwargs.pop('weight')
    return deep_gemm.bf16_mega_gate(
        x, weight, num_topk, use_shared_as_routed, num_shared_experts, ROUTED_SCALING_FACTOR, 0,
        unmapped_topk_idx=outputs['unmapped_topk_idx'],
        out=(outputs['topk_idx'], outputs['topk_weights']), **kwargs)


def run_reference_gemm(inputs: dict[str, Any]) -> torch.Tensor:
    logits = torch.empty(
        (inputs['x'].shape[0], inputs['weight'].shape[0]), dtype=torch.float32, device='cuda')
    deep_gemm.cublaslt_gemm_nt(inputs['x'], inputs['weight'], logits)
    return logits


def apply_scoring(logits: torch.Tensor, scoring_func: str) -> torch.Tensor:
    assert scoring_func in ('sigmoid', 'sigmoid_bf16', 'sqrtsoftplus', 'identity')
    if scoring_func == 'sigmoid_bf16':
        # Low-latency routers round the logit to BF16 before the sigmoid
        return torch.sigmoid(logits.bfloat16().float())
    return (torch.sigmoid(logits) if scoring_func == 'sigmoid' else
            F.softplus(logits).sqrt() if scoring_func == 'sqrtsoftplus' else logits)


def check_topk_weights(inputs: dict[str, Any], outputs: dict[str, torch.Tensor | None], logits: torch.Tensor,
                       mask: torch.Tensor | None = None,
                       force_random: torch.Tensor | None = None,
                       fix_routing_mask: torch.Tensor | None = None,
                       num_topk: int = NUM_TOPK,
                       scoring_func: str = 'sqrtsoftplus') -> float:
    fused_idx, fused_weights = outputs['topk_idx'], outputs['topk_weights']
    num_tokens, num_routed_experts = logits.shape
    active = mask if mask is not None else torch.ones((num_tokens,), dtype=torch.bool, device='cuda')
    score_based = active if force_random is None else active & ~force_random
    diff = 0.0

    if score_based.any():
        scores = apply_scoring(logits, scoring_func)
        logical_topk_idx = outputs['unmapped_topk_idx']
        if logical_topk_idx is None:
            logical_topk_idx = fused_idx[:, :num_topk]
            to_physical_map = inputs['to_physical_map']
            if to_physical_map is not None:
                logical_topk_idx = torch.where(
                    logical_topk_idx < to_physical_map.shape[0],
                    logical_topk_idx, logical_topk_idx - to_physical_map.shape[0])

        selected_idx = logical_topk_idx[score_based]
        assert_check(torch.all((selected_idx >= 0) & (selected_idx < num_routed_experts)).item())

        ranking_bias = (inputs['bias'] if inputs['bias'] is not None
                        else torch.zeros((num_routed_experts,), dtype=torch.float32, device='cuda'))
        if inputs['image_token_mask'] is not None:
            ranking_bias = torch.where(
                inputs['image_token_mask'][:, None], inputs['image_bias'], ranking_bias)
        ranking = scores + ranking_bias

        def reference_weights(row_mask: torch.Tensor, topk_idx: torch.Tensor) -> torch.Tensor:
            topk_scores = scores[row_mask].gather(1, topk_idx)
            return topk_scores / (topk_scores.sum(dim=1, keepdim=True) + 1e-20) * ROUTED_SCALING_FACTOR

        diff = float(calc_diff(fused_weights[score_based, :num_topk],
                               reference_weights(score_based, selected_idx)))
        assert_check(diff < 1e-11, f'{diff=}')

        ranked = score_based if fix_routing_mask is None else score_based & ~fix_routing_mask
        if ranked.any():
            ranked_idx = logical_topk_idx[ranked]
            sorted_idx = ranked_idx.sort(dim=1).values
            assert_check(torch.all(sorted_idx[:, 1:] != sorted_idx[:, :-1]).item())

            selected_ranking = ranking[ranked].gather(1, ranked_idx)
            unselected_max = ranking[ranked].scatter(1, ranked_idx, float('-inf')).max(dim=1).values
            crossing = unselected_max - selected_ranking.min(dim=1).values
            tolerance = 1e-5 + 1e-5 * ranking[ranked].abs().amax(dim=1)
            assert_check(torch.all(crossing <= tolerance).item(),
                         f'top-k selection beyond numerical ties: {crossing.max().item()=}')

            ref_weights = reference_weights(ranked, ranking[ranked].topk(num_topk, dim=1).indices)
            ranked_diff = float(calc_diff(fused_weights[ranked, :num_topk].sort(dim=1).values,
                                          ref_weights.sort(dim=1).values))
            assert_check(ranked_diff < 1e-11, f'{ranked_diff=}')
            diff = max(diff, ranked_diff)

        if fused_weights.shape[1] > num_topk:
            assert_check(torch.all(fused_weights[score_based, num_topk:] == 1.0).item())

    if (~active).any():
        assert_check(torch.all(fused_idx[~active] == -1).item())
        assert_check(torch.all(fused_weights[~active] == 0).item())
        if outputs['unmapped_topk_idx'] is not None:
            assert_check(torch.all(outputs['unmapped_topk_idx'][~active] == -1).item())

    return diff


def check_correctness(inputs: dict[str, Any], outputs: dict[str, torch.Tensor | None],
                      use_shared_as_routed: bool = False,
                      num_topk: int = NUM_TOPK,
                      num_shared_experts: int = NUM_SHARED_EXPERTS,
                      num_repeats: int = 10) -> float:
    logits = run_reference_gemm(inputs)
    run_mega_gate(inputs, outputs, use_shared_as_routed, num_topk=num_topk, num_shared_experts=num_shared_experts)
    diff = check_topk_weights(inputs, outputs, logits, inputs['mask'], num_topk=num_topk)

    # The split reduction is order-fixed, so every launch must be bitwise identical
    expected = {name: tensor.clone() for name, tensor in outputs.items() if tensor is not None}
    for _ in range(num_repeats):
        run_mega_gate(inputs, outputs, use_shared_as_routed, num_topk=num_topk, num_shared_experts=num_shared_experts)
        for name, tensor in expected.items():
            assert_bitwise_equal(outputs[name], tensor, name)
    return diff


def check_case(num_tokens: int, hidden: int, num_routed_experts: int,
               use_shared_as_routed: bool = False,
               num_topk: int = NUM_TOPK, num_shared_experts: int = NUM_SHARED_EXPERTS,
               with_unmapped_topk_idx: bool = False, **input_options: Any) -> None:
    inputs = make_inputs(num_tokens, hidden, num_routed_experts, use_shared_as_routed,
                         num_shared_experts=num_shared_experts, **input_options)
    outputs = make_outputs(inputs, use_shared_as_routed, with_unmapped_topk_idx, num_topk, num_shared_experts)
    check_correctness(inputs, outputs, use_shared_as_routed, num_topk, num_shared_experts)


@test_filter(lambda: get_arch_major() == 10)
@torch.no_grad()
def test_mega_gate() -> None:
    torch.manual_seed(0)

    print('Testing BF16 GEMM + MoE top-k gate:')
    for num_tokens, hidden, num_routed_experts in enumerate_cases():
        inputs = make_inputs(num_tokens, hidden, num_routed_experts)
        outputs = make_outputs(inputs)
        diff = check_correctness(inputs, outputs)

        fused_t = bench_kineto(
            lambda: run_mega_gate(inputs, outputs),
            'mega_gate', suppress_kineto_output=True)
        num_flops = 2 * num_tokens * num_routed_experts * hidden
        num_bytes = count_bytes(*inputs.values(), *outputs.values())
        print(f' > Perf (m={num_tokens:6}, n={num_routed_experts:4}, k={hidden:4}, topk={NUM_TOPK}): '
              f'{fused_t * 1e6:7.1f} us | '
              f'{num_flops / fused_t / 1e12:4.0f} TFLOPS | '
              f'{num_bytes / fused_t / 1e9:4.0f} GB/s | '
              f'diff {diff:.1e}')
    print()


def check_routing_controls() -> None:
    num_tokens, hidden, num_routed_experts = 512, 4096, 384
    inputs = make_inputs(num_tokens, hidden, num_routed_experts, use_shared_as_routed=True, with_image_bias=True)
    outputs = make_outputs(inputs, use_shared_as_routed=True, with_unmapped_topk_idx=True)
    logits = run_reference_gemm(inputs)

    token_idx = torch.arange(num_tokens, device='cuda')
    mask, fix_routing_mask, force_random = token_idx % 11 != 0, token_idx % 3 == 0, token_idx % 5 == 0
    fixed_topk_idx = torch.randint(
        0, num_routed_experts, (num_tokens, NUM_TOPK), dtype=torch.int64, device='cuda')
    unmapped_topk_idx = outputs['unmapped_topk_idx']
    unmapped_topk_idx.copy_(fixed_topk_idx)

    fused_idx, fused_weights = run_mega_gate(
        inputs, outputs, True, mask=mask, fix_routing_mask=fix_routing_mask, force_random=force_random)
    check_topk_weights(inputs, outputs, logits, mask, force_random, fix_routing_mask)

    active_force_random = force_random & mask
    fixed = fix_routing_mask & mask & ~force_random
    assert_check(torch.equal(unmapped_topk_idx[fixed], fixed_topk_idx[fixed]))
    random_idx, random_weights = fused_idx[active_force_random], fused_weights[active_force_random]
    assert_check(torch.all((random_idx >= 0) & (random_idx < inputs['logical_count'].sum())).item())
    assert_check(torch.all(random_weights > 0).item())
    sorted_random_idx = random_idx.sort(dim=1).values
    assert_check(torch.all(sorted_random_idx[:, 1:] != sorted_random_idx[:, :-1]).item())
    assert_check(torch.all(unmapped_topk_idx[active_force_random] == -1).item())


@test_filter(lambda: get_arch_major() == 10)
@torch.no_grad()
def test_mega_gate_sigmoid_bf16_config() -> None:
    assert deep_gemm.bf16_mega_gate_supports_sigmoid_bf16 is True
    # Exact BF16 products give FP32 logits which are not all BF16-representable.
    # This distinguishes pre-sigmoid rounding from rounding the sigmoid output.
    for tokens in (1, 65):
        config = deep_gemm.get_bf16_mega_gate_config(tokens, 4096, 128, 8)
        assert config['block_tokens'] >= 16
        assert config['num_split_k'] >= 1 and 4096 % config['num_split_k'] == 0
        x = torch.zeros((tokens, 4096), dtype=torch.bfloat16, device='cuda')
        x[:, 0] = 1.0078125
        weight = torch.zeros((128, 4096), dtype=torch.bfloat16, device='cuda')
        weight[:, 0] = torch.arange(-64, 64, device='cuda') / 32
        logits = x[:, :1].float() * weight[:, 0].float()
        for bias in (None, torch.linspace(0.28, -0.28, 128, device='cuda')):
            for mode, scores in (('sigmoid_bf16', logits.bfloat16().float().sigmoid()),
                                 ('sigmoid', logits.sigmoid())):
                ranking = logits if bias is None else scores + bias
                ids = ranking.topk(8, dim=1).indices
                expected_weights = scores.gather(1, ids)
                expected_weights /= expected_weights.sum(dim=1, keepdim=True)
                got_ids, got_weights = deep_gemm.bf16_mega_gate(
                    x, weight, 8, False, 0, 1.0, 0, scoring_func=mode, bias=bias)
                assert_bitwise_equal(got_ids, ids, mode)
                torch.testing.assert_close(got_weights, expected_weights, rtol=2e-6, atol=1e-7)


@test_filter(lambda: get_arch_major() == 10)
@torch.no_grad()
def test_mega_gate_api_contract() -> None:
    torch.manual_seed(2)

    for num_routed_experts, num_shared_experts, num_topk in GATE_CONFIGS:
        can_route_shared = (
            num_topk % num_shared_experts == 0 and
            num_routed_experts % (num_topk // num_shared_experts) == 0)
        for use_shared_as_routed in ((False, True) if can_route_shared else (False,)):
            check_case(16, 4096, num_routed_experts, use_shared_as_routed=use_shared_as_routed,
                       num_topk=num_topk, num_shared_experts=num_shared_experts)

    check_case(16, 4096, 128, with_bias=False, with_physical_map=False)
    check_case(129, 4352, 260, with_image_bias=True, with_mask=True, with_unmapped_topk_idx=True)

    inputs = make_inputs(128, 4096, 384, with_image_bias=True)
    inputs['bias'].fill_(1e8)
    inputs['image_bias'].fill_(-1e8)
    check_correctness(inputs, make_outputs(inputs))

    check_routing_controls()

    num_topk = 8
    inputs = make_inputs(8, 4096, 128, with_bias=False, with_physical_map=False)
    inputs['x'].zero_()
    inputs['weight'].zero_()
    topk_idx, _ = run_mega_gate(inputs, make_outputs(inputs, num_topk=num_topk), num_topk=num_topk)
    assert_check(torch.equal(topk_idx, torch.arange(num_topk, dtype=torch.int64, device='cuda').expand(8, -1)))

    inputs = make_inputs(16, 4096, 128, with_physical_map=False)
    outputs = make_outputs(inputs, with_unmapped_topk_idx=True, num_topk=num_topk)
    unmapped_storage = torch.zeros((16, num_topk + 3), dtype=torch.int64, device='cuda')
    outputs['unmapped_topk_idx'] = unmapped_storage[:, :num_topk]
    assert outputs['unmapped_topk_idx'].stride() == (num_topk + 3, 1)
    check_correctness(inputs, outputs, num_topk=num_topk)

    inputs = make_inputs(32, 4096, 128, with_physical_map=False)
    outputs = make_outputs(inputs, with_unmapped_topk_idx=True, num_topk=num_topk)
    force_random = torch.ones((32,), dtype=torch.bool, device='cuda')
    topk_idx, topk_weights = run_mega_gate(inputs, outputs, num_topk=num_topk, force_random=force_random)
    assert_check(torch.all((topk_idx >= 0) & (topk_idx < 128)).item())
    assert_check(torch.all(topk_weights > 0).item())
    sorted_topk_idx = topk_idx.sort(dim=1).values
    assert_check(torch.all(sorted_topk_idx[:, 1:] != sorted_topk_idx[:, :-1]).item())
    assert_check(torch.all(outputs['unmapped_topk_idx'] == -1).item())

    inputs = make_inputs(0, 4096, 128, with_physical_map=False)
    topk_idx, topk_weights = run_mega_gate(inputs, make_outputs(inputs, num_topk=num_topk), num_topk=num_topk)
    assert topk_idx.shape == (0, num_topk) and topk_weights.shape == (0, num_topk)

    # Deterministic mode never splits K (batch invariance)
    deep_gemm.use_deterministic_algorithms(True)
    try:
        for num_tokens, hidden, num_routed_experts in ((16, 4096, 256), (8192, 5120, 384)):
            check_case(num_tokens, hidden, num_routed_experts, with_unmapped_topk_idx=True)
    finally:
        deep_gemm.use_deterministic_algorithms(False)


def make_exact_logit_inputs(num_tokens: int, hidden: int, num_routed_experts: int, **input_options: Any) -> dict[str, Any]:
    """Inputs whose FP32 logits are exact under any summation order (small integers times 1/1024), so the kernel
    and the reference GEMM agree bitwise and the BF16 rounding of `sigmoid_bf16` is the only difference left.
    Most such logits need more than BF16's 8 significant bits, so the rounding is visible."""
    inputs = make_inputs(num_tokens, hidden, num_routed_experts, **input_options)
    inputs['x'] = torch.randint(-2, 3, (num_tokens, hidden), device='cuda').bfloat16()
    inputs['weight'] = (torch.randint(-64, 65, (num_routed_experts, hidden), device='cuda') / 1024).bfloat16()
    return inputs


@test_filter(lambda: get_arch_major() == 10)
@torch.no_grad()
def test_mega_gate_sigmoid_bf16() -> None:
    torch.manual_seed(3)
    assert deep_gemm.bf16_mega_gate_supports_sigmoid_bf16 is True

    for num_tokens, hidden, num_routed_experts, options in (
            (16, 4096, 256, dict()),
            (129, 4352, 260, dict(with_image_bias=True, with_mask=True)),
            (512, 7168, 384, dict()),
            (2048, 4096, 128, dict(with_physical_map=False))):
        inputs = make_exact_logit_inputs(num_tokens, hidden, num_routed_experts, **options)
        logits = run_reference_gemm(inputs)
        assert torch.equal(logits * 1024, (logits * 1024).round()), 'logits must stay exact multiples of 1/1024'
        rounded = logits.bfloat16().float() != logits
        assert rounded.float().mean().item() > 0.5, 'test logits must exercise the BF16 rounding'

        outputs = make_outputs(inputs, with_unmapped_topk_idx=True)
        run_mega_gate(inputs, outputs, scoring_func='sigmoid_bf16')
        check_topk_weights(inputs, outputs, logits, inputs['mask'], scoring_func='sigmoid_bf16')

        # Teeth: the same weights against plain-sigmoid scores are well outside the 1e-11 bound
        active = inputs['mask'] if inputs['mask'] is not None else torch.ones(
            (num_tokens,), dtype=torch.bool, device='cuda')
        selected = outputs['unmapped_topk_idx'][active]
        plain = torch.sigmoid(logits[active]).gather(1, selected)
        plain = plain / (plain.sum(dim=1, keepdim=True) + 1e-20) * ROUTED_SCALING_FACTOR
        plain_diff = float(calc_diff(outputs['topk_weights'][active, :NUM_TOPK], plain))
        assert plain_diff > 1e-9, f'sigmoid_bf16 indistinguishable from sigmoid: {plain_diff=}'

        # And plain `sigmoid` on the same inputs still matches its own reference
        sigmoid_outputs = make_outputs(inputs)
        run_mega_gate(inputs, sigmoid_outputs, scoring_func='sigmoid')
        check_topk_weights(inputs, sigmoid_outputs, logits, inputs['mask'], scoring_func='sigmoid')
        print(f' > sigmoid_bf16 (m={num_tokens}, k={hidden}, n={num_routed_experts}): '
              f'matches its reference, plain-sigmoid diff {plain_diff:.1e}')



@test_filter(lambda: get_arch_major() == 10)
@torch.no_grad()
def test_mega_gate_sigmoid() -> None:
    torch.manual_seed(4)

    # Small token counts split K, large ones score on store; both with and without a ranking bias
    for num_tokens, hidden, num_routed_experts in ((16, 7168, 384), (129, 4352, 260), (8192, 7168, 256)):
        for options in (dict(), dict(with_bias=False, with_physical_map=False), dict(with_image_bias=True, with_mask=True)):
            inputs = make_inputs(num_tokens, hidden, num_routed_experts, **options)
            outputs = make_outputs(inputs, with_unmapped_topk_idx=True)
            logits = run_reference_gemm(inputs)
            run_mega_gate(inputs, outputs, scoring_func='sigmoid')
            check_topk_weights(inputs, outputs, logits, inputs['mask'], scoring_func='sigmoid')


@test_filter(lambda: get_arch_major() == 10)
def test_mega_gate_config_query() -> None:
    # Fireworks' packed sigmoid router compares its own split-K against this query, so it must report the same
    # heuristic the launch uses: whole K splits, at least one token block, and gate warps that fit one CTA.
    keys = {'block_tokens', 'num_mma_ctas', 'num_split_k', 'num_expert_groups', 'num_gate_warpgroups', 'num_sms'}
    for num_tokens, hidden, num_routed_experts, num_topk in ((1, 4096, 128, 8), (65, 4096, 128, 8),
                                                             (512, 1664, 384, 6), (8192, 7168, 256, 6)):
        config = deep_gemm.get_bf16_mega_gate_config(num_tokens, hidden, num_routed_experts, num_topk)
        assert set(config) == keys
        assert all(isinstance(value, int) for value in config.values())
        assert 16 <= config['block_tokens'] <= 256
        # K is split into `num_split_k` whole BLOCK_K chunks
        assert hidden % (config['num_split_k'] * 64) == 0
        assert config['num_expert_groups'] * 128 <= num_routed_experts + 127
        # The gate warps share the 1024-thread CTA with the 4 non-epilogue warps (128 threads), so at most
        # 7 whole warpgroups (128 + 7 * 128 == 1024), the heuristics' kNumMaxGateWarpgroups used as blockDim
        assert 1 <= config['num_gate_warpgroups'] <= 7
        assert 0 < config['num_sms'] <= deep_gemm.get_num_sms()
        assert deep_gemm.get_bf16_mega_gate_config(
            num_tokens, hidden, num_routed_experts, num_topk) == config


if __name__ == '__main__':
    test_mega_gate_api_contract()
    test_mega_gate_config_query()
    test_mega_gate_sigmoid()
    test_mega_gate_sigmoid_bf16()
    test_mega_gate_sigmoid_bf16_config()
    test_mega_gate()
