"""Compile fork/upstream integration variants without a GPU or PyTorch.

Usage: python tests/compile_mega_moe_compat.py --output-dir /tmp/mega-moe-compile
Requires nvcc and the CUTLASS submodule. This checks compilation, not GPU results.
Use --variants partial-grid, backward-math, k31-route or inference for the
optional Kimi compatibility and inference-kernel matrices; the default matrix
and CI cost stay unchanged.
"""

import argparse
from pathlib import Path
import subprocess


def cases():
    for kind in ("bf16", "fp8_fp4"):
        for block_m in (32, 240):
            args = [1920, 512, 256, 4, 2, 2, block_m, 128,
                    64 if kind == "bf16" else 128, 16 if block_m == 32 else 40]
            if kind == "fp8_fp4":
                args += [128 if block_m == 32 else 256, 128]
            args += [3840]
            if kind == "fp8_fp4":
                args += [61440]
            args += [3, 1024 if kind == "bf16" else 512, 128, 128, 256,
                     8, 2, "__builtin_inff()", False, "ActivationType::SwiGLU", True]
            if kind == "bf16":
                args += [True]
            args += ["RouteWeightMode::PreDown"]
            if kind == "bf16":
                args += ["CombineOrderMode::FixedTopK"]
            args += [True]
            if kind == "bf16":
                args += [True]
            args += [128]
            header = f"sm100_{kind}_mega_moe_side_lora_forward"
            yield f"side_{kind}_m{block_m}", header, header + "_impl", args

    for bf16 in (False, True):
        args = [512, 256, 4, 32, 128, 128, 128, 128, 3, 8, 2,
                True, bf16, "ActivationType::SwiGLU", False,
                "RouteWeightMode::PreDown", "CombineOrderMode::FixedTopK",
                False, False, True, False, True, True, False, False, False, True]
        yield (f"side_backward_b{int(bf16)}", "sm100_bf16_mega_moe_side_lora_backward",
               "sm100_bf16_mega_moe_side_lora_backward_wave_impl", args)

    for kind in ("bf16", "fp8_fp4"):
        for block_m in (32, 240):
            for shared, training in ((0, False), (1, False), (0, True)):
                args = [1920, 512, 256, 4, shared, 2, block_m, 128, 64 if kind == "bf16" else 128]
                if kind == "fp8_fp4":
                    # Asymmetric L1/L2 store blocks, as `get_block_config_for_mega_moe` selects them
                    args += [16, 16] if block_m == 32 else [24, 8]
                    args += [128 if block_m == 32 else 256, 128]
                else:
                    args += [16 if block_m == 32 else 40]
                args += [1920]
                if kind == "fp8_fp4":
                    args += [30720]
                args += [3, 1024 if kind == "bf16" else 512, 128, 128, 256, 8, 2,
                         "__builtin_inff()", False]
                if kind == "fp8_fp4":
                    args += ["cutlass::detail::float_e2m1_unpacksmem_t"]
                args += ["ActivationType::GeGLU" if training else "ActivationType::SwiGLU", training]
                if kind == "bf16":
                    args += [training]
                args += ["RouteWeightMode::PostDown" if training else "RouteWeightMode::PreDown"]
                if kind == "bf16":
                    args += ["CombineOrderMode::DeepEPV1" if training else "CombineOrderMode::FixedTopK"]
                args += [training, training]
                if kind == "bf16":
                    args += [False]  # Preserve the optional FP32-output template argument.
                header = f"sm100_{kind}_mega_moe"
                yield f"{kind}_m{block_m}_s{shared}_t{int(training)}", header, header + "_impl", args
                if kind == "bf16" and shared == 0:
                    yield (f"separate_fwd_m{block_m}_t{int(training)}", header, header + "_impl",
                           args + ["4.0f", "__builtin_inff()", True])
                if kind == "bf16" and training:
                    for linear_beta in ("__builtin_inff()", "8.0f", "25.0f"):
                        situ_args = args.copy()
                        situ_args[situ_args.index("ActivationType::GeGLU")] = "ActivationType::SiTU"
                        situ_args += ["4.0f", linear_beta]
                        suffix = "unbounded" if linear_beta == "__builtin_inff()" else f"linear{linear_beta[:-3]}"
                        yield f"situ_fwd_m{block_m}_{suffix}", header, header + "_impl", situ_args
                        yield f"situ_fwd_separate_m{block_m}_{suffix}", header, header + "_impl", situ_args + [True]
                if kind == "fp8_fp4" and not training:
                    fp8_args = args.copy()
                    fp8_args[fp8_args.index("cutlass::detail::float_e2m1_unpacksmem_t")] = "cutlass::float_e4m3_t"
                    yield f"fp8_fp8_m{block_m}_s{shared}", header, header + "_impl", fp8_args

    for bf16 in (False, True):
        for block_m in (32, 240):
            args = [512, 256, 4, block_m, 128, 128, 128 if block_m == 32 else 256,
                    128, 3, 8, 2, True, bf16,
                    "ActivationType::GeGLU" if bf16 else "ActivationType::SwiGLU", False,
                    "RouteWeightMode::PostDown", "CombineOrderMode::DeepEPV1",
                    False, False, True, True, True, True]
            yield (f"backward_b{int(bf16)}_m{block_m}", "sm100_fp8_fp4_mega_moe_backward",
                   "sm100_fp8_fp4_mega_moe_backward_wave_impl", args)

            if bf16:
                for activation in ("GeGLU", "SwiGLU"):
                    separate_args = args.copy()
                    separate_args[separate_args.index("ActivationType::GeGLU")] = f"ActivationType::{activation}"
                    separate_args += [False, False, False, "4.0f", "__builtin_inff()", True]
                    yield (f"separate_bwd_m{block_m}_{activation}", "sm100_fp8_fp4_mega_moe_backward",
                           "sm100_fp8_fp4_mega_moe_backward_wave_impl", separate_args)
                for linear_beta in ("__builtin_inff()", "8.0f"):
                    situ_args = args.copy()
                    situ_args[situ_args.index("ActivationType::GeGLU")] = "ActivationType::SiTU"
                    situ_args += [False, False, False, "4.0f", linear_beta]
                    suffix = "linear" if linear_beta == "8.0f" else "unbounded"
                    yield (f"situ_bwd_m{block_m}_{suffix}", "sm100_fp8_fp4_mega_moe_backward",
                           "sm100_fp8_fp4_mega_moe_backward_wave_impl", situ_args)
                    yield (f"situ_bwd_separate_m{block_m}_{suffix}", "sm100_fp8_fp4_mega_moe_backward",
                           "sm100_fp8_fp4_mega_moe_backward_wave_impl", situ_args + [True])

    for combine in (False, True):
        args = ["cute::UMMA::Major::MN", "cute::UMMA::Major::MN", 512, 256, 0,
                128, 256, 16, 4, 32, 32, 128, 4, 128, 128, 1, False, 8, 32,
                False, False, "GemmType::KGroupedContiguous", False,
                "cutlass::bfloat16_t", "epilogue::operators::Identity", 100,
                2, combine, "CombineOrderMode::DeepEPV1", 64 if combine else 0]
        yield f"wgrad_combine{int(combine)}", "sm100_bf16_gemm", "sm100_bf16_gemm_impl", args
        masked_args = args.copy()
        masked_args[7] = 64
        masked_args[9:11] = [128, 128]
        masked_args[18] = 128
        masked_args.append(True)
        yield f"wgrad_masked_tail_combine{int(combine)}", "sm100_bf16_gemm", "sm100_bf16_gemm_impl", masked_args

    for layout in (1, 2):
        yield (f"psum_layout{layout}", "smxx_layout", "transpose_and_pack_strided_fp32_into_ue8m0",
               [512, 48, 16, 4, True, layout])
    yield ("backward_prelude", "sm100_fp8_fp4_mega_moe_backward",
           "sm100_bf16_mega_moe_backward_post_down_prelude",
           [512, 4, 32, 8, 2, "CombineOrderMode::DeepEPV1"])
    yield ("backward_combine", "sm100_mega_moe_backward_combine",
           "sm100_mega_moe_backward_combine_grad_x", [2, 4, "CombineOrderMode::DeepEPV1"])




def inference_cases():
    """Template arguments as the inference host source generators emit them.

    Rows mirror `get_mega_moe_inference_config` output for the serving shape
    (BLOCK_M=240) and for a small batch (BLOCK_M=16/64), so a heuristic change
    fails here instead of on a GPU lane.
    """
    def fp8(num_max_tokens, hidden, intermediate_hidden, num_experts, num_shared, num_topk,
            block_m, store_block_m, sf_block_m, sf_block_n, num_ring_tokens, num_sf_ring_tokens,
            num_stages, num_bytes_per_pull, num_pull_tokens, num_sms, num_ranks, use_locality,
            activation, clamp, situ_beta, situ_linear_beta, fast_math, with_rms_norm,
            weight_dtype, output_dtype):
        return [num_max_tokens, hidden, intermediate_hidden, num_experts, num_shared, num_topk,
                block_m, 128, 128, store_block_m, sf_block_m, sf_block_n,
                num_ring_tokens, num_sf_ring_tokens, num_stages, num_bytes_per_pull, num_pull_tokens,
                128, 128, 256, num_sms, num_ranks, use_locality,
                activation, clamp, situ_beta, situ_linear_beta, fast_math, with_rms_norm,
                weight_dtype, output_dtype]

    def bf16(num_max_tokens, hidden, intermediate_hidden, num_experts, num_shared, num_topk,
             block_m, store_block_m, num_ring_tokens, num_stages, num_bytes_per_pull, num_pull_tokens,
             num_sms, num_ranks, use_locality, clamp, fast_math):
        return [num_max_tokens, hidden, intermediate_hidden, num_experts, num_shared, num_topk,
                block_m, 128, 64, store_block_m, num_ring_tokens, num_stages,
                num_bytes_per_pull, num_pull_tokens, 128, 128, 256, num_sms, num_ranks, use_locality,
                clamp, fast_math]

    infinity = "cute::numeric_limits<float>::infinity()"
    fp4_weights, fp8_weights = "cutlass::detail::float_e2m1_unpacksmem_t", "cutlass::float_e4m3_t"
    yield ("inference_fp8_fp4_serving_swiglu", "sm100_fp8_fp4_mega_moe_inference",
           "sm100_fp8_fp4_mega_moe_inference_impl",
           fp8(8192, 7168, 3072, 384, 1, 6, 240, 40, 256, 128, 405120, 3240960, 5, 3584, 1,
               148, 8, True, "mega_moe::inference::Activation::SwiGLU", "0x1.4p+3f", "0x1p+0f",
               infinity, True, False, fp4_weights, "nv_bfloat16"))
    yield ("inference_fp8_fp4_situ_rms_fp32", "sm100_fp8_fp4_mega_moe_inference",
           "sm100_fp8_fp4_mega_moe_inference_impl",
           fp8(8192, 7168, 3072, 384, 0, 6, 240, 40, 256, 128, 405120, 3240960, 5, 3584, 1,
               148, 8, True, "mega_moe::inference::Activation::SiTU", "0x1.4p+3f", "0x1p+3f",
               "0x1.9p+4f", False, True, fp4_weights, "float"))
    yield ("inference_fp8_fp8_geglu_partial_grid", "sm100_fp8_fp4_mega_moe_inference",
           "sm100_fp8_fp4_mega_moe_inference_impl",
           fp8(8192, 7168, 3072, 384, 1, 6, 240, 40, 256, 128, 405120, 3240960, 5, 3584, 1,
               144, 8, False, "mega_moe::inference::Activation::GeGLU", infinity, "0x1p+0f",
               infinity, True, False, fp8_weights, "nv_bfloat16"))
    yield ("inference_fp8_fp4_small_batch", "sm100_fp8_fp4_mega_moe_inference",
           "sm100_fp8_fp4_mega_moe_inference_impl",
           fp8(512, 2048, 512, 64, 1, 4, 16, 8, 128, 128, 19200, 153600, 11, 2048, 2,
               148, 1, True, "mega_moe::inference::Activation::SwiGLU", "0x1.4p+3f", "0x1p+0f",
               infinity, True, False, fp4_weights, "nv_bfloat16"))
    yield ("inference_bf16_serving_swiglu", "sm100_bf16_mega_moe_inference",
           "sm100_bf16_mega_moe_inference_impl",
           bf16(8192, 7168, 3072, 384, 1, 6, 240, 40, 405120, 6, 3584, 1, 148, 8, True,
                "0x1.4p+3f", True))
    yield ("inference_bf16_small_batch", "sm100_bf16_mega_moe_inference",
           "sm100_bf16_mega_moe_inference_impl",
           bf16(512, 2048, 512, 64, 0, 4, 64, 16, 19200, 10, 4096, 1, 148, 1, False,
                infinity, False))


def selected_cases(variant):
    """Keep optional compile matrices in one harness without monkeypatching it."""
    if variant == "inference":
        for case in inference_cases():
            yield case
        return
    if variant == "k31-route":
        for order in ("DeepEPV1", "FixedTopK"):
            for route_dot in (False, True):
                for dispatch in (False, True):
                    for prepared in (False, True):
                        args = [3584, 8, 32, 140, 2, f"CombineOrderMode::{order}",
                                dispatch, route_dot, True, False, False, False, False,
                                prepared, 256]
                        yield (f"k31_route_{order}_{int(route_dot)}{int(dispatch)}{int(prepared)}",
                               "sm100_fp8_fp4_mega_moe_backward",
                               "sm100_bf16_mega_moe_backward_post_down_prelude", args)
        return
    for name, header, function, args in cases():
        if variant == "compat":
            yield name, header, function, args
        elif variant == "partial-grid" and header == "sm100_bf16_mega_moe":
            # Fill optional SiTU/separate-L1 arguments before locality domains.
            defaults = ["4.0f", "__builtin_inff()", False]
            assert 28 <= len(args) <= 31, (name, args)
            yield f"partial_grid_{name}", header, function, args + defaults[len(args) - 28:] + [False]
        elif variant == "backward-math" and function == "sm100_fp8_fp4_mega_moe_backward_wave_impl":
            assert args[14] is False, (name, args)
            for fast_math in (False, True):
                parameters = args.copy()
                parameters[14] = fast_math
                yield f"{name}_fast{int(fast_math)}", header, function, parameters

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nvcc", default="nvcc")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--case-prefix", default="")
    parser.add_argument("--variants", choices=("compat", "partial-grid", "backward-math", "k31-route", "inference"),
                        default="compat")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    count = 0
    architecture = "sm_103f" if args.variants == "k31-route" else "sm_100a"
    for name, header, function, template_args in selected_cases(args.variants):
        if not name.startswith(args.case_prefix):
            continue
        source = args.output_dir / f"{name}.cu"
        parameters = ", ".join(str(value).lower() if isinstance(value, bool) else str(value)
                               for value in template_args)
        source.write_text(
            f"#include <deep_gemm/impls/{header}.cuh>\nusing namespace deep_gemm;\n"
            f"void instantiate() {{ auto p = reinterpret_cast<void*>(&{function}<{parameters}>); }}\n"
        )
        command = [args.nvcc, "-std=c++20", "--expt-relaxed-constexpr", f"-arch={architecture}",
                   "--cubin", "-O3", "-I", str(root / "deep_gemm/include"),
                   "-I", str(root / "third-party/cutlass/include"), str(source),
                   "-o", str(source.with_suffix(".cubin"))]
        with source.with_suffix(".log").open("w") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"{name} failed; see {source.with_suffix('.log')}")
        count += 1
        print(f"Compiled {name}", flush=True)
    print(f"All {count} CUDA variants compiled successfully.")


if __name__ == "__main__":
    main()
