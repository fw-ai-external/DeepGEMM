#pragma once

#include <cstdint>

#include <cutlass/arch/barrier.h>
#include <cutlass/arch/memory_sm80.h>
#include <cutlass/arch/reg_reconfig.h>

#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/comm/barrier.cuh>
#include <deep_gemm/epilogue/sm100_store_cd.cuh>
#include <deep_gemm/epilogue/sm100_store_cd_swap_ab.cuh>
#include <deep_gemm/epilogue/operators.cuh>
#include <deep_gemm/layout/mega_moe.cuh>
#include <deep_gemm/layout/sym_buffer.cuh>
#include <deep_gemm/mma/sm100.cuh>
#include <deep_gemm/ptx/tma.cuh>
#include <deep_gemm/ptx/ld_st.cuh>
#include <deep_gemm/ptx/tcgen05.cuh>
#include <deep_gemm/ptx/utils.cuh>

namespace deep_gemm {

template <
    uint32_t kHidden, uint32_t kNumExperts, uint32_t BLOCK_M,
    uint32_t kNumSMs, uint32_t kNumThreads,
    CombineOrderMode kCombineOrderMode>
__device__ __forceinline__ void
bf16_mega_moe_reduce_post_down_route(
    const int* expert_counts,
    const cutlass::bfloat16_t* grad_y_unweighted,
    const cutlass::bfloat16_t* down_unweighted,
    float* grad_route_output,
    uint8_t* scratch) {
    constexpr uint32_t kTritonRouteBlockH = [] {
        uint32_t value = 1;
        while (value < kHidden && value < 8192)
            value <<= 1;
        return value;
    }();
    constexpr uint32_t kTritonRouteNumWarps = [] {
        uint32_t value = kTritonRouteBlockH / 256;
        value = value < 4 ? 4 : value;
        return value > 32 ? 32 : value;
    }();
    constexpr uint32_t kTritonRouteThreads =
        kTritonRouteNumWarps * 32;
    constexpr uint32_t kTritonRouteValuesPerThread =
        kTritonRouteBlockH / kTritonRouteThreads;
    DG_STATIC_ASSERT(
        kTritonRouteValuesPerThread == 2 ||
            kTritonRouteValuesPerThread == 4 ||
            kTritonRouteValuesPerThread == 8,
        "Unsupported Triton route reduction width");
    constexpr uint32_t kRouteInputPow2 = [] {
        uint32_t value = 1;
        constexpr uint32_t vectorized_columns = kHidden / 4;
        while (value < 512 &&
               (value << 1) <= vectorized_columns)
            value <<= 1;
        return value;
    }();

    auto* route_lane_sums = reinterpret_cast<float*>(scratch);
    auto* route_control = reinterpret_cast<uint32_t*>(scratch);
    if constexpr (
        kCombineOrderMode != CombineOrderMode::FixedTopK) {
        // A sub-CTA named barrier is not safe while the persistent kernel's
        // earlier role-specific register/barrier phases are still live.
        // Assign one route to the CTA instead. The first Triton-sized thread
        // group keeps exactly the same lane-to-column map and butterfly tree;
        // the remaining threads only participate in CTA phase barriers.
        auto* route_warp_arrivals =
            reinterpret_cast<uint32_t*>(
                scratch +
                kNumThreads * sizeof(float));
        if (threadIdx.x == 0)
            *route_warp_arrivals = 0;
        __syncthreads();
        uint32_t route_pool_block_offset = 0;
        #pragma unroll
        for (uint32_t expert_idx = 0;
             expert_idx < kNumExperts; ++expert_idx) {
            const uint32_t num_tokens =
                static_cast<uint32_t>(
                    __ldg(expert_counts + expert_idx));
            for (uint32_t token_idx = blockIdx.x;
                 token_idx < num_tokens;
                 token_idx += kNumSMs) {
                const uint32_t pool_row =
                    route_pool_block_offset * BLOCK_M +
                    token_idx;
                const uint32_t route_lane = threadIdx.x;
                float grad_route = 0.0f;
                if (route_lane < kTritonRouteThreads) {
                    float grad_y[
                        kTritonRouteValuesPerThread];
                    float down[
                        kTritonRouteValuesPerThread];
                    #pragma unroll
                    for (uint32_t i = 0;
                         i <
                             kTritonRouteValuesPerThread;
                         ++i) {
                        const uint32_t col =
                            route_lane +
                            i * kTritonRouteThreads;
                        grad_y[i] =
                            col < kHidden
                            ? static_cast<float>(
                                  grad_y_unweighted[
                                      static_cast<
                                          uint64_t>(
                                          pool_row) *
                                          kHidden +
                                      col])
                            : 0.0f;
                        down[i] =
                            col < kHidden
                            ? static_cast<float>(
                                  down_unweighted[
                                      static_cast<
                                          uint64_t>(
                                          pool_row) *
                                          kHidden +
                                      col])
                            : 0.0f;
                    }
                    if constexpr (
                        kTritonRouteValuesPerThread == 2) {
                        grad_route = __fmaf_rn(
                            grad_y[0], down[0],
                            __fmul_rn(
                                grad_y[1], down[1]));
                    } else if constexpr (
                        kTritonRouteValuesPerThread == 4) {
                        const float even = __fmaf_rn(
                            grad_y[0], down[0],
                            __fmul_rn(
                                grad_y[2], down[2]));
                        const float odd = __fmaf_rn(
                            grad_y[1], down[1],
                            __fmul_rn(
                                grad_y[3], down[3]));
                        grad_route =
                            __fadd_rn(even, odd);
                    } else {
                        const float pair_02 = __fmaf_rn(
                            grad_y[0], down[0],
                            __fmul_rn(
                                grad_y[2], down[2]));
                        const float pair_13 = __fmaf_rn(
                            grad_y[1], down[1],
                            __fmul_rn(
                                grad_y[3], down[3]));
                        const float pair_46 = __fmaf_rn(
                            grad_y[4], down[4],
                            __fmul_rn(
                                grad_y[6], down[6]));
                        const float pair_57 = __fmaf_rn(
                            grad_y[5], down[5],
                            __fmul_rn(
                                grad_y[7], down[7]));
                        grad_route = __fadd_rn(
                            __fadd_rn(
                                pair_02, pair_46),
                            __fadd_rn(
                                pair_13, pair_57));
                    }
                    #pragma unroll
                    for (uint32_t offset = 16;
                         offset > 0; offset >>= 1) {
                        grad_route = __fadd_rn(
                            grad_route,
                            __shfl_xor_sync(
                                0xffffffff,
                                grad_route, offset));
                    }
                    const uint32_t lane_in_warp =
                        route_lane & 31;
                    if (lane_in_warp == 0) {
                        route_lane_sums[
                            route_lane / 32] =
                            grad_route;
                        __threadfence_block();
                        atomicAdd(
                            route_warp_arrivals, 1u);
                    }
                }
                if (threadIdx.x < 32) {
                    if (threadIdx.x == 0) {
                        while (atomicAdd(
                                   route_warp_arrivals,
                                   0u) !=
                               kTritonRouteNumWarps) {
                        }
                    }
                    __syncwarp();
                    grad_route = route_lane_sums[
                        threadIdx.x &
                        (kTritonRouteNumWarps - 1)];
                    #pragma unroll
                    for (uint32_t offset =
                             kTritonRouteNumWarps / 2;
                         offset > 0; offset >>= 1) {
                        grad_route = __fadd_rn(
                            grad_route,
                            __shfl_xor_sync(
                                0xffffffff,
                                grad_route, offset));
                    }
                }
                if (threadIdx.x == 0)
                    grad_route_output[pool_row] =
                        grad_route;
                __syncthreads();
                if (threadIdx.x == 0)
                    *route_warp_arrivals = 0;
                __syncthreads();
            }
            route_pool_block_offset +=
                math::ceil_div(num_tokens, BLOCK_M);
        }
        return;
    }

    if (threadIdx.x == 0) {
        uint32_t total_route_rows = 0;
        #pragma unroll
        for (uint32_t expert_idx = 0;
             expert_idx < kNumExperts; ++expert_idx) {
            total_route_rows += static_cast<uint32_t>(
                __ldg(expert_counts + expert_idx));
        }
        route_control[0] = total_route_rows;
    }
    __syncthreads();
    const uint32_t total_route_rows = route_control[0];
    const uint32_t route_output_pow2 =
        total_route_rows > 0
        ? 1u << (31 - __clz(total_route_rows))
        : 1u;
    constexpr uint32_t kInitialRouteGroupThreads =
        cute::min(kRouteInputPow2, 32u);
    const uint32_t route_block_height =
        cute::min(
            route_output_pow2,
            512u / kInitialRouteGroupThreads);
    const uint32_t route_group_threads =
        kCombineOrderMode != CombineOrderMode::FixedTopK
        ? kTritonRouteThreads
        : cute::min(
              kRouteInputPow2,
              512u / route_block_height);
    const uint32_t num_route_groups_per_cta =
        kNumThreads / route_group_threads;
    const uint32_t route_group_idx =
        threadIdx.x / route_group_threads;
    const uint32_t route_group_lane_idx =
        threadIdx.x & (route_group_threads - 1);
    const uint32_t global_route_group =
        blockIdx.x * num_route_groups_per_cta +
        route_group_idx;
    const uint32_t num_route_groups =
        kNumSMs * num_route_groups_per_cta;
    uint32_t route_pool_block_offset = 0;

    #pragma unroll
    for (uint32_t expert_idx = 0;
         expert_idx < kNumExperts; ++expert_idx) {
        const uint32_t num_tokens = static_cast<uint32_t>(
            __ldg(expert_counts + expert_idx));
        for (uint32_t token_idx = global_route_group;
             token_idx < num_tokens;
             token_idx += num_route_groups) {
            const uint32_t pool_row =
                route_pool_block_offset * BLOCK_M + token_idx;
            float grad_route = 0.0f;
            if constexpr (
                kCombineOrderMode != CombineOrderMode::FixedTopK) {
                float grad_y[kTritonRouteValuesPerThread];
                float down[kTritonRouteValuesPerThread];
                #pragma unroll
                for (uint32_t i = 0;
                     i < kTritonRouteValuesPerThread; ++i) {
                    const uint32_t col =
                        route_group_lane_idx +
                        i * kTritonRouteThreads;
                    grad_y[i] =
                        col < kHidden
                        ? static_cast<float>(
                              grad_y_unweighted[
                                  static_cast<uint64_t>(pool_row) *
                                      kHidden +
                                  col])
                        : 0.0f;
                    down[i] =
                        col < kHidden
                        ? static_cast<float>(
                              down_unweighted[
                                  static_cast<uint64_t>(pool_row) *
                                      kHidden +
                                  col])
                        : 0.0f;
                }

                if constexpr (kTritonRouteValuesPerThread == 2) {
                    grad_route = __fmaf_rn(
                        grad_y[0], down[0],
                        __fmul_rn(grad_y[1], down[1]));
                } else if constexpr (
                    kTritonRouteValuesPerThread == 4) {
                    const float even = __fmaf_rn(
                        grad_y[0], down[0],
                        __fmul_rn(grad_y[2], down[2]));
                    const float odd = __fmaf_rn(
                        grad_y[1], down[1],
                        __fmul_rn(grad_y[3], down[3]));
                    grad_route = __fadd_rn(even, odd);
                } else {
                    const float pair_02 = __fmaf_rn(
                        grad_y[0], down[0],
                        __fmul_rn(grad_y[2], down[2]));
                    const float pair_13 = __fmaf_rn(
                        grad_y[1], down[1],
                        __fmul_rn(grad_y[3], down[3]));
                    const float pair_46 = __fmaf_rn(
                        grad_y[4], down[4],
                        __fmul_rn(grad_y[6], down[6]));
                    const float pair_57 = __fmaf_rn(
                        grad_y[5], down[5],
                        __fmul_rn(grad_y[7], down[7]));
                    grad_route = __fadd_rn(
                        __fadd_rn(pair_02, pair_46),
                        __fadd_rn(pair_13, pair_57));
                }

                #pragma unroll
                for (uint32_t offset = 16;
                     offset > 0; offset >>= 1) {
                    grad_route = __fadd_rn(
                        grad_route,
                        __shfl_xor_sync(
                            0xffffffff, grad_route, offset));
                }
                const uint32_t warp_in_group =
                    route_group_lane_idx / 32;
                const uint32_t lane_in_warp =
                    route_group_lane_idx & 31;
                if (lane_in_warp == 0) {
                    route_lane_sums[
                        route_group_idx *
                            kTritonRouteNumWarps +
                        warp_in_group] = grad_route;
                }
                ptx::sync_aligned(
                    kTritonRouteThreads, route_group_idx);
                if (warp_in_group == 0) {
                    grad_route = route_lane_sums[
                        route_group_idx *
                            kTritonRouteNumWarps +
                        (lane_in_warp &
                         (kTritonRouteNumWarps - 1))];
                    #pragma unroll
                    for (uint32_t offset =
                             kTritonRouteNumWarps / 2;
                         offset > 0; offset >>= 1) {
                        grad_route = __fadd_rn(
                            grad_route,
                            __shfl_xor_sync(
                                0xffffffff,
                                grad_route, offset));
                    }
                }
            } else {
                float lane_sums[4] = {
                    0.0f, 0.0f, 0.0f, 0.0f};
                for (uint32_t col_base =
                         route_group_lane_idx * 4;
                     col_base < kHidden;
                     col_base += route_group_threads * 4) {
                    #pragma unroll
                    for (uint32_t i = 0; i < 4; ++i) {
                        const uint32_t col = col_base + i;
                        const float grad_y = static_cast<float>(
                            grad_y_unweighted[
                                static_cast<uint64_t>(pool_row) *
                                    kHidden +
                                col]);
                        const float down = static_cast<float>(
                            down_unweighted[
                                static_cast<uint64_t>(pool_row) *
                                    kHidden +
                                col]);
                        lane_sums[i] = __fadd_rn(
                            lane_sums[i],
                            __fmul_rn(grad_y, down));
                    }
                }
                grad_route = __fadd_rn(
                    __fadd_rn(lane_sums[0], lane_sums[1]),
                    lane_sums[2]);
                grad_route =
                    __fadd_rn(grad_route, lane_sums[3]);
                route_lane_sums[threadIdx.x] = grad_route;
                if (route_group_threads > 32) {
                    for (uint32_t offset =
                             route_group_threads / 2;
                         offset >= 32; offset >>= 1) {
                        ptx::sync_aligned(
                            route_group_threads,
                            route_group_idx);
                        if (route_group_lane_idx < offset) {
                            grad_route = __fadd_rn(
                                grad_route,
                                route_lane_sums[
                                    threadIdx.x + offset]);
                            route_lane_sums[threadIdx.x] =
                                grad_route;
                        }
                    }
                }
                if (route_group_lane_idx < 32) {
                    #pragma unroll
                    for (uint32_t offset = 16;
                         offset > 0; offset >>= 1) {
                        grad_route = __fadd_rn(
                            grad_route,
                            __shfl_down_sync(
                                0xffffffff,
                                grad_route, offset));
                    }
                }
            }
            if (route_group_lane_idx == 0)
                grad_route_output[pool_row] = grad_route;
            if (route_group_threads > 32) {
                ptx::sync_aligned(
                    route_group_threads, route_group_idx);
            } else {
                __syncwarp();
            }
        }
        route_pool_block_offset +=
            math::ceil_div(num_tokens, BLOCK_M);
    }
}

template <
    uint32_t kHidden, uint32_t kNumExperts, uint32_t BLOCK_M,
    uint32_t kNumSMs, uint32_t kNumRanks,
    CombineOrderMode kCombineOrderMode,
    bool kDoReverseDispatch = true,
    bool kComputeRouteDot = true,
    bool kWriteWeighted = true,
    bool kWeightedSourceIsRhs = false,
    bool kSynchronizeRanks = true,
    bool kSynchronizeAfterDispatch = true,
    bool kBarrierOnly = false,
    bool kXPrepared = false,
    uint32_t kRoutePreludeThreads = 256,
    bool kSkipUnweightedPadding = false,
    bool kPublishDyBlocks = false>
__device__ __forceinline__ void
sm100_bf16_mega_moe_backward_post_down_prelude_impl(
    const int* expert_counts,
    const layout::Workspace&
        backward_workspace,
    const layout::SymBuffer<kNumRanks>&
        backward_sym_buffer,
    const cutlass::bfloat16_t* backward_grad_y,
    const cutlass::bfloat16_t* backward_x,
    const float* backward_topk_weights,
    float* backward_grad_route,
    const layout::TokenSrcMetadata* token_src_metadata,
    const uint32_t num_topk,
    const uint32_t num_pool_rows,
    cutlass::bfloat16_t* grad_y_unweighted_output,
    cutlass::bfloat16_t* grad_y_weighted_output,
    cutlass::bfloat16_t* x_pool_output,
    float* route_weights_output,
    const cutlass::bfloat16_t* down_unweighted,
    float* grad_route_output,
    uint32_t* dy_block_ready = nullptr) {
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)) || defined(__CLION_IDE__)
    // Preserve the original serial launch. Only the PDL producer uses
    // the smaller CTA and explicit register reservation.
    constexpr uint32_t kNumThreads = kPublishDyBlocks ? 512 : 1024;
    DG_STATIC_ASSERT(!kPublishDyBlocks || kRoutePreludeThreads == 256,
                     "The resource-rebalance producer requires 256 lanes per row");
    constexpr bool kFourRowProducer = kPublishDyBlocks &&
        kNumRanks == 6 && (kNumExperts == 150 || kNumExperts == 22) && kHidden == 3584 &&
        BLOCK_M == 240 && kRoutePreludeThreads == 256;
    constexpr uint32_t kPhysicalRouteThreads =
        kFourRowProducer ? 128 : kRoutePreludeThreads;
    // Private prerequisite for overlapping prepared BF16 W2 output. The
    // caller must use the independently audited prepared consumer, which
    // has no unweighted-dY accesses. Other instantiations keep their stores.
    DG_STATIC_ASSERT(
        !kSkipUnweightedPadding ||
            (kHidden == 3584 &&
             ((kNumExperts == 112 && kNumRanks == 8) ||
              (((kNumExperts == 150 || kNumExperts == 22) && kNumRanks == 6) || (kNumExperts == 64 && kNumRanks == 2))) &&
             (BLOCK_M == 240 || (kNumRanks == 8 && BLOCK_M == 192)) &&
             kCombineOrderMode == CombineOrderMode::DeepEP &&
             kDoReverseDispatch && kComputeRouteDot && kWriteWeighted &&
             !kWeightedSourceIsRhs && !kSynchronizeRanks &&
             (!kSynchronizeAfterDispatch || kPublishDyBlocks) &&
             !kBarrierOnly && kXPrepared &&
             (kPhysicalRouteThreads == 256 || kPhysicalRouteThreads == 128)),
        "Unweighted padding suppression requires the audited K3.1 producer");
    DG_STATIC_ASSERT(!kPublishDyBlocks ||
                         (kSkipUnweightedPadding && kSynchronizeAfterDispatch),
                     "dY publication requires producer-side peer retirement");
    if constexpr (kPublishDyBlocks) {
        DG_DEVICE_ASSERT(dy_block_ready != nullptr);
        // Readiness is reset by the preceding ordinary stream launch.
        // Every producer CTA triggers; no producer waits for consumers.
        if (threadIdx.x == 0)
            asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
    if constexpr (kSynchronizeRanks) {
        comm::nvlink_barrier<
            kNumRanks, kNumSMs, kNumThreads, 0, 71>(
            backward_workspace,
            backward_sym_buffer,
            blockIdx.x,
            threadIdx.x,
            []() { __syncthreads(); });
    }
    if constexpr (kBarrierOnly) {
        if constexpr (kSynchronizeAfterDispatch) {
            // Profiling-only completion barrier. Production folds this into
            // the dispatch launch below to avoid an extra kernel launch.
            comm::nvlink_barrier<
                kNumRanks, kNumSMs, kNumThreads, 1, 72>(
                backward_workspace,
                backward_sym_buffer,
                blockIdx.x,
                threadIdx.x,
                []() { __syncthreads(); });
        }
        return;
    }
    constexpr uint32_t kTritonRouteBlockH = [] {
        uint32_t value = 1;
        while (value < kHidden && value < 8192)
            value <<= 1;
        return value;
    }();
    constexpr uint32_t kTritonRouteNumWarps = [] {
        uint32_t value = kTritonRouteBlockH / 256;
        value = value < 4 ? 4 : value;
        return value > 32 ? 32 : value;
    }();
    constexpr uint32_t kTritonRouteThreads =
        kTritonRouteNumWarps * 32;
    constexpr uint32_t kTritonRouteValuesPerThread =
        kTritonRouteBlockH / kTritonRouteThreads;
    // K3.1 has 512 logical reduction lanes. Reuse the exact virtual-lane
    // reduction with 128 or 256 physical lanes per independent row
    // while preserving every FMA and warp-reduction operation.
    constexpr bool kVirtualizeK31RouteLanes =
        kHidden == 3584 &&
        (kPhysicalRouteThreads == 256 || kPhysicalRouteThreads == 128) &&
        kCombineOrderMode != CombineOrderMode::FixedTopK &&
        kComputeRouteDot;
    constexpr bool kVirtualizeRouteLanes =
        kPhysicalRouteThreads == 128 || kVirtualizeK31RouteLanes;
    DG_STATIC_ASSERT(
        kPhysicalRouteThreads == 128 ||
            kPhysicalRouteThreads == 256,
        "POST_DOWN route prelude requires 128 or 256 physical threads");
    DG_STATIC_ASSERT(
        !kVirtualizeRouteLanes || kVirtualizeK31RouteLanes ||
            (kHidden == 2048 &&
             kCombineOrderMode !=
                 CombineOrderMode::FixedTopK &&
             kComputeRouteDot),
        "128-thread route prelude requires an exact "
        "non-fixed H=2048 or H=3584 route-dot path");
    constexpr uint32_t kExactRouteGroupThreads =
        kVirtualizeRouteLanes
        ? kPhysicalRouteThreads
        : kTritonRouteThreads;
    constexpr uint32_t kRouteVirtualLanes =
        kTritonRouteThreads /
        kExactRouteGroupThreads;
    DG_STATIC_ASSERT(
        kRouteVirtualLanes == 1 ||
            kRouteVirtualLanes == 2 || kRouteVirtualLanes == 4,
        "Unsupported POST_DOWN route lane virtualization");
    DG_STATIC_ASSERT(
        kTritonRouteValuesPerThread == 2 ||
            kTritonRouteValuesPerThread == 4 ||
            kTritonRouteValuesPerThread == 8,
        "Unsupported Triton route reduction width");
    constexpr uint32_t kRouteInputPow2 = [] {
        uint32_t value = 1;
        constexpr uint32_t vectorized_columns =
            kHidden / 4;
        while (value < 512 &&
               (value << 1) <= vectorized_columns)
            value <<= 1;
        return value;
    }();
    constexpr uint32_t kInitialRouteGroupThreads =
        cute::min(kRouteInputPow2, 32u);

    extern __shared__ __align__(1024) uint8_t scratch[];
    auto* route_lane_sums =
        reinterpret_cast<float*>(scratch);
    auto* route_control =
        reinterpret_cast<uint32_t*>(scratch);
    if (threadIdx.x == 0) {
        uint32_t total_route_rows = 0;
        #pragma unroll
        for (uint32_t expert_idx = 0;
             expert_idx < kNumExperts; ++expert_idx) {
            total_route_rows += static_cast<uint32_t>(
                __ldg(expert_counts + expert_idx));
        }
        route_control[0] = total_route_rows;
    }
    __syncthreads();
    const uint32_t total_route_rows = route_control[0];
    const uint32_t route_output_pow2 =
        total_route_rows > 0
        ? 1u << (31 - __clz(total_route_rows))
        : 1u;
    const uint32_t route_block_height =
        cute::min(
            route_output_pow2,
            512u / kInitialRouteGroupThreads);
    // The dispatch-only launch copies vectorized BF16 payloads and does not
    // need Triton's exact reduction lane map. Use more route groups per CTA
    // so remote reads have enough independent rows to cover NVLink latency.
    const uint32_t route_group_threads =
        !kComputeRouteDot && !kWriteWeighted
        ? cute::min(kRouteInputPow2, 128u)
        : kCombineOrderMode != CombineOrderMode::FixedTopK
        ? kExactRouteGroupThreads
        : cute::min(
              kRouteInputPow2,
              512u / route_block_height);
    const uint32_t num_route_groups_per_cta =
        kNumThreads / route_group_threads;
    const uint32_t route_group_idx =
        threadIdx.x / route_group_threads;
    const uint32_t route_group_lane_idx =
        threadIdx.x & (route_group_threads - 1);
    const uint32_t global_route_group =
        blockIdx.x * num_route_groups_per_cta +
        route_group_idx;
    const uint32_t num_route_groups =
        kNumSMs * num_route_groups_per_cta;
    uint32_t route_pool_block_offset = 0;
    // Spread EP6 expert remainders over row groups.
    // Every row retains its original arithmetic and readiness block.
    constexpr bool kRotateRouteGroups = kPublishDyBlocks && kNumRanks == 6;
    uint32_t route_group_rotation = 0;

    #pragma unroll
    for (uint32_t expert_idx = 0;
         expert_idx < kNumExperts; ++expert_idx) {
        const uint32_t num_tokens = static_cast<uint32_t>(
            __ldg(expert_counts + expert_idx));
        const uint32_t first_route_row = kRotateRouteGroups
            ? (global_route_group + num_route_groups - route_group_rotation) % num_route_groups
            : global_route_group;
        for (uint32_t token_idx = first_route_row;
             token_idx < num_tokens;
             token_idx += num_route_groups) {
            const uint32_t pool_row =
                route_pool_block_offset * BLOCK_M +
                token_idx;
            const cutlass::bfloat16_t* remote_grad_y;
            const cutlass::bfloat16_t* remote_x;
            float fixed_route_weight = 0.0f;
            if constexpr (kDoReverseDispatch) {
                const auto metadata =
                    token_src_metadata[pool_row];
                remote_grad_y =
                    backward_sym_buffer.map(
                        backward_grad_y +
                            static_cast<uint64_t>(
                                metadata.token_idx) *
                                kHidden,
                        metadata.rank_idx);
                if constexpr (kXPrepared) {
                    remote_x =
                        x_pool_output +
                        static_cast<uint64_t>(pool_row) *
                            kHidden;
                } else {
                    remote_x =
                        backward_sym_buffer.map(
                            backward_x +
                                static_cast<uint64_t>(
                                    metadata.token_idx) *
                                    kHidden,
                            metadata.rank_idx);
                }
                const auto* remote_weight =
                    backward_sym_buffer.map(
                        backward_topk_weights +
                            static_cast<uint64_t>(metadata.token_idx) *
                                num_topk + metadata.topk_idx,
                        metadata.rank_idx);
                if constexpr (
                    kCombineOrderMode == CombineOrderMode::FixedTopK &&
                    kWriteWeighted) {
                    // Every lane consumes the published source score directly.
                    // Reading the local score pool after lane 0 stores it has
                    // no inter-lane ordering: ptxas can hoist the other lanes'
                    // loads before that store. Keep the value in each lane.
                    fixed_route_weight = *remote_weight;
                    if (route_group_lane_idx == 0)
                        route_weights_output[pool_row] = fixed_route_weight;
                } else if (route_group_lane_idx == 0) {
                    route_weights_output[pool_row] = *remote_weight;
                }
            } else {
                remote_grad_y =
                    grad_y_unweighted_output +
                    static_cast<uint64_t>(pool_row) *
                        kHidden;
                remote_x =
                    x_pool_output +
                    static_cast<uint64_t>(pool_row) *
                        kHidden;
            }

            float grad_route = 0.0f;
            if constexpr (!kComputeRouteDot && !kWriteWeighted) {
                constexpr uint32_t kBF16ValuesPerVector =
                    sizeof(uint4) /
                    sizeof(cutlass::bfloat16_t);
                DG_STATIC_ASSERT(
                    kHidden % kBF16ValuesPerVector == 0,
                    "BF16 dispatch requires vector-aligned hidden");
                for (uint32_t col =
                         route_group_lane_idx *
                         kBF16ValuesPerVector;
                     col < kHidden;
                     col += route_group_threads *
                            kBF16ValuesPerVector) {
                    const uint64_t offset =
                        static_cast<uint64_t>(
                            pool_row) *
                            kHidden +
                        col;
                    reinterpret_cast<uint4*>(
                        grad_y_unweighted_output)[
                        offset /
                        kBF16ValuesPerVector] =
                        reinterpret_cast<
                            const uint4*>(
                            remote_grad_y)[
                            col /
                            kBF16ValuesPerVector];
                    if constexpr (!kXPrepared) {
                        reinterpret_cast<uint4*>(
                            x_pool_output)[
                            offset /
                            kBF16ValuesPerVector] =
                            reinterpret_cast<
                                const uint4*>(
                                remote_x)[
                                col /
                                kBF16ValuesPerVector];
                    }
                }
            } else if constexpr (
                !kComputeRouteDot && kWriteWeighted) {
                const float route_weight =
                    route_weights_output[pool_row];
                for (uint32_t col =
                         route_group_lane_idx;
                     col < kHidden;
                     col += route_group_threads) {
                    const uint64_t offset =
                        static_cast<uint64_t>(
                            pool_row) *
                            kHidden +
                        col;
                    grad_y_weighted_output[offset] =
                        cutlass::bfloat16_t(
                            static_cast<float>(
                                (kWeightedSourceIsRhs
                                     ? down_unweighted[
                                           static_cast<uint64_t>(
                                               pool_row) *
                                               kHidden +
                                           col]
                                     : remote_grad_y[col])) *
                            route_weight);
                }
            } else if constexpr (
                kCombineOrderMode !=
                CombineOrderMode::FixedTopK) {
                if constexpr (kVirtualizeRouteLanes) {
                    if constexpr (kHidden == 3584 && kPhysicalRouteThreads == 128) {
                    // Each physical lane evaluates its virtual logical lanes. Their
                    // FMA and warp-XOR trees remain separate, then each
                    // physical warp publishes the logical Triton partials
                    // for the unchanged second-level reduction.
                    // Publish the group leader's route weight before use.
                    // Store each weighted value while its virtual lane is live.
                    ptx::sync_aligned(kExactRouteGroupThreads, ((kPublishDyBlocks || (kHidden == 3584 && kPhysicalRouteThreads == 128)) ? route_group_idx + 1 : route_group_idx));
                    const float early_route_weight = kWriteWeighted
                        ? route_weights_output[pool_row] : 0.0f;
                    #pragma unroll
                    for (uint32_t virtual_lane = 0;
                     virtual_lane < kRouteVirtualLanes;
                     ++virtual_lane) {
                    const uint32_t logical_route_lane =
                        route_group_lane_idx +
                        virtual_lane *
                            kExactRouteGroupThreads;
                    float grad_y[
                        kTritonRouteValuesPerThread];
                    float down[
                        kTritonRouteValuesPerThread];
                    #pragma unroll
                    for (uint32_t i = 0;
                         i <
                             kTritonRouteValuesPerThread;
                         ++i) {
                        const uint32_t col =
                            logical_route_lane +
                            i * kTritonRouteThreads;
                        grad_y[i] =
                            col < kHidden
                            ? static_cast<float>(
                                  remote_grad_y[col])
                            : 0.0f;
                        down[i] =
                            col < kHidden
                            ? static_cast<float>(
                                  down_unweighted[
                                      static_cast<uint64_t>(
                                          pool_row) *
                                          kHidden +
                                      col])
                            : 0.0f;
                        if constexpr (
                            kDoReverseDispatch &&
                            !kXPrepared) {
                            if (col < kHidden) {
                                x_pool_output[
                                    static_cast<uint64_t>(
                                        pool_row) *
                                        kHidden +
                                    col] =
                                    remote_x[col];
                            }
                        }
                    }
                    // Preserve the exact per-lane values and arithmetic, but
                    // issue all reads before overwriting the retained down pool.
                    // The caller permits exact aliasing or disjoint buffers.
                    #pragma unroll
                    for (uint32_t i = 0;
                         i < kTritonRouteValuesPerThread;
                         ++i) {
                        const uint32_t col = logical_route_lane +
                            i * kTritonRouteThreads;
                        if constexpr (kWriteWeighted) {
                            if (col < kHidden) {
                                grad_y_weighted_output[
                                    static_cast<uint64_t>(pool_row) * kHidden + col] =
                                    cutlass::bfloat16_t(
                                        (kWeightedSourceIsRhs ? down[i] : grad_y[i]) *
                                        early_route_weight);
                            }
                        }
                    }
                    float logical_grad_route;
                    if constexpr (
                        kTritonRouteValuesPerThread ==
                        2) {
                        logical_grad_route = __fmaf_rn(
                            grad_y[0], down[0],
                            __fmul_rn(
                                grad_y[1], down[1]));
                    } else if constexpr (
                        kTritonRouteValuesPerThread ==
                        4) {
                        const float even = __fmaf_rn(
                            grad_y[0], down[0],
                            __fmul_rn(
                                grad_y[2], down[2]));
                        const float odd = __fmaf_rn(
                            grad_y[1], down[1],
                            __fmul_rn(
                                grad_y[3], down[3]));
                        logical_grad_route =
                            __fadd_rn(even, odd);
                    } else {
                        const float pair_02 = __fmaf_rn(
                            grad_y[0], down[0],
                            __fmul_rn(
                                grad_y[2], down[2]));
                        const float pair_13 = __fmaf_rn(
                            grad_y[1], down[1],
                            __fmul_rn(
                                grad_y[3], down[3]));
                        const float pair_46 = __fmaf_rn(
                            grad_y[4], down[4],
                            __fmul_rn(
                                grad_y[6], down[6]));
                        const float pair_57 = __fmaf_rn(
                            grad_y[5], down[5],
                            __fmul_rn(
                                grad_y[7], down[7]));
                        logical_grad_route = __fadd_rn(
                            __fadd_rn(
                                pair_02, pair_46),
                            __fadd_rn(
                                pair_13, pair_57));
                    }
                    #pragma unroll
                    for (uint32_t offset = 16;
                         offset > 0; offset >>= 1) {
                        logical_grad_route = __fadd_rn(
                            logical_grad_route,
                            __shfl_xor_sync(
                                0xffffffff,
                                logical_grad_route,
                                offset));
                    }
                    const uint32_t lane_in_warp =
                        route_group_lane_idx & 31;
                    const uint32_t logical_warp =
                        logical_route_lane / 32;
                    if (lane_in_warp == 0) {
                        route_lane_sums[
                            route_group_idx *
                                kTritonRouteNumWarps +
                            logical_warp] =
                            logical_grad_route;
                    }
                }
                ptx::sync_aligned(
                    kExactRouteGroupThreads,
                    ((kPublishDyBlocks || (kHidden == 3584 && kPhysicalRouteThreads == 128)) ? route_group_idx + 1 : route_group_idx));
                const uint32_t physical_warp_in_group =
                    route_group_lane_idx / 32;
                const uint32_t lane_in_warp =
                    route_group_lane_idx & 31;
                if (physical_warp_in_group == 0) {
                    grad_route = route_lane_sums[
                        route_group_idx *
                            kTritonRouteNumWarps +
                        (lane_in_warp &
                         (kTritonRouteNumWarps - 1))];
                    #pragma unroll
                    for (uint32_t offset =
                             kTritonRouteNumWarps / 2;
                         offset > 0; offset >>= 1) {
                        grad_route = __fadd_rn(
                            grad_route,
                            __shfl_xor_sync(
                                0xffffffff,
                                grad_route, offset));
                    }
                }


                    } else {
                    // Each physical lane evaluates two logical lanes. Their
                    // FMA and warp-XOR trees remain separate, then each
                    // physical warp publishes both logical Triton partials
                    // for the unchanged second-level reduction.
                    float weighted_values
                        [kRouteVirtualLanes]
                        [kTritonRouteValuesPerThread];
                    #pragma unroll
                    for (uint32_t virtual_lane = 0;
                     virtual_lane < kRouteVirtualLanes;
                     ++virtual_lane) {
                    const uint32_t logical_route_lane =
                        route_group_lane_idx +
                        virtual_lane *
                            kExactRouteGroupThreads;
                    float grad_y[
                        kTritonRouteValuesPerThread];
                    float down[
                        kTritonRouteValuesPerThread];
                    #pragma unroll
                    for (uint32_t i = 0;
                         i <
                             kTritonRouteValuesPerThread;
                         ++i) {
                        const uint32_t col =
                            logical_route_lane +
                            i * kTritonRouteThreads;
                        grad_y[i] =
                            col < kHidden
                            ? static_cast<float>(
                                  remote_grad_y[col])
                            : 0.0f;
                        down[i] =
                            col < kHidden
                            ? static_cast<float>(
                                  down_unweighted[
                                      static_cast<uint64_t>(
                                          pool_row) *
                                          kHidden +
                                      col])
                            : 0.0f;
                        if constexpr (
                            kDoReverseDispatch &&
                            !kXPrepared) {
                            if (col < kHidden) {
                                x_pool_output[
                                    static_cast<uint64_t>(
                                        pool_row) *
                                        kHidden +
                                    col] =
                                    remote_x[col];
                            }
                        }
                        if constexpr (kWriteWeighted) {
                            weighted_values[virtual_lane][i] =
                                kWeightedSourceIsRhs
                                ? down[i]
                                : grad_y[i];
                        }
                    }
                    float logical_grad_route;
                    if constexpr (
                        kTritonRouteValuesPerThread ==
                        2) {
                        logical_grad_route = __fmaf_rn(
                            grad_y[0], down[0],
                            __fmul_rn(
                                grad_y[1], down[1]));
                    } else if constexpr (
                        kTritonRouteValuesPerThread ==
                        4) {
                        const float even = __fmaf_rn(
                            grad_y[0], down[0],
                            __fmul_rn(
                                grad_y[2], down[2]));
                        const float odd = __fmaf_rn(
                            grad_y[1], down[1],
                            __fmul_rn(
                                grad_y[3], down[3]));
                        logical_grad_route =
                            __fadd_rn(even, odd);
                    } else {
                        const float pair_02 = __fmaf_rn(
                            grad_y[0], down[0],
                            __fmul_rn(
                                grad_y[2], down[2]));
                        const float pair_13 = __fmaf_rn(
                            grad_y[1], down[1],
                            __fmul_rn(
                                grad_y[3], down[3]));
                        const float pair_46 = __fmaf_rn(
                            grad_y[4], down[4],
                            __fmul_rn(
                                grad_y[6], down[6]));
                        const float pair_57 = __fmaf_rn(
                            grad_y[5], down[5],
                            __fmul_rn(
                                grad_y[7], down[7]));
                        logical_grad_route = __fadd_rn(
                            __fadd_rn(
                                pair_02, pair_46),
                            __fadd_rn(
                                pair_13, pair_57));
                    }
                    #pragma unroll
                    for (uint32_t offset = 16;
                         offset > 0; offset >>= 1) {
                        logical_grad_route = __fadd_rn(
                            logical_grad_route,
                            __shfl_xor_sync(
                                0xffffffff,
                                logical_grad_route,
                                offset));
                    }
                    const uint32_t lane_in_warp =
                        route_group_lane_idx & 31;
                    const uint32_t logical_warp =
                        logical_route_lane / 32;
                    if (lane_in_warp == 0) {
                        route_lane_sums[
                            route_group_idx *
                                kTritonRouteNumWarps +
                            logical_warp] =
                            logical_grad_route;
                    }
                }
                ptx::sync_aligned(
                    kExactRouteGroupThreads,
                    ((kPublishDyBlocks || (kHidden == 3584 && kPhysicalRouteThreads == 128)) ? route_group_idx + 1 : route_group_idx));
                const uint32_t physical_warp_in_group =
                    route_group_lane_idx / 32;
                const uint32_t lane_in_warp =
                    route_group_lane_idx & 31;
                if (physical_warp_in_group == 0) {
                    grad_route = route_lane_sums[
                        route_group_idx *
                            kTritonRouteNumWarps +
                        (lane_in_warp &
                         (kTritonRouteNumWarps - 1))];
                    #pragma unroll
                    for (uint32_t offset =
                             kTritonRouteNumWarps / 2;
                         offset > 0; offset >>= 1) {
                        grad_route = __fadd_rn(
                            grad_route,
                            __shfl_xor_sync(
                                0xffffffff,
                                grad_route, offset));
                    }
                }
                if constexpr (kWriteWeighted) {
                    const float route_weight =
                        route_weights_output[pool_row];
                    #pragma unroll
                    for (uint32_t virtual_lane = 0;
                         virtual_lane <
                             kRouteVirtualLanes;
                         ++virtual_lane) {
                        #pragma unroll
                        for (uint32_t i = 0;
                             i <
                                 kTritonRouteValuesPerThread;
                             ++i) {
                            const uint32_t col =
                                route_group_lane_idx +
                                virtual_lane *
                                    kExactRouteGroupThreads +
                                i *
                                    kTritonRouteThreads;
                            if (col < kHidden) {
                                grad_y_weighted_output[
                                    static_cast<uint64_t>(
                                        pool_row) *
                                        kHidden +
                                    col] =
                                    cutlass::bfloat16_t(
                                        weighted_values[
                                            virtual_lane]
                                            [i] *
                                        route_weight);
                            }
                        }
                    }
                }

                    }
                } else {
                    float grad_y[
                        kTritonRouteValuesPerThread];
                    float down[
                        kTritonRouteValuesPerThread];
                    #pragma unroll
                    for (uint32_t i = 0;
                         i <
                             kTritonRouteValuesPerThread;
                         ++i) {
                        const uint32_t col =
                            route_group_lane_idx +
                            i * kTritonRouteThreads;
                        grad_y[i] =
                            col < kHidden
                            ? static_cast<float>(
                                  remote_grad_y[col])
                            : 0.0f;
                        down[i] =
                            col < kHidden
                            ? static_cast<float>(
                                  down_unweighted[
                                      static_cast<uint64_t>(
                                          pool_row) *
                                          kHidden +
                                      col])
                            : 0.0f;
                        if constexpr (
                            kDoReverseDispatch &&
                            !kXPrepared) {
                            if (col < kHidden) {
                                x_pool_output[
                                    static_cast<uint64_t>(
                                        pool_row) *
                                        kHidden +
                                    col] =
                                    remote_x[col];
                            }
                        }
                    }
                    if constexpr (
                        kTritonRouteValuesPerThread ==
                        2) {
                        grad_route = __fmaf_rn(
                            grad_y[0], down[0],
                            __fmul_rn(
                                grad_y[1], down[1]));
                    } else if constexpr (
                        kTritonRouteValuesPerThread ==
                        4) {
                        const float even = __fmaf_rn(
                            grad_y[0], down[0],
                            __fmul_rn(
                                grad_y[2], down[2]));
                        const float odd = __fmaf_rn(
                            grad_y[1], down[1],
                            __fmul_rn(
                                grad_y[3], down[3]));
                        grad_route =
                            __fadd_rn(even, odd);
                    } else {
                        const float pair_02 = __fmaf_rn(
                            grad_y[0], down[0],
                            __fmul_rn(
                                grad_y[2], down[2]));
                        const float pair_13 = __fmaf_rn(
                            grad_y[1], down[1],
                            __fmul_rn(
                                grad_y[3], down[3]));
                        const float pair_46 = __fmaf_rn(
                            grad_y[4], down[4],
                            __fmul_rn(
                                grad_y[6], down[6]));
                        const float pair_57 = __fmaf_rn(
                            grad_y[5], down[5],
                            __fmul_rn(
                                grad_y[7], down[7]));
                        grad_route = __fadd_rn(
                            __fadd_rn(
                                pair_02, pair_46),
                            __fadd_rn(
                                pair_13, pair_57));
                    }
                    #pragma unroll
                    for (uint32_t offset = 16;
                         offset > 0; offset >>= 1) {
                        grad_route = __fadd_rn(
                            grad_route,
                            __shfl_xor_sync(
                                0xffffffff,
                                grad_route, offset));
                    }
                    const uint32_t warp_in_group =
                        route_group_lane_idx / 32;
                    const uint32_t lane_in_warp =
                        route_group_lane_idx & 31;
                    if (lane_in_warp == 0) {
                        route_lane_sums[
                            route_group_idx *
                                kTritonRouteNumWarps +
                            warp_in_group] =
                            grad_route;
                    }
                    ptx::sync_aligned(
                        kTritonRouteThreads,
                        ((kPublishDyBlocks || (kHidden == 3584 && kPhysicalRouteThreads == 128)) ? route_group_idx + 1 : route_group_idx));
                    if (warp_in_group == 0) {
                        grad_route = route_lane_sums[
                            route_group_idx *
                                kTritonRouteNumWarps +
                            (lane_in_warp &
                             (kTritonRouteNumWarps -
                              1))];
                        #pragma unroll
                        for (uint32_t offset =
                                 kTritonRouteNumWarps /
                                 2;
                             offset > 0;
                             offset >>= 1) {
                            grad_route = __fadd_rn(
                                grad_route,
                                __shfl_xor_sync(
                                    0xffffffff,
                                    grad_route,
                                    offset));
                        }
                    }
                    if constexpr (kWriteWeighted) {
                        const float route_weight =
                            route_weights_output[
                                pool_row];
                        #pragma unroll
                        for (uint32_t i = 0;
                             i <
                                 kTritonRouteValuesPerThread;
                             ++i) {
                            const uint32_t col =
                                route_group_lane_idx +
                                i *
                                    kTritonRouteThreads;
                            if (col < kHidden) {
                                grad_y_weighted_output[
                                    static_cast<uint64_t>(
                                        pool_row) *
                                        kHidden +
                                    col] =
                                    cutlass::bfloat16_t(
                                        (kWeightedSourceIsRhs
                                             ? down[i]
                                             : grad_y[i]) *
                                        route_weight);
                            }
                        }
                    }
                }
            } else {
                float lane_sums[4] = {
                    0.0f, 0.0f, 0.0f, 0.0f};
                const float route_weight =
                    kWriteWeighted
                    ? (kDoReverseDispatch ? fixed_route_weight
                                          : route_weights_output[pool_row])
                    : 0.0f;
                if constexpr (
                    kHidden == 3584 && kDoReverseDispatch &&
                    kXPrepared && kWriteWeighted && !kWeightedSourceIsRhs) {
                    // Keep the original four columns per lane and exact
                    // accumulation order. Fetch each contiguous quartet once
                    // instead of issuing dependent scalar BF16 loads.
                    union alignas(8) BF16x4 {
                        uint2 packed;
                        cutlass::bfloat16_t element[4];
                    };
                    const uint64_t row_offset =
                        static_cast<uint64_t>(pool_row) * kHidden;
                    for (uint32_t col_base = route_group_lane_idx * 4;
                         col_base < kHidden;
                         col_base += route_group_threads * 4) {
                        BF16x4 dy_values, down_values, weighted_values;
                        dy_values.packed = *reinterpret_cast<const uint2*>(
                            remote_grad_y + col_base);
                        down_values.packed = *reinterpret_cast<const uint2*>(
                            down_unweighted + row_offset + col_base);
                        #pragma unroll
                        for (uint32_t i = 0; i < 4; ++i) {
                            const float grad_y =
                                static_cast<float>(dy_values.element[i]);
                            const float down =
                                static_cast<float>(down_values.element[i]);
                            weighted_values.element[i] =
                                cutlass::bfloat16_t(grad_y * route_weight);
                            dy_values.element[i] = cutlass::bfloat16_t(grad_y);
                            lane_sums[i] = __fadd_rn(
                                lane_sums[i], __fmul_rn(grad_y, down));
                        }
                        // All four RHS values are consumed before the aliased
                        // weighted-DY store can overwrite saved down values.
                        *reinterpret_cast<uint2*>(
                            grad_y_weighted_output + row_offset + col_base) =
                            weighted_values.packed;
                        *reinterpret_cast<uint2*>(
                            grad_y_unweighted_output + row_offset + col_base) =
                            dy_values.packed;
                    }
                } else {
                    for (uint32_t col_base =
                             route_group_lane_idx * 4;
                         col_base < kHidden;
                         col_base +=
                             route_group_threads * 4) {
                        #pragma unroll
                        for (uint32_t i = 0; i < 4; ++i) {
                            const uint32_t col =
                                col_base + i;
                            const float grad_y =
                                static_cast<float>(
                                    remote_grad_y[col]);
                            const float down =
                                static_cast<float>(
                                    down_unweighted[
                                        static_cast<uint64_t>(
                                            pool_row) *
                                            kHidden +
                                        col]);
                            if constexpr (kWriteWeighted) {
                                grad_y_weighted_output[
                                    static_cast<uint64_t>(
                                        pool_row) *
                                        kHidden +
                                    col] =
                                    cutlass::bfloat16_t(
                                        (kWeightedSourceIsRhs
                                             ? down
                                             : grad_y) *
                                        route_weight);
                            }
                            if constexpr (kDoReverseDispatch) {
                                grad_y_unweighted_output[
                                    static_cast<uint64_t>(
                                        pool_row) *
                                        kHidden +
                                    col] =
                                    cutlass::bfloat16_t(
                                        grad_y);
                                if constexpr (!kXPrepared) {
                                    x_pool_output[
                                        static_cast<uint64_t>(
                                            pool_row) *
                                            kHidden +
                                        col] =
                                        remote_x[col];
                                }
                            }
                            lane_sums[i] = __fadd_rn(
                                lane_sums[i],
                                __fmul_rn(
                                    grad_y, down));
                        }
                    }
                }
                grad_route = __fadd_rn(
                    __fadd_rn(
                        lane_sums[0],
                        lane_sums[1]),
                    lane_sums[2]);
                grad_route = __fadd_rn(
                    grad_route, lane_sums[3]);
                route_lane_sums[threadIdx.x] =
                    grad_route;
                if (route_group_threads > 32) {
                    for (uint32_t offset =
                             route_group_threads / 2;
                         offset >= 32;
                         offset >>= 1) {
                        ptx::sync_aligned(
                            route_group_threads,
                            ((kPublishDyBlocks || (kHidden == 3584 && kPhysicalRouteThreads == 128)) ? route_group_idx + 1 : route_group_idx));
                        if (route_group_lane_idx <
                            offset) {
                            grad_route = __fadd_rn(
                                grad_route,
                                route_lane_sums[
                                    threadIdx.x +
                                    offset]);
                            route_lane_sums[
                                threadIdx.x] =
                                grad_route;
                        }
                    }
                }
                if (route_group_lane_idx < 32) {
                    #pragma unroll
                    for (uint32_t offset = 16;
                         offset > 0; offset >>= 1) {
                        grad_route = __fadd_rn(
                            grad_route,
                            __shfl_down_sync(
                                0xffffffff,
                                grad_route, offset));
                    }
                }
            }
            if constexpr (kPublishDyBlocks) {
                if constexpr (kPhysicalRouteThreads == 128 || kNumThreads > kExactRouteGroupThreads) {
                // Each independent route group publishes only its own row.
                // Fence each writer's generic stores before async TMA reads.
                asm volatile("fence.proxy.async.global;" ::: "memory");
                ptx::sync_aligned(route_group_threads, ((kPublishDyBlocks || (kHidden == 3584 && kPhysicalRouteThreads == 128)) ? route_group_idx + 1 : route_group_idx));
                if (route_group_lane_idx == 0) {
                    uint32_t previous;
                    auto* ready = dy_block_ready + route_pool_block_offset +
                                  token_idx / BLOCK_M;
                    // Cumulative RMWs chain every completed row's stores.
                    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                                 : "=r"(previous) : "l"(ready) : "memory");
                }

                } else {
                // All 256 lanes own one row in this guarded specialization.
                // Fence each writer's generic stores before async TMA reads.
                asm volatile("fence.proxy.async.global;" ::: "memory");
                __syncthreads();
                if (threadIdx.x == 0) {
                    uint32_t previous;
                    auto* ready = dy_block_ready + route_pool_block_offset +
                                  token_idx / BLOCK_M;
                    // Cumulative RMWs chain every completed row's stores.
                    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                                 : "=r"(previous) : "l"(ready) : "memory");
                }

                }
            }
            if constexpr (kComputeRouteDot) {
                if (route_group_lane_idx == 0) {
                    grad_route_output[pool_row] =
                        grad_route;
                    if (backward_grad_route != nullptr) {
                        const auto metadata =
                            token_src_metadata[pool_row];
                        auto* remote_grad_route =
                            backward_sym_buffer.map(
                                backward_grad_route +
                                    static_cast<uint64_t>(
                                        metadata.token_idx) *
                                        num_topk +
                                    metadata.topk_idx,
                                metadata.rank_idx);
                        *remote_grad_route = grad_route;
                    }
                }
                // Publication above already joins this row's writers and all
                // readers of route_lane_sums. Only lane zero stores the final
                // score gradient; W2 does not consume that value. Serial
                // instantiations retain their original group join.
                if constexpr (!kPublishDyBlocks) {
                    if (route_group_threads > 32) {
                        ptx::sync_aligned(
                            route_group_threads,
                            ((kPublishDyBlocks || (kHidden == 3584 && kPhysicalRouteThreads == 128)) ? route_group_idx + 1 : route_group_idx));
                    } else {
                        __syncwarp();
                    }
                }
            }
        }
        route_pool_block_offset +=
            math::ceil_div(num_tokens, BLOCK_M);
        if constexpr (kRotateRouteGroups)
            route_group_rotation = (route_group_rotation + num_tokens) % num_route_groups;
    }

    if constexpr (!kPublishDyBlocks) {
    uint32_t padded_pool_blocks = 0;
    #pragma unroll
    for (uint32_t expert_idx = 0;
         expert_idx < kNumExperts; ++expert_idx) {
        const uint32_t num_tokens = static_cast<uint32_t>(
            __ldg(expert_counts + expert_idx));
        const uint32_t num_blocks =
            math::ceil_div(num_tokens, BLOCK_M);
        const uint32_t num_padded_tokens =
            num_blocks * BLOCK_M;
        const uint32_t num_padding_rows =
            num_padded_tokens - num_tokens;
        for (uint64_t linear =
                 static_cast<uint64_t>(blockIdx.x) *
                     kNumThreads +
                 threadIdx.x;
             linear <
                 static_cast<uint64_t>(
                     num_padding_rows) *
                     kHidden;
             linear +=
                 static_cast<uint64_t>(kNumSMs) *
                     kNumThreads) {
            const uint32_t padding_row =
                linear / kHidden;
            const uint32_t col =
                linear -
                static_cast<uint64_t>(padding_row) *
                    kHidden;
            const uint32_t pool_row =
                padded_pool_blocks * BLOCK_M +
                num_tokens + padding_row;
            const uint64_t offset =
                static_cast<uint64_t>(pool_row) *
                    kHidden +
                col;
            if constexpr (kDoReverseDispatch) {
                if constexpr (!kSkipUnweightedPadding) {
                    grad_y_unweighted_output[offset] =
                        cutlass::bfloat16_t(0.0f);
                }
                if constexpr (!kXPrepared) {
                    x_pool_output[offset] =
                        cutlass::bfloat16_t(0.0f);
                }
            }
            if constexpr (kWriteWeighted) {
                grad_y_weighted_output[offset] =
                    cutlass::bfloat16_t(0.0f);
            }
        }
        for (uint32_t padding_row =
                 blockIdx.x * kNumThreads +
                 threadIdx.x;
             padding_row < num_padding_rows;
             padding_row +=
                 kNumSMs * kNumThreads) {
            const uint32_t pool_row =
                padded_pool_blocks * BLOCK_M +
                num_tokens + padding_row;
            if constexpr (kDoReverseDispatch)
                route_weights_output[pool_row] = 0.0f;
            if constexpr (kComputeRouteDot)
                grad_route_output[pool_row] = 0.0f;
        }
        padded_pool_blocks += num_blocks;
    }
    }  // Concurrent mode initialized padding before publication began.
    if constexpr (kSynchronizeAfterDispatch) {
        // Every rank may reuse its local symmetric grad-y plane as the
        // direct-write grad-x destination as soon as this producer returns.
        // Publish completion only after all peers have finished their remote
        // reads; an entry-only barrier permits checkpoint/replay rank skew to
        // corrupt those in-flight pulls.
        comm::nvlink_barrier<
            kNumRanks, kNumSMs, kNumThreads, 1, 72>(
            backward_workspace,
            backward_sym_buffer,
            blockIdx.x,
            threadIdx.x,
            []() { __syncthreads(); });
    }
    // Rows beyond the final padded expert block are capacity only. No
    // downstream kernel addresses them, so clearing that high-water tail
    // wastes bandwidth and grows with the cached pool margin.
#endif
}

// Keep serial launch bounds independent of the opt-in PDL register cap.
template <
    uint32_t kHidden, uint32_t kNumExperts, uint32_t BLOCK_M,
    uint32_t kNumSMs, uint32_t kNumRanks,
    CombineOrderMode kCombineOrderMode,
    bool kDoReverseDispatch = true,
    bool kComputeRouteDot = true,
    bool kWriteWeighted = true,
    bool kWeightedSourceIsRhs = false,
    bool kSynchronizeRanks = true,
    bool kSynchronizeAfterDispatch = true,
    bool kBarrierOnly = false,
    bool kXPrepared = false,
    uint32_t kRoutePreludeThreads = 256,
    bool kSkipUnweightedPadding = false,
    bool kPublishDyBlocks = false>
CUTLASS_GLOBAL __launch_bounds__(1024, 1) void
sm100_bf16_mega_moe_backward_post_down_prelude(
    const int* expert_counts,
    const __grid_constant__ layout::Workspace
        backward_workspace,
    const __grid_constant__ layout::SymBuffer<kNumRanks>
        backward_sym_buffer,
    const cutlass::bfloat16_t* backward_grad_y,
    const cutlass::bfloat16_t* backward_x,
    const float* backward_topk_weights,
    float* backward_grad_route,
    const layout::TokenSrcMetadata* token_src_metadata,
    const uint32_t num_topk,
    const uint32_t num_pool_rows,
    cutlass::bfloat16_t* grad_y_unweighted_output,
    cutlass::bfloat16_t* grad_y_weighted_output,
    cutlass::bfloat16_t* x_pool_output,
    float* route_weights_output,
    const cutlass::bfloat16_t* down_unweighted,
    float* grad_route_output,
    uint32_t* dy_block_ready = nullptr) {
    DG_STATIC_ASSERT(!kPublishDyBlocks, "Select the matching prelude launch entry point");
    sm100_bf16_mega_moe_backward_post_down_prelude_impl<
        kHidden, kNumExperts, BLOCK_M, kNumSMs, kNumRanks,
        kCombineOrderMode, kDoReverseDispatch, kComputeRouteDot,
        kWriteWeighted, kWeightedSourceIsRhs, kSynchronizeRanks,
        kSynchronizeAfterDispatch, kBarrierOnly, kXPrepared,
        kRoutePreludeThreads, kSkipUnweightedPadding, kPublishDyBlocks>(
        expert_counts, backward_workspace, backward_sym_buffer,
        backward_grad_y, backward_x, backward_topk_weights,
        backward_grad_route, token_src_metadata, num_topk, num_pool_rows,
        grad_y_unweighted_output, grad_y_weighted_output, x_pool_output,
        route_weights_output, down_unweighted, grad_route_output, dy_block_ready);
}

template <
    uint32_t kHidden, uint32_t kNumExperts, uint32_t BLOCK_M,
    uint32_t kNumSMs, uint32_t kNumRanks,
    CombineOrderMode kCombineOrderMode,
    bool kDoReverseDispatch = true,
    bool kComputeRouteDot = true,
    bool kWriteWeighted = true,
    bool kWeightedSourceIsRhs = false,
    bool kSynchronizeRanks = true,
    bool kSynchronizeAfterDispatch = true,
    bool kBarrierOnly = false,
    bool kXPrepared = false,
    uint32_t kRoutePreludeThreads = 256,
    bool kSkipUnweightedPadding = false,
    bool kPublishDyBlocks = false>
CUTLASS_GLOBAL __maxnreg__(56) void
sm100_bf16_mega_moe_backward_post_down_prelude_pipeline(
    const int* expert_counts,
    const __grid_constant__ layout::Workspace
        backward_workspace,
    const __grid_constant__ layout::SymBuffer<kNumRanks>
        backward_sym_buffer,
    const cutlass::bfloat16_t* backward_grad_y,
    const cutlass::bfloat16_t* backward_x,
    const float* backward_topk_weights,
    float* backward_grad_route,
    const layout::TokenSrcMetadata* token_src_metadata,
    const uint32_t num_topk,
    const uint32_t num_pool_rows,
    cutlass::bfloat16_t* grad_y_unweighted_output,
    cutlass::bfloat16_t* grad_y_weighted_output,
    cutlass::bfloat16_t* x_pool_output,
    float* route_weights_output,
    const cutlass::bfloat16_t* down_unweighted,
    float* grad_route_output,
    uint32_t* dy_block_ready = nullptr) {
    DG_STATIC_ASSERT(kPublishDyBlocks, "Select the matching prelude launch entry point");
    sm100_bf16_mega_moe_backward_post_down_prelude_impl<
        kHidden, kNumExperts, BLOCK_M, kNumSMs, kNumRanks,
        kCombineOrderMode, kDoReverseDispatch, kComputeRouteDot,
        kWriteWeighted, kWeightedSourceIsRhs, kSynchronizeRanks,
        kSynchronizeAfterDispatch, kBarrierOnly, kXPrepared,
        kRoutePreludeThreads, kSkipUnweightedPadding, kPublishDyBlocks>(
        expert_counts, backward_workspace, backward_sym_buffer,
        backward_grad_y, backward_x, backward_topk_weights,
        backward_grad_route, token_src_metadata, num_topk, num_pool_rows,
        grad_y_unweighted_output, grad_y_weighted_output, x_pool_output,
        route_weights_output, down_unweighted, grad_route_output, dy_block_ready);
}

template <
    uint32_t kHidden, uint32_t kIntermediateHidden,
    uint32_t kNumExperts,
    uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
    uint32_t SF_BLOCK_M, uint32_t SF_BLOCK_N,
    uint32_t kNumStages,
    uint32_t kNumSMs,
    uint32_t kNumRanks = 1,
    bool kCompileW13Dgrad = true,
    bool kBF16Mode = false,
    ActivationType kActivationType = ActivationType::SwiGLU,
    bool kFastMath = false,
    RouteWeightMode kRouteWeightMode = RouteWeightMode::PreDown,
    CombineOrderMode kCombineOrderMode = CombineOrderMode::FixedTopK,
    bool kInputsPrepared = false,
    bool kDispatchInputsPrepared = false,
    bool kDirectRemoteGradX = false,
    bool kWriteGradXPool = true,
    bool kClearWgradPadding = false,
    bool kComputeRouteGrad = false,
    bool kTraceKernel = false,
    bool kVectorizedGradXStore = false,
    bool kWideGradXStore = false,
    float kSituBeta = 4.0f,
    float kSituLinearBeta = cute::numeric_limits<float>::infinity(),
    bool kSeparateW13 = false,
    uint32_t kNumNonEpilogueThreads = 128,
    uint32_t kNumEpilogueThreads = 128,
    uint32_t kNumThreads =
        kNumNonEpilogueThreads + kNumEpilogueThreads +
        768,
    bool kConsumeDyBlocks = false, int kSplitPhase = 0, bool kCommClaim = false,
    bool kGateUpPrepared = false,
    bool kHasGradHExtra = false,
    bool kWriteWgradInputs = true>
__device__ __forceinline__ void
sm100_fp8_fp4_mega_moe_backward_wave_impl_body(
    const int* expert_counts,
    const layout::SymBuffer<kNumRanks>& backward_sym_buffer,
    const layout::Workspace& backward_workspace,
    const cutlass::bfloat16_t* backward_grad_y,
    const cutlass::bfloat16_t* backward_x,
    const float* backward_topk_weights,
    float* backward_grad_route,
    const layout::TokenSrcMetadata* token_src_metadata,
    const uint32_t num_topk,
    const uint32_t num_pool_rows,
    const uint32_t num_acts_rows,
    const uint32_t acts_sf_stride,
    const cute::TmaDescriptor& tensor_map_acts,
    const cute::TmaDescriptor& tensor_map_acts_sf,
    const cute::TmaDescriptor& tensor_map_weights,
    const cute::TmaDescriptor& tensor_map_weights_sf,
    const cute::TmaDescriptor& tensor_map_output,
    const cute::TmaDescriptor& tensor_map_grad_ye,
    const cute::TmaDescriptor& tensor_map_w2_dequant,
    const cute::TmaDescriptor& tensor_map_w2_weights,
    const cute::TmaDescriptor& tensor_map_w2_scales,
    const cute::TmaDescriptor& tensor_map_w13_dequant,
    const cute::TmaDescriptor& tensor_map_w13_weights,
    const cute::TmaDescriptor& tensor_map_w13_scales,
    const cute::TmaDescriptor& tensor_map_grad_gate_up,
    const cutlass::float_e4m3_t* acts_ptr,
    const uint32_t* acts_sf_ptr,
    const int8_t* w2_weights,
    const float* w2_scales,
    cutlass::bfloat16_t* w2_dequant_scratch,
    const int8_t* w13_weights,
    const float* w13_scales,
    cutlass::bfloat16_t* w13_dequant_scratch,
    const cutlass::bfloat16_t* gate_up_output,
    cutlass::bfloat16_t* grad_ye_output,
    cutlass::bfloat16_t* grad_y_unweighted_output,
    cutlass::bfloat16_t* route_weights,
    float* route_weights_fp32,
    cutlass::bfloat16_t* grad_h_output,
    cutlass::bfloat16_t* grad_gate_up_output,
    cutlass::bfloat16_t* h_act_output,
    cutlass::bfloat16_t* h_weighted_output,
    cutlass::bfloat16_t* x_pool_output,
    cutlass::bfloat16_t* grad_x_pool_output,
    const cutlass::bfloat16_t* down_unweighted_output,
    float* grad_route_output,
    uint32_t* weight_tile_states,
    const uint32_t launch_epoch,
    const float activation_limit,
    uint64_t* kernel_trace,
    const cutlass::bfloat16_t* grad_h_extra = nullptr) {
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)) || defined(__CLION_IDE__)
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    DG_STATIC_ASSERT(
        !kConsumeDyBlocks ||
            (kHidden == 3584 && kIntermediateHidden == 3072 &&
             ((kNumExperts == 112 && kNumRanks == 8) ||
              (((kNumExperts == 150 || kNumExperts == 22) && kNumRanks == 6) || (kNumExperts == 64 && kNumRanks == 2))) &&
             (BLOCK_M == 240 || (kNumRanks == 8 && BLOCK_M == 192)) &&
             kBF16Mode && kCompileW13Dgrad && kInputsPrepared &&
             kDispatchInputsPrepared && kDirectRemoteGradX &&
             !kWriteGradXPool && kClearWgradPadding && kComputeRouteGrad &&
             kSeparateW13 && (kNumThreads == 896 || kNumThreads == 640) &&
             kRouteWeightMode == RouteWeightMode::PostDown &&
             kCombineOrderMode == CombineOrderMode::DeepEP &&
             kActivationType == ActivationType::SiTU),
        "dY consumption requires the audited prepared BF16 consumer");
    const auto acquire_dy_block = [&](uint32_t block, uint32_t rows) {
        if constexpr (kConsumeDyBlocks) {
            if (cute::elect_one_sync()) {
                // Keep diagnostics off the register-critical block path.
                // A bounded wait still fails closed if a producer cannot finish.
                auto* ready = weight_tile_states + block;
                if (ptx::ld_acq(ready) != rows) {
                    const auto started = clock64();
                    while (ptx::ld_acq(ready) != rows) {
                        if (clock64() - started >= comm::kNumTimeoutCycles)
                            asm volatile("trap;" ::: "memory");
                    }
                }
            }
            // Ordinary metadata readers need their own acquire edge; TMA's
            // complete-tx alone does not transmit prior generic operations.
            __syncwarp();
        }
    };
    using Allocator = cute::TMEM::Allocator2Sm;
    using a_dtype_t = cutlass::float_e4m3_t;
    using b_dtype_t = cutlass::detail::float_e2m1_unpacksmem_t;
    using cd_dtype_t = cutlass::bfloat16_t;
    using dgrad_b_dtype_t = cutlass::bfloat16_t;

    constexpr uint32_t kNumEpilogueStages = 2;
    constexpr uint32_t kNumTMAStoreStages = 2;
    constexpr uint32_t kNumDispatchThreads =
        kNumRanks > 1 ? 128 : 0;
    constexpr uint32_t kNumDispatchWarps =
        kNumDispatchThreads / 32;
    constexpr uint32_t kDispatchWarpStart =
        (kNumNonEpilogueThreads + kNumEpilogueThreads) / 32;
    constexpr uint32_t kNumDgradEpilogueThreads =
        kNumThreads - kNumNonEpilogueThreads;
    constexpr uint32_t kGranK = 32;
    constexpr uint32_t kNumUTCCPAlignedElems = 128;
    constexpr uint32_t kNumBlockNs = (2 * kIntermediateHidden) / BLOCK_N;
    constexpr uint32_t kNumDgradBlockNs = kIntermediateHidden / BLOCK_N;
    constexpr uint32_t kNumW13DgradBlockNs = kHidden / BLOCK_N;
    constexpr uint32_t kNumW13DgradSplits =
        kBF16Mode ? 2 : 1;
    constexpr uint32_t LAYOUT_AD_M = 128;
    constexpr uint32_t UMMA_M = LAYOUT_AD_M * 2;
    constexpr uint32_t UMMA_N = kSplitPhase == 4 ? 256 : BLOCK_M;
    constexpr uint32_t UMMA_K = 32;
    constexpr uint32_t DGRAD_BLOCK_K = 64;
    constexpr uint32_t DGRAD_UMMA_K = 16;
    constexpr uint32_t kNumW2WeightTileStates =
        kNumExperts * (kHidden / DGRAD_BLOCK_K) *
        kNumDgradBlockNs;
    constexpr uint32_t LOAD_BLOCK_M = UMMA_N / 2;
    constexpr uint32_t LOAD_BLOCK_N = BLOCK_N;
    constexpr uint32_t STORE_BLOCK_M = 16;
    constexpr uint32_t STORE_BLOCK_N = BLOCK_N;
    constexpr uint32_t kSwizzleAMode = BLOCK_K * sizeof(a_dtype_t);
    constexpr uint32_t kSwizzleBMode = BLOCK_K * sizeof(b_dtype_t);
    constexpr uint32_t kSwizzleCDMode = 128;

    DG_STATIC_ASSERT(kSplitPhase == 0 || kSplitPhase == 1 || kSplitPhase == 2 || kSplitPhase == 4, "Invalid split phase");
    // Comm claim: every phase hands out work through workspace counters, so the kernel finishes with any
    // number of resident CTAs. Only the multi-rank MXFP4 trainer path (serial phases) is supported.
    DG_STATIC_ASSERT(!kCommClaim ||
        (!kBF16Mode && kSplitPhase == 0 && !kConsumeDyBlocks && !kTraceKernel &&
         kCompileW13Dgrad && !kInputsPrepared && !kDispatchInputsPrepared &&
         ((kNumRanks > 1 && kDirectRemoteGradX && kRouteWeightMode == RouteWeightMode::PreDown) ||
          (kNumRanks == 1 && !kDirectRemoteGradX && kWriteGradXPool))),
        "Comm claim requires either multi-rank MXFP4 PRE_DOWN direct grad-x or 1-rank MXFP4 grad-x pool path");
    DG_STATIC_ASSERT(kSplitPhase == 0 ||
        (kBF16Mode && ((kNumRanks == 6 && (kNumExperts == 150 || kNumExperts == 22)) ||
                      (kNumRanks == 8 && kNumExperts == 112) ||
                      (kNumRanks == 2 && kNumExperts == 64 && (kSplitPhase == 1 || kSplitPhase == 2))) &&
         kHidden == 3584 && kIntermediateHidden == 3072 &&
         (BLOCK_M == 240 || (kNumRanks == 8 && BLOCK_M == 192)) &&
         kInputsPrepared && kDispatchInputsPrepared && kConsumeDyBlocks &&
         kCompileW13Dgrad && kDirectRemoteGradX && !kWriteGradXPool &&
         kClearWgradPadding && kSeparateW13 &&
         kRouteWeightMode == RouteWeightMode::PostDown &&
         kCombineOrderMode == CombineOrderMode::DeepEP && !kTraceKernel),
        "Split backward requires the prepared EP2, EP6 or EP8 path");
    constexpr bool kRegisterW13Epilogue =
        (kNumRanks != 2 || kConsumeDyBlocks) && __CUDA_ARCH__ == 1030 && kBF16Mode && kCompileW13Dgrad &&
        kHidden == 3584 && kIntermediateHidden == 3072 &&
        ((kNumExperts == 112 && kNumRanks == 8) ||
         (((kNumExperts == 150 || kNumExperts == 22) && kNumRanks == 6) || (kNumExperts == 64 && kNumRanks == 2))) &&
        (kNumSMs == 148 || (kSplitPhase == 1 && (kNumSMs == 140 || kNumSMs == 132)) ||
         (kSplitPhase >= 2 && (kNumSMs == 96 || (kSplitPhase == 4 && kNumSMs == 104)))) &&
        (BLOCK_M == 240 || (kConsumeDyBlocks && kNumRanks == 8 && BLOCK_M == 192)) &&
        (kNumThreads == 896 || kNumThreads == 640) &&
        kActivationType == ActivationType::SiTU &&
        kRouteWeightMode == RouteWeightMode::PostDown &&
        kCombineOrderMode == CombineOrderMode::DeepEP &&
        kInputsPrepared && kDispatchInputsPrepared && kSeparateW13 &&
        kDirectRemoteGradX && !kWriteGradXPool && kClearWgradPadding &&
        kVectorizedGradXStore && !kWideGradXStore;
    constexpr bool kRegisterW2Epilogue = kRegisterW13Epilogue;
    DG_STATIC_ASSERT(!kGateUpPrepared || (!kBF16Mode && kSplitPhase == 0 && !kConsumeDyBlocks),
                     "Prepared gate/up only skips the MXFP4 L1 replay");
    // MXFP4 W2 SwiGLU epilogue: each warpgroup owns disjoint row slices of the
    // accumulator, so no smem staging or epilogue-wide named barrier.
    constexpr bool kRegW2Fp4 = !kBF16Mode && !kRegisterW2Epilogue && (kActivationType == ActivationType::SwiGLU || kActivationType == ActivationType::GeGLU || kActivationType == ActivationType::SiTU);
    // Private phase4 changes only the W13 logical M tile. Physical expert
    // prefixes, token metadata, W2/dY and remote publication retain BLOCK_M
    // (240, or the EP8 trainer's 192); only W13 logical tasks use256.
    DG_STATIC_ASSERT(kSplitPhase != 4 ||
        (kRegisterW13Epilogue && (kNumRanks == 6 || kNumRanks == 8) && kNumSMs == 104 &&
         kNumThreads == 640 && kNumStages == 5 && UMMA_N == 256),
        "Logical tile256 budget trial requires the guarded persistent104 BF16 W13 path");

    DG_STATIC_ASSERT(kNumNonEpilogueThreads == 128, "Invalid producer thread count");
    DG_STATIC_ASSERT(kNumEpilogueThreads == 128, "Invalid epilogue thread count");
    DG_STATIC_ASSERT(kNumRanks == 1 || kNumDispatchThreads == 128,
                     "Invalid backward dispatch thread count");
    DG_STATIC_ASSERT(BLOCK_M % 16 == 0 && BLOCK_N == 128 && BLOCK_K == 128,
                     "Invalid backward wave tile");
    DG_STATIC_ASSERT(kNumBlockNs % 2 == 0, "Cluster peers must receive adjacent N blocks");
    DG_STATIC_ASSERT(kNumDgradBlockNs % 2 == 0,
                     "Dgrad cluster peers must receive adjacent N blocks");
    DG_STATIC_ASSERT(kNumW13DgradBlockNs % 2 == 0,
                     "W13 dgrad cluster peers must receive adjacent N blocks");
    DG_STATIC_ASSERT(SF_BLOCK_M == math::constexpr_align(BLOCK_M, kNumUTCCPAlignedElems),
                     "Invalid SFA block");
    DG_STATIC_ASSERT(SF_BLOCK_N == BLOCK_N, "Invalid SFB block");
    DG_STATIC_ASSERT(kHidden % BLOCK_K == 0, "Invalid hidden size");
    DG_STATIC_ASSERT(kNumSMs % 2 == 0, "2-CTA clusters require an even SM count");

    constexpr uint32_t kNumW13WeightTileStates =
        kNumExperts *
        ((2 * kIntermediateHidden) / DGRAD_BLOCK_K) *
        kNumW13DgradBlockNs;
    // The prepared EP6 BF16 split consumes W2-prefix entries as dY readiness.
    // Its W13 weights are already BF16, so FP4 dequant-ready states are dead.
    // Preserve the readiness prefix and both count/sense words, changing only
    // their offset. The split static guard above pins this to the audited path.
    constexpr bool kCompactGridSync =
        kBF16Mode && (kSplitPhase == 1 || kSplitPhase == 2 || kSplitPhase == 4);
    auto* phase_count =
        weight_tile_states + kNumW2WeightTileStates +
        (kCompactGridSync ? 0 : kNumW13WeightTileStates);
    auto* phase_sense = phase_count + 1;
    constexpr uint32_t kTraceSiteCount = 22;
    constexpr uint32_t kTraceValueCount = 5;
    constexpr uint32_t kTraceBeginCycle = 0;
    constexpr uint32_t kTraceEndCycle = 1;
    constexpr uint32_t kTraceBeginGlobalNs = 2;
    constexpr uint32_t kTraceEndGlobalNs = 3;
    constexpr uint32_t kTraceSM = 4;
    const auto globaltimer = [] {
        uint64_t value;
        asm volatile(
            "mov.u64 %0, %%globaltimer;" : "=l"(value));
        return value;
    };
    const auto trace_begin = [&](const uint32_t site) {
        if constexpr (kTraceKernel) {
            if (threadIdx.x == 0) {
                auto* values =
                    kernel_trace +
                    (static_cast<uint64_t>(site) * kNumSMs +
                     blockIdx.x) *
                        kTraceValueCount;
                values[kTraceBeginCycle] = clock64();
                values[kTraceBeginGlobalNs] = globaltimer();
                values[kTraceSM] = ptx::get_sm_idx();
            }
        }
    };
    const auto trace_end = [&](const uint32_t site) {
        if constexpr (kTraceKernel) {
            if (threadIdx.x == 0) {
                auto* values =
                    kernel_trace +
                    (static_cast<uint64_t>(site) * kNumSMs +
                     blockIdx.x) *
                        kTraceValueCount;
                values[kTraceEndCycle] = clock64();
                values[kTraceEndGlobalNs] = globaltimer();
            }
        }
    };
    if constexpr (kTraceKernel) {
        DG_STATIC_ASSERT(
            kTraceSiteCount == 22,
            "Update the host trace-site schema with the kernel");
        trace_begin(0);
    }
    const auto full_grid_phase_barrier =
        [&](const uint32_t trace_site) {
        trace_begin(trace_site);
        if (threadIdx.x == 0) {
            const uint32_t old_sense =
                atomicAdd(phase_sense, 0u);
            __threadfence();
            const uint32_t ticket =
                atomicAdd(phase_count, 1u);
            if (ticket == kNumSMs - 1) {
                atomicExch(phase_count, 0u);
                __threadfence();
                atomicAdd(phase_sense, 1u);
            } else {
                while (ptx::ld_acq(phase_sense) ==
                       old_sense) {
                }
            }
        }
        __syncthreads();
        trace_end(trace_site);
    };

    const bool is_leader_cta = cute::block_rank_in_cluster() == 0;
    const uint32_t warp_idx = cutlass::canonical_warp_idx_sync();
    const uint32_t lane_idx = ptx::get_lane_idx();

    if (warp_idx == 0) {
        cute::prefetch_tma_descriptor(&tensor_map_grad_ye);
        cute::prefetch_tma_descriptor(&tensor_map_w2_dequant);
        cute::prefetch_tma_descriptor(&tensor_map_w13_dequant);
        cute::prefetch_tma_descriptor(&tensor_map_grad_gate_up);
        if constexpr (kSeparateW13) {
            static_assert(kBF16Mode);
            cute::prefetch_tma_descriptor(&tensor_map_w13_weights);
        }
        if constexpr (!kBF16Mode) {
            cute::prefetch_tma_descriptor(&tensor_map_acts);
            cute::prefetch_tma_descriptor(&tensor_map_acts_sf);
            cute::prefetch_tma_descriptor(&tensor_map_weights);
            cute::prefetch_tma_descriptor(&tensor_map_weights_sf);
            cute::prefetch_tma_descriptor(&tensor_map_output);
            cute::prefetch_tma_descriptor(&tensor_map_w2_weights);
            cute::prefetch_tma_descriptor(&tensor_map_w2_scales);
            cute::prefetch_tma_descriptor(&tensor_map_w13_weights);
            cute::prefetch_tma_descriptor(&tensor_map_w13_scales);
        }
    }

    constexpr uint32_t SMEM_CD_SIZE_PER_STAGE =
        STORE_BLOCK_M * STORE_BLOCK_N * sizeof(cd_dtype_t);
    constexpr uint32_t SMEM_CD_SIZE = SMEM_CD_SIZE_PER_STAGE * kNumTMAStoreStages;
    constexpr uint32_t SMEM_A_SIZE_PER_STAGE =
        LOAD_BLOCK_M * BLOCK_K * sizeof(a_dtype_t);
    constexpr uint32_t SMEM_B_SIZE_PER_STAGE =
        LOAD_BLOCK_N * BLOCK_K * sizeof(b_dtype_t);
    // Phase4 is BF16 W13-only: no FP8 scale loads or W2 gate/up staging.
    // Place barriers immediately after the operand stages in that specialization.
    constexpr uint32_t SMEM_SFA_SIZE_PER_STAGE =
        kSplitPhase == 4 ? 0 : SF_BLOCK_M * sizeof(uint32_t);
    constexpr uint32_t SMEM_SFB_SIZE_PER_STAGE =
        kSplitPhase == 4 ? 0 : SF_BLOCK_N * sizeof(uint32_t);
    constexpr uint32_t SMEM_DISPATCH_SIZE =
        kNumDispatchWarps * kHidden * sizeof(cd_dtype_t);

    extern __shared__ __align__(1024) uint8_t smem_buffer[];
    auto* smem_gemm_base = smem_buffer + SMEM_DISPATCH_SIZE;
    struct OutputStorage {
        using cd_dtype = cd_dtype_t;
        cd_dtype_t cd[kNumTMAStoreStages][STORE_BLOCK_M * STORE_BLOCK_N];
    };
    DG_STATIC_ASSERT(sizeof(OutputStorage) == SMEM_CD_SIZE, "Backward output storage must preserve the shared memory layout");
    auto& output_storage = *reinterpret_cast<OutputStorage*>(smem_gemm_base);
    auto smem_cd = utils::PatternVisitor([=](const uint32_t& i) {
        return reinterpret_cast<cd_dtype_t*>(
            smem_gemm_base + i * SMEM_CD_SIZE_PER_STAGE);
    });
    auto smem_a = utils::PatternVisitor([=](const uint32_t& i) {
        return reinterpret_cast<a_dtype_t*>(
            smem_gemm_base + SMEM_CD_SIZE +
            i * SMEM_A_SIZE_PER_STAGE);
    });
    auto smem_b = utils::PatternVisitor([=](const uint32_t& i) {
        return reinterpret_cast<b_dtype_t*>(
            smem_gemm_base + SMEM_CD_SIZE +
            kNumStages * SMEM_A_SIZE_PER_STAGE +
            i * SMEM_B_SIZE_PER_STAGE);
    });
    // The dgrad phase aliases the recompute mainloop storage exactly:
    //   FP8 A [BLOCK_M/2, 128] == BF16 A [BLOCK_M/2, 64]
    //   packed-FP4 B [128, 128] == BF16 B [128, 64].
    // W2 is dequantized and transposed directly into the latter by a producer
    // warp, so no persistent weight copy or host-side packing is needed.
    auto smem_dgrad_a = utils::PatternVisitor([=](const uint32_t& i) {
        return reinterpret_cast<cd_dtype_t*>(
            smem_gemm_base + SMEM_CD_SIZE +
            i * SMEM_A_SIZE_PER_STAGE);
    });
    auto smem_dgrad_b = utils::PatternVisitor([=](const uint32_t& i) {
        return reinterpret_cast<dgrad_b_dtype_t*>(
            smem_gemm_base + SMEM_CD_SIZE +
            kNumStages * SMEM_A_SIZE_PER_STAGE +
            i * SMEM_B_SIZE_PER_STAGE);
    });
    DG_STATIC_ASSERT(
        LOAD_BLOCK_M * DGRAD_BLOCK_K * sizeof(cd_dtype_t) ==
            SMEM_A_SIZE_PER_STAGE,
        "Dgrad A alias size mismatch");
    DG_STATIC_ASSERT(
        LOAD_BLOCK_N * DGRAD_BLOCK_K * sizeof(dgrad_b_dtype_t) ==
            SMEM_B_SIZE_PER_STAGE,
        "Dgrad B alias size mismatch");
    auto sf_start_ptr = smem_gemm_base + SMEM_CD_SIZE +
                        kNumStages *
                            (SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE);
    // BF16 skips the FP8 recompute phase, leaving its scale storage idle.
    // Use it for the second activation tile only when the whole tile fits.
    constexpr bool kStageGateUp = kBF16Mode &&
        kNumStages * (SMEM_SFA_SIZE_PER_STAGE + SMEM_SFB_SIZE_PER_STAGE) >=
            STORE_BLOCK_M * BLOCK_N * sizeof(cd_dtype_t);
    DG_STATIC_ASSERT(kSplitPhase != 4 || !kStageGateUp,
                     "W13-only phase must not stage W2 activations");
    auto* smem_up = reinterpret_cast<cd_dtype_t*>(sf_start_ptr);
    auto smem_sfa = utils::PatternVisitor([=](const uint32_t& i) {
        return reinterpret_cast<uint32_t*>(
            sf_start_ptr + i * SMEM_SFA_SIZE_PER_STAGE);
    });
    auto smem_sfb = utils::PatternVisitor([=](const uint32_t& i) {
        return reinterpret_cast<uint32_t*>(
            sf_start_ptr + kNumStages * SMEM_SFA_SIZE_PER_STAGE +
            i * SMEM_SFB_SIZE_PER_STAGE);
    });

    auto barrier_start_ptr = reinterpret_cast<Barrier*>(smem_sfb[kNumStages]);
    auto full_barriers = utils::PatternVisitor(
        [=](const uint32_t& i) { return barrier_start_ptr + i; });
    auto empty_barriers = utils::PatternVisitor(
        [=](const uint32_t& i) { return barrier_start_ptr + kNumStages + i; });
    auto tmem_full_barriers = utils::PatternVisitor([=](const uint32_t& i) {
        return barrier_start_ptr + 2 * kNumStages + i;
    });
    auto tmem_empty_barriers = utils::PatternVisitor([=](const uint32_t& i) {
        return barrier_start_ptr + 2 * kNumStages + kNumEpilogueStages + i;
    });
    auto dispatch_barriers = utils::PatternVisitor([=](const uint32_t& i) {
        return barrier_start_ptr + 2 * kNumStages +
            2 * kNumEpilogueStages + i;
    });
    auto tmem_ptr_in_smem = reinterpret_cast<uint32_t*>(
        barrier_start_ptr + 2 * kNumStages +
        2 * kNumEpilogueStages + kNumDispatchWarps);

    // Comm claim. Work is handed out from counters that follow the grid
    // state words, so any number of resident CTAs finishes the launch. GEMM
    // phases claim N-block pairs through a per-cluster ring; the other phases
    // claim virtual CTA slots and run the stock loop for that slot. Each tile
    // and row runs the same code as the stock kernel, so results match bit
    // for bit. The last CTA to exit resets the counters.
    constexpr uint32_t kCcRecClaim = 0, kCcDgradClaim = 1, kCcW13Claim = 2;
    constexpr uint32_t kCcDq2Claim = 3, kCcDq13Claim = 4, kCcPullClaim = 5;
    constexpr uint32_t kCcXPoolClaim = 6, kCcClearClaim = 7, kCcRouteClaim = 8;
    constexpr uint32_t kCcPadClaim = 9, kCcRecDone = 10, kCcPullDone = 11;
    constexpr uint32_t kCcClearDone = 12, kCcDgradDone = 13, kCcW13Done = 14;
    constexpr uint32_t kCcExit = 15, kCcRankTicket = 16, kCcRankFlag = 20;
    constexpr uint32_t kNumCcCounters = 32;
    constexpr uint32_t kCcRouteDone = 24;
    constexpr uint32_t kCcSkipDequant = 25;
    constexpr uint32_t kCcPostDownClaim = 26, kCcPostDownDone = 27;
    constexpr uint32_t kCcPullChunk = 4, kCcRouteChunk = 4;
    constexpr uint32_t kCcXPoolNamedBarrierIdx = 14;
    constexpr uint32_t kCcRingStages = 4;
    constexpr uint32_t kCcVirtFactor = 8;
    constexpr uint32_t kCcSentinel = 0xffffffffu;
    constexpr uint32_t kCcRecomputeRingWarps = 13;
    constexpr uint32_t kCcDgradRingWarps = 5 + 2 * (kNumDgradEpilogueThreads / 32);
    uint32_t* cc_counters = phase_count + 2;
    auto* cc_smem_base = reinterpret_cast<uint8_t*>(
        (reinterpret_cast<unsigned long long>(tmem_ptr_in_smem + 1) + 15ull) & ~15ull);
    auto* cc_ring_slots = reinterpret_cast<uint4*>(cc_smem_base);
    auto* cc_ring_full = reinterpret_cast<Barrier*>(cc_smem_base + kCcRingStages * sizeof(uint4));
    auto* cc_ring_empty = cc_ring_full + kCcRingStages;
    auto* cc_cta_slot = reinterpret_cast<uint32_t*>(cc_ring_empty + kCcRingStages);
    auto* cc_xpool_slot = cc_cta_slot + 2;
    auto* cc_route_slot = cc_cta_slot + 8;
    uint32_t cc_cta_parity = 0;
    uint32_t cc_ring_stage = 0, cc_ring_phase = 0, cc_ring_tiles = 0;

    const auto cc_st_release = [](uint32_t* ptr, const uint32_t value) {
        asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ptr), "r"(value) : "memory");
    };
    // Every CTA thread calls this; thread 0 claims and shared memory broadcasts.
    const auto cc_claim_cta = [&](const uint32_t idx) -> uint32_t {
        if (threadIdx.x == 0)
            cc_cta_slot[cc_cta_parity] = ptx::atomic_add(cc_counters + idx, 1u);
        __syncthreads();
        const uint32_t value = cc_cta_slot[cc_cta_parity];
        cc_cta_parity ^= 1;
        return value;
    };
    const auto cc_total_blocks = [&](const uint32_t m_tile, const uint32_t num_ns) {
        uint32_t total = 0;
        for (uint32_t i = 0; i < kNumExperts; ++i)
            total += math::ceil_div(static_cast<uint32_t>(__ldg(expert_counts + i)), m_tile) * num_ns;
        return total;
    };
    const auto cc_total_tokens = [&]() {
        uint32_t total = 0;
        for (uint32_t i = 0; i < kNumExperts; ++i)
            total += static_cast<uint32_t>(__ldg(expert_counts + i));
        return total;
    };
    const auto cc_wait_count = [&](const uint32_t idx, const uint32_t expected) {
        comm::wait_until([&]() { return ptx::ld_acq(cc_counters + idx) >= expected; }, [&]() {
            printf("DeepGEMM backward claim wait timeout: rank=%d, sm=%u, counter=%u, value=%u, expected=%u\n",
                   backward_sym_buffer.rank_idx, blockIdx.x, idx, ptx::ld_acq(cc_counters + idx), expected);
        });
    };
    // One thread runs the cross-rank barrier; same protocol as comm::nvlink_barrier.
    const auto cc_rank_barrier = [&](const uint32_t tag) {
        auto* counter_ptr = backward_workspace.get_nvl_barrier_counter_ptr();
        const auto status = ptx::ld_acq(counter_ptr) & 3;
        const auto signal_phase = status & 1, signal_sign = status >> 1;
        auto* signal_ptr = backward_workspace.get_nvl_barrier_signal_ptr(signal_phase);
        __threadfence_system();
        for (uint32_t r = 0; r < kNumRanks; ++r)
            ptx::red_add_rel_sys(backward_sym_buffer.map(signal_ptr, r), signal_sign ? -1 : 1);
        ptx::red_add(counter_ptr, 1u);
        const int target = signal_sign ? 0 : static_cast<int>(kNumRanks);
        comm::wait_until([&]() { return ptx::ld_acq_sys(signal_ptr) == target; }, [&]() {
            printf("DeepGEMM backward claim NVLink barrier timeout: rank=%d, signal=%d, target=%d, tag=%u\n",
                   backward_sym_buffer.rank_idx, ptx::ld_acq_sys(signal_ptr), target, tag);
        });
    };
    // One thread per caller. The first caller on this rank runs the barrier.
    const auto cc_rank_barrier_once = [&](const uint32_t idx) {
        if constexpr (kNumRanks == 1)
            return;
        // Barrier 2 exists only for FixedTopK; keep every rank in the same order.
        const uint32_t prev = idx == 3 && kCombineOrderMode != CombineOrderMode::FixedTopK ? 1 : idx - 1;
        if (idx > 0) {
            comm::wait_until([&]() { return ptx::ld_acq(cc_counters + kCcRankFlag + prev) != 0; }, [&]() {
                printf("DeepGEMM backward claim rank order timeout: rank=%d, idx=%u%c",
                       backward_sym_buffer.rank_idx, idx, 10);
            });
        }
        if (ptx::atomic_add(cc_counters + kCcRankTicket + idx, 1u) == 0) {
            cc_rank_barrier(idx);
            cc_st_release(cc_counters + kCcRankFlag + idx, 1u);
        } else {
            comm::wait_until([&]() { return ptx::ld_acq(cc_counters + kCcRankFlag + idx) != 0; }, [&]() {
                printf("DeepGEMM backward claim rank flag timeout: rank=%d, idx=%u\n",
                       backward_sym_buffer.rank_idx, idx);
            });
        }
    };
    const auto cc_init_ring = [&](const uint32_t num_consumer_warps) {
        if constexpr (kCommClaim) {
            #pragma unroll
            for (uint32_t i = 0; i < kCcRingStages; ++i) {
                cc_ring_full[i].init(1);
                cc_ring_empty[i].init(num_consumer_warps);
            }
        }
    };
    // Leader CTA warp 3: claim N-block pairs and publish them to both CTAs.
    const auto cc_ring_produce = [&](uint32_t* claim_ptr, const uint32_t num_ns, const uint32_t m_tile) {
        const uint32_t num_n_pairs = num_ns / 2;
        uint32_t stage = 0, phase_bit = 0;
        uint32_t expert_idx = 0, pair_base = 0, pool_block_offset = 0;
        uint32_t num_tokens = static_cast<uint32_t>(__ldg(expert_counts));
        uint32_t num_pairs = math::ceil_div(num_tokens, m_tile) * num_n_pairs;
        while (true) {
            cc_ring_empty[stage].wait(phase_bit ^ 1);
            uint32_t ticket = 0;
            if (lane_idx == 0)
                ticket = ptx::atomic_add(claim_ptr, 1u);
            ticket = __shfl_sync(0xffffffff, ticket, 0);
            while (expert_idx < kNumExperts && ticket >= pair_base + num_pairs) {
                pair_base += num_pairs;
                pool_block_offset += math::ceil_div(num_tokens, BLOCK_M);
                if (++expert_idx < kNumExperts) {
                    num_tokens = static_cast<uint32_t>(__ldg(expert_counts + expert_idx));
                    num_pairs = math::ceil_div(num_tokens, m_tile) * num_n_pairs;
                }
            }
            uint4 task = make_uint4(kCcSentinel, 0u, 0u, 0u);
            if (expert_idx < kNumExperts) {
                const uint32_t local = ticket - pair_base;
                const uint32_t m_block_idx = local / num_n_pairs;
                const uint32_t n_pair = local - m_block_idx * num_n_pairs;
                const uint32_t valid_m = cute::min(num_tokens - m_block_idx * m_tile, m_tile);
                task = make_uint4(expert_idx, pool_block_offset, m_block_idx, (n_pair * 2) | (valid_m << 16));
            }
            if (lane_idx < 2) {
                cc_ring_full[stage].arrive_and_expect_tx(sizeof(uint4), lane_idx);
                ptx::st_async_cluster(cc_ring_slots + stage, task, lane_idx, cc_ring_full[stage]);
            }
            __syncwarp();
            stage = stage == kCcRingStages - 1 ? 0 : stage + 1;
            phase_bit ^= stage == 0;
            if (task.x == kCcSentinel)
                break;
        }
        // Consumers do not release the sentinel slot. Wait for every other
        // slot so no remote arrive is in flight when the ring is reinitialized.
        #pragma unroll
        for (uint32_t i = 1; i < kCcRingStages; ++i) {
            cc_ring_empty[stage].wait(phase_bit ^ 1);
            stage = stage == kCcRingStages - 1 ? 0 : stage + 1;
            phase_bit ^= stage == 0;
        }
    };
    // Every consumer warp of both CTAs walks the ring in the same order.
    const auto cc_ring_consume = [&](const auto& func) {
        while (true) {
            cc_ring_full[cc_ring_stage].wait(cc_ring_phase);
            const uint4 task = cc_ring_slots[cc_ring_stage];
            const uint32_t stage = cc_ring_stage;
            cc_ring_stage = cc_ring_stage == kCcRingStages - 1 ? 0 : cc_ring_stage + 1;
            cc_ring_phase ^= cc_ring_stage == 0;
            if (task.x == kCcSentinel)
                break;
            __syncwarp();
            if (lane_idx == 0) {
                ptx::fence_acq_rel_cta();
                cc_ring_empty[stage].arrive(0u);
            }
            ++cc_ring_tiles;
            func(task.x, task.y, task.z,
                 (task.w & 0xffffu) + cute::block_rank_in_cluster(), task.w >> 16);
        }
    };

    constexpr uint32_t kNumAccumTmemCols = UMMA_N * kNumEpilogueStages;
    constexpr uint32_t kNumSFATmemCols = kSplitPhase == 4 ? 0 : SF_BLOCK_M / 32;
    constexpr uint32_t kNumSFBTmemCols = kSplitPhase == 4 ? 0 : SF_BLOCK_N / 32;
    constexpr uint32_t kNumTmemCols =
        utils::get_num_aligned_tmem_cols<
            kNumAccumTmemCols + kNumSFATmemCols + kNumSFBTmemCols>();
    constexpr uint32_t kTmemStartColOfSFA = kNumAccumTmemCols;
    constexpr uint32_t kTmemStartColOfSFB =
        kNumAccumTmemCols + kNumSFATmemCols;
    DG_STATIC_ASSERT(kNumTmemCols <= 512, "Backward recompute exceeds TMEM");
    // BF16-only W13 never reads scale-factor TMEM; keep both accumulators
    // in the same whole512-column allocation as phase2.
    DG_STATIC_ASSERT(kSplitPhase != 4 || kNumTmemCols == 512,
                     "Logical tile256 must retain whole512-column TMEM");

    const bool cc_skip_dequant = kCommClaim && (ptx::ld_acq(cc_counters + kCcSkipDequant) != 0u);
    if constexpr (!kBF16Mode) {
        if (!cc_skip_dequant) {
        // Dequantize W2 exactly once per launch into an ephemeral
        // [expert, dim, H] BF16 workspace.  Keeping the source orientation
        // makes both packed-FP4 reads and BF16 writes coalesced; dgrad consumes
        // it as an MN-major transposed operand.
        constexpr uint32_t kDequantTileK = 256;
        constexpr uint32_t kDequantTileN = LOAD_BLOCK_N;
        constexpr uint32_t kDequantSFsPerK = kDequantTileN / 32;
        constexpr uint32_t kDequantSFsPerTile = kDequantTileK * kDequantSFsPerK;
        constexpr uint32_t kDequantWeightBytes = kDequantTileK * (kDequantTileN / 2);
        constexpr uint32_t kDequantScaleBytes = kDequantSFsPerTile * sizeof(float);
        constexpr uint32_t kDequantStageBytes = kDequantWeightBytes + 2 * kDequantScaleBytes;
        constexpr uint32_t kDequantVecsPerRow = kDequantTileN / 8;
        constexpr uint32_t kDequantVecsPerTile = kDequantTileK * kDequantVecsPerRow;
        constexpr uint32_t kNumDequantKTiles = kHidden / kDequantTileK;
        constexpr uint32_t kNumDequantNTiles = kIntermediateHidden / kDequantTileN;
        constexpr uint32_t kNumDequantTiles = kNumExperts * kNumDequantKTiles * kNumDequantNTiles;
        comm::cluster_sync_with_relaxed_arrive();
        if (warp_idx == 0 && cute::elect_one_sync()) {
            full_barriers[0]->init(1);
            full_barriers[1]->init(1);
            cutlass::arch::fence_barrier_init();
        }
        comm::cluster_sync_with_relaxed_arrive();

        auto issue_w2_tma = [&](uint32_t tile_idx, uint32_t stage) {
            const uint32_t n_tile_idx = tile_idx % kNumDequantNTiles;
            const uint32_t k_expert_tile_idx = tile_idx / kNumDequantNTiles;
            const uint32_t k_tile_idx = k_expert_tile_idx % kNumDequantKTiles;
            const uint32_t expert_idx = k_expert_tile_idx / kNumDequantKTiles;
            const uint32_t global_k_base = k_tile_idx * kDequantTileK;
            const uint32_t global_n_base = n_tile_idx * kDequantTileN;
            auto* base = smem_buffer + stage * kDequantStageBytes;
            if (warp_idx == 0 && cute::elect_one_sync()) {
                tma::copy<kDequantTileN / 2, kDequantTileK, 0, int8_t>(
                    &tensor_map_w2_weights, full_barriers[stage],
                    reinterpret_cast<int8_t*>(base), global_n_base / 2,
                    expert_idx * kHidden + global_k_base);
                tma::copy<kDequantSFsPerK, kDequantTileK, 0, float>(
                    &tensor_map_w2_scales, full_barriers[stage],
                    reinterpret_cast<float*>(base + kDequantWeightBytes), global_n_base / 32,
                    expert_idx * kHidden + global_k_base);
                full_barriers[stage]->arrive_and_expect_tx(kDequantWeightBytes + kDequantScaleBytes);
            }
        };

        uint32_t w2_phase[2] = {0, 0};
        constexpr uint32_t kNumDq2Units = kCommClaim ? kNumSMs * kCcVirtFactor : 1;
        const uint32_t w2_stride = kCommClaim ? kNumDq2Units : kNumSMs;
        for (uint32_t dq_unit = kCommClaim ? cc_claim_cta(kCcDq2Claim) : 0;
             dq_unit < kNumDq2Units;
             dq_unit = kCommClaim ? cc_claim_cta(kCcDq2Claim) : kNumDq2Units) {
            uint32_t first_tile = kCommClaim ? dq_unit : blockIdx.x;
            if (first_tile >= kNumDequantTiles) continue;
            uint32_t stage = 0;
            issue_w2_tma(first_tile, stage);
            for (uint32_t tile_idx = first_tile; tile_idx < kNumDequantTiles; tile_idx += w2_stride) {
                const uint32_t next_tile = tile_idx + w2_stride;
                if (next_tile < kNumDequantTiles)
                    issue_w2_tma(next_tile, stage ^ 1);
                full_barriers[stage]->wait(w2_phase[stage]);
                w2_phase[stage] ^= 1;
                __syncthreads();
                auto* base = smem_buffer + stage * kDequantStageBytes;
                auto* dequant_weights = reinterpret_cast<int8_t*>(base);
                auto* dequant_scales = reinterpret_cast<float*>(base + kDequantWeightBytes);
                auto* dequant_scale_half2 = reinterpret_cast<uint32_t*>(base + kDequantWeightBytes + kDequantScaleBytes);
                for (uint32_t scale_idx = threadIdx.x; scale_idx < kDequantSFsPerTile; scale_idx += kNumThreads) {
                    const auto scale_half2 = __float2half2_rn(dequant_scales[scale_idx]);
                    dequant_scale_half2[scale_idx] = *reinterpret_cast<const uint32_t*>(&scale_half2);
                }
                __syncthreads();
                const uint32_t n_tile_idx = tile_idx % kNumDequantNTiles;
                const uint32_t k_expert_tile_idx = tile_idx / kNumDequantNTiles;
                const uint32_t k_tile_idx = k_expert_tile_idx % kNumDequantKTiles;
                const uint32_t expert_idx = k_expert_tile_idx / kNumDequantKTiles;
                const uint32_t global_k_base = k_tile_idx * kDequantTileK;
                const uint32_t global_n_base = n_tile_idx * kDequantTileN;
                for (uint32_t vec_idx = threadIdx.x; vec_idx < kDequantVecsPerTile; vec_idx += kNumThreads) {
                    const uint32_t local_k = vec_idx / kDequantVecsPerRow;
                    const uint32_t local_n_vec = vec_idx - local_k * kDequantVecsPerRow;
                    const uint32_t global_k = global_k_base + local_k;
                    const uint32_t packed4 = *reinterpret_cast<const uint32_t*>(
                        dequant_weights + local_k * (kDequantTileN / 2) + local_n_vec * 4);
                    const uint32_t scale_half2_bits =
                        dequant_scale_half2[local_k * kDequantSFsPerK + (local_n_vec >> 2)];
                    const auto scale_half2 = *reinterpret_cast<const __half2*>(&scale_half2_bits);
                    uint32_t out_pairs[4];
                    #pragma unroll
                    for (uint32_t b = 0; b < 4; ++b) {
                        uint32_t fp16x2;
                        asm volatile(
                            "{\n"
                            ".reg .b8 fp4;\n"
                            ".reg .b8 unused1, unused2, unused3;\n"
                            "mov.b32 {fp4, unused1, unused2, unused3}, %1;\n"
                            "cvt.rn.f16x2.e2m1x2 %0, fp4;\n"
                            "}\n"
                            : "=r"(fp16x2)
                            : "r"((packed4 >> (8 * b)) & 0xffu));
                        const auto vp = __hmul2(*reinterpret_cast<__half2*>(&fp16x2), scale_half2);
                        const auto vbf = __float22bfloat162_rn(__half22float2(vp));
                        out_pairs[b] = *reinterpret_cast<const uint32_t*>(&vbf);
                    }
                    *reinterpret_cast<uint4*>(
                        w2_dequant_scratch +
                        (static_cast<uint64_t>(expert_idx) * kHidden + global_k) * kIntermediateHidden +
                        global_n_base + local_n_vec * 8) =
                        make_uint4(out_pairs[0], out_pairs[1], out_pairs[2], out_pairs[3]);
                }
                __syncthreads();
                if (threadIdx.x < kDequantTileK / DGRAD_BLOCK_K) {
                    const uint32_t dgrad_k_block_idx = k_tile_idx * (kDequantTileK / DGRAD_BLOCK_K) + threadIdx.x;
                    const uint32_t weight_tile_idx =
                        (expert_idx * (kHidden / DGRAD_BLOCK_K) + dgrad_k_block_idx) * kNumDequantNTiles + n_tile_idx;
                    asm volatile("st.release.gpu.global.u32 [%0], %1;"
                                 :: "l"(weight_tile_states + weight_tile_idx), "r"(launch_epoch) : "memory");
                }
                stage ^= 1;
            }
        }

        if constexpr (kCompileW13Dgrad) {
            constexpr uint32_t kW13DequantTileK = 256;
            constexpr uint32_t kW13DequantTileN = LOAD_BLOCK_N;
            constexpr uint32_t kW13DequantSFsPerK = kW13DequantTileN / 32;
            constexpr uint32_t kW13DequantSFsPerTile = kW13DequantTileK * kW13DequantSFsPerK;
            constexpr uint32_t kW13DequantWeightBytes = kW13DequantTileK * (kW13DequantTileN / 2);
            constexpr uint32_t kW13DequantScaleBytes = kW13DequantSFsPerTile * sizeof(float);
            constexpr uint32_t kW13StageBytes = kW13DequantWeightBytes + 2 * kW13DequantScaleBytes;
            constexpr uint32_t kW13VecsPerRow = kW13DequantTileN / 8;
            constexpr uint32_t kW13VecsPerTile = kW13DequantTileK * kW13VecsPerRow;
            constexpr uint32_t kNumW13DequantKTiles = (2 * kIntermediateHidden) / kW13DequantTileK;
            constexpr uint32_t kNumW13DequantNTiles = kHidden / kW13DequantTileN;
            constexpr uint32_t kNumW13DequantTiles = kNumExperts * kNumW13DequantKTiles * kNumW13DequantNTiles;
            const uint32_t w13_launch_epoch = launch_epoch ^ 0x80000000u;
            __syncthreads();

            auto issue_w13_tma = [&](uint32_t tile_idx, uint32_t stage) {
                const uint32_t n_tile_idx = tile_idx % kNumW13DequantNTiles;
                const uint32_t k_expert_tile_idx = tile_idx / kNumW13DequantNTiles;
                const uint32_t k_tile_idx = k_expert_tile_idx % kNumW13DequantKTiles;
                const uint32_t expert_idx = k_expert_tile_idx / kNumW13DequantKTiles;
                const uint32_t global_k_base = k_tile_idx * kW13DequantTileK;
                const uint32_t global_n_base = n_tile_idx * kW13DequantTileN;
                auto* base = smem_buffer + stage * kW13StageBytes;
                if (warp_idx == 0 && cute::elect_one_sync()) {
                    tma::copy<kW13DequantTileN / 2, kW13DequantTileK, 0, int8_t>(
                        &tensor_map_w13_weights, full_barriers[stage],
                        reinterpret_cast<int8_t*>(base), global_n_base / 2,
                        expert_idx * (2 * kIntermediateHidden) + global_k_base);
                    tma::copy<kW13DequantSFsPerK, kW13DequantTileK, 0, float>(
                        &tensor_map_w13_scales, full_barriers[stage],
                        reinterpret_cast<float*>(base + kW13DequantWeightBytes), global_n_base / 32,
                        expert_idx * (2 * kIntermediateHidden) + global_k_base);
                    full_barriers[stage]->arrive_and_expect_tx(kW13DequantWeightBytes + kW13DequantScaleBytes);
                }
            };

            uint32_t w13_phase[2] = {w2_phase[0], w2_phase[1]};
            constexpr uint32_t kNumDq13Units = kCommClaim ? kNumSMs * kCcVirtFactor : 1;
            const uint32_t w13_stride = kCommClaim ? kNumDq13Units : kNumSMs;
            for (uint32_t dq_unit = kCommClaim ? cc_claim_cta(kCcDq13Claim) : 0;
                 dq_unit < kNumDq13Units;
                 dq_unit = kCommClaim ? cc_claim_cta(kCcDq13Claim) : kNumDq13Units) {
                uint32_t first_tile = kCommClaim ? dq_unit : blockIdx.x;
                if (first_tile >= kNumW13DequantTiles) continue;
                uint32_t stage = 0;
                issue_w13_tma(first_tile, stage);
                for (uint32_t tile_idx = first_tile; tile_idx < kNumW13DequantTiles; tile_idx += w13_stride) {
                    const uint32_t next_tile = tile_idx + w13_stride;
                    if (next_tile < kNumW13DequantTiles)
                        issue_w13_tma(next_tile, stage ^ 1);
                    full_barriers[stage]->wait(w13_phase[stage]);
                    w13_phase[stage] ^= 1;
                    __syncthreads();
                    auto* base = smem_buffer + stage * kW13StageBytes;
                    auto* dequant_weights = reinterpret_cast<int8_t*>(base);
                    auto* dequant_scales = reinterpret_cast<float*>(base + kW13DequantWeightBytes);
                    auto* dequant_scale_half2 = reinterpret_cast<uint32_t*>(base + kW13DequantWeightBytes + kW13DequantScaleBytes);
                    for (uint32_t scale_idx = threadIdx.x; scale_idx < kW13DequantSFsPerTile; scale_idx += kNumThreads) {
                        const auto scale_half2 = __float2half2_rn(dequant_scales[scale_idx]);
                        dequant_scale_half2[scale_idx] = *reinterpret_cast<const uint32_t*>(&scale_half2);
                    }
                    __syncthreads();
                    const uint32_t n_tile_idx = tile_idx % kNumW13DequantNTiles;
                    const uint32_t k_expert_tile_idx = tile_idx / kNumW13DequantNTiles;
                    const uint32_t k_tile_idx = k_expert_tile_idx % kNumW13DequantKTiles;
                    const uint32_t expert_idx = k_expert_tile_idx / kNumW13DequantKTiles;
                    const uint32_t global_k_base = k_tile_idx * kW13DequantTileK;
                    const uint32_t global_n_base = n_tile_idx * kW13DequantTileN;
                    for (uint32_t vec_idx = threadIdx.x; vec_idx < kW13VecsPerTile; vec_idx += kNumThreads) {
                        const uint32_t local_k = vec_idx / kW13VecsPerRow;
                        const uint32_t local_n_vec = vec_idx - local_k * kW13VecsPerRow;
                        const uint32_t global_k = global_k_base + local_k;
                        const uint32_t packed4 = *reinterpret_cast<const uint32_t*>(
                            dequant_weights + local_k * (kW13DequantTileN / 2) + local_n_vec * 4);
                        const uint32_t scale_half2_bits =
                            dequant_scale_half2[local_k * kW13DequantSFsPerK + (local_n_vec >> 2)];
                        const auto scale_half2 = *reinterpret_cast<const __half2*>(&scale_half2_bits);
                        uint32_t out_pairs[4];
                        #pragma unroll
                        for (uint32_t b = 0; b < 4; ++b) {
                            uint32_t fp16x2;
                            asm volatile(
                                "{\n"
                                ".reg .b8 fp4;\n"
                                ".reg .b8 unused1, unused2, unused3;\n"
                                "mov.b32 {fp4, unused1, unused2, unused3}, %1;\n"
                                "cvt.rn.f16x2.e2m1x2 %0, fp4;\n"
                                "}\n"
                                : "=r"(fp16x2)
                                : "r"((packed4 >> (8 * b)) & 0xffu));
                            const auto vp = __hmul2(*reinterpret_cast<__half2*>(&fp16x2), scale_half2);
                            const auto vbf = __float22bfloat162_rn(__half22float2(vp));
                            out_pairs[b] = *reinterpret_cast<const uint32_t*>(&vbf);
                        }
                        *reinterpret_cast<uint4*>(
                            w13_dequant_scratch +
                            (static_cast<uint64_t>(expert_idx) * (2 * kIntermediateHidden) + global_k) * kHidden +
                            global_n_base + local_n_vec * 8) =
                            make_uint4(out_pairs[0], out_pairs[1], out_pairs[2], out_pairs[3]);
                    }
                    __syncthreads();
                    if (threadIdx.x < kW13DequantTileK / DGRAD_BLOCK_K) {
                        const uint32_t dgrad_k_block_idx = k_tile_idx * (kW13DequantTileK / DGRAD_BLOCK_K) + threadIdx.x;
                        const uint32_t weight_tile_idx =
                            (expert_idx * ((2 * kIntermediateHidden) / DGRAD_BLOCK_K) + dgrad_k_block_idx) * kNumW13DequantNTiles +
                            n_tile_idx;
                        asm volatile("st.release.gpu.global.u32 [%0], %1;"
                                     :: "l"(weight_tile_states + kNumW2WeightTileStates + weight_tile_idx), "r"(w13_launch_epoch) : "memory");
                    }
                    stage ^= 1;
                }
            }
        }
        }
    }
    trace_begin(1);
    comm::cluster_sync_with_relaxed_arrive();
    trace_end(1);
    if (warp_idx == 0 && cute::elect_one_sync()) {
        #pragma unroll
        for (uint32_t i = 0; i < kNumStages; ++i) {
            full_barriers[i]->init(4);
            empty_barriers[i]->init(1);
        }
        #pragma unroll
        for (uint32_t i = 0; i < kNumEpilogueStages; ++i) {
            tmem_full_barriers[i]->init(1);
            tmem_empty_barriers[i]->init(2 * kNumEpilogueThreads);
        }
        #pragma unroll
        for (uint32_t i = 0; i < kNumDispatchWarps; ++i)
            dispatch_barriers[i]->init(1);
        cc_init_ring(kCcRecomputeRingWarps);
        cutlass::arch::fence_barrier_init();
    } else if (warp_idx == 1) {
        Allocator().allocate(kNumTmemCols, tmem_ptr_in_smem);
    }
    trace_begin(2);
    comm::cluster_sync_with_relaxed_arrive();
    trace_end(2);

    // Every role walks this deterministic schedule independently.  Pool offsets
    // are prefixes of ceil(count/BLOCK_M), matching the forward MegaMoE layout.
    const auto for_each_block = [&](const auto& func) {
        // The caller supplied the forward's exact gate/up: skip the replay.
        if constexpr (kGateUpPrepared)
            return;
        if constexpr (kCommClaim) {
            cc_ring_consume(func);
            return;
        }
        uint32_t next_assigned_block = blockIdx.x;
        uint32_t global_block = 0;
        uint32_t pool_block_offset = 0;
        #pragma unroll
        for (uint32_t expert_idx = 0; expert_idx < kNumExperts; ++expert_idx) {
            const uint32_t num_tokens =
                static_cast<uint32_t>(__ldg(expert_counts + expert_idx));
            const uint32_t num_m_blocks = math::ceil_div(num_tokens, BLOCK_M);
            const uint32_t expert_blocks = num_m_blocks * kNumBlockNs;
            const uint32_t expert_end = global_block + expert_blocks;

            while (next_assigned_block < global_block)
                next_assigned_block += kNumSMs;
            while (next_assigned_block < expert_end) {
                const uint32_t local_block =
                    next_assigned_block - global_block;
                const uint32_t m_block_idx = local_block / kNumBlockNs;
                const uint32_t n_block_idx =
                    local_block - m_block_idx * kNumBlockNs;
                const uint32_t valid_m = cute::min(
                    num_tokens - m_block_idx * BLOCK_M, BLOCK_M);
                func(expert_idx, pool_block_offset, m_block_idx,
                     n_block_idx, valid_m);
                next_assigned_block += kNumSMs;
            }
            global_block = expert_end;
            pool_block_offset += num_m_blocks;
        }
    };

    uint32_t stage_idx = 0;
    uint32_t phase = 0;
    const auto advance_pipeline = [&](uint32_t& k_block_idx) {
        ++k_block_idx;
        stage_idx = stage_idx == kNumStages - 1 ? 0 : stage_idx + 1;
        phase ^= stage_idx == 0;
    };

    constexpr uint32_t kNumProducerRegisters = 40;
    constexpr uint32_t kNumEpilogueRegisters = 208;

    if constexpr (!kBF16Mode) {
      if (warp_idx == 0) {
        cutlass::arch::warpgroup_reg_dealloc<kNumProducerRegisters>();
        for_each_block([&](const uint32_t&, const uint32_t& pool_block_offset,
                           const uint32_t& m_block_idx, const uint32_t&,
                           const uint32_t& valid_m) {
            const uint32_t pool_block_idx =
                pool_block_offset + m_block_idx;
            #pragma unroll
            for (uint32_t k_block_idx = 0;
                 k_block_idx < kHidden / BLOCK_K;
                 advance_pipeline(k_block_idx)) {
                empty_barriers[stage_idx]->wait(phase ^ 1);
                uint32_t m_idx = pool_block_idx * BLOCK_M;
                if (!is_leader_cta)
                    m_idx += math::align(valid_m, 16u) / 2;
                if (cute::elect_one_sync()) {
                    tma::copy<BLOCK_K, LOAD_BLOCK_M, kSwizzleAMode,
                              a_dtype_t>(
                        &tensor_map_acts, full_barriers[stage_idx],
                        smem_a[stage_idx], k_block_idx * BLOCK_K, m_idx, 2);
                    tma::copy<SF_BLOCK_M, 1, 0>(
                        &tensor_map_acts_sf, full_barriers[stage_idx],
                        smem_sfa[stage_idx],
                        pool_block_idx * SF_BLOCK_M, k_block_idx, 2);
                    if (is_leader_cta) {
                        full_barriers[stage_idx]->arrive_and_expect_tx(
                            SMEM_A_SIZE_PER_STAGE * 2 +
                            SF_BLOCK_M * sizeof(uint32_t) * 2);
                    } else {
                        full_barriers[stage_idx]->arrive(0u);
                    }
                }
                __syncwarp();
            }
        });
    } else if (warp_idx == 1) {
        cutlass::arch::warpgroup_reg_dealloc<kNumProducerRegisters>();
        for_each_block([&](const uint32_t& expert_idx, const uint32_t&,
                           const uint32_t&, const uint32_t& n_block_idx,
                           const uint32_t&) {
            #pragma unroll
            for (uint32_t k_block_idx = 0;
                 k_block_idx < kHidden / BLOCK_K;
                 advance_pipeline(k_block_idx)) {
                empty_barriers[stage_idx]->wait(phase ^ 1);
                if (cute::elect_one_sync()) {
                    tma::copy<BLOCK_K, LOAD_BLOCK_N, kSwizzleBMode,
                              b_dtype_t>(
                        &tensor_map_weights, full_barriers[stage_idx],
                        smem_b[stage_idx], k_block_idx * BLOCK_K,
                        expert_idx * 2 * kIntermediateHidden +
                            n_block_idx * BLOCK_N,
                        2);
                    tma::copy<BLOCK_N, 1, 0>(
                        &tensor_map_weights_sf, full_barriers[stage_idx],
                        smem_sfb[stage_idx], n_block_idx * BLOCK_N,
                        expert_idx * (kHidden / (kGranK * 4)) +
                            k_block_idx,
                        2);
                    if (is_leader_cta) {
                        full_barriers[stage_idx]->arrive_and_expect_tx(
                            SMEM_B_SIZE_PER_STAGE +
                            BLOCK_N * sizeof(uint32_t) * 2);
                    } else {
                        full_barriers[stage_idx]->arrive(0u);
                    }
                }
                __syncwarp();
            }
        });
    } else if (warp_idx == 2) {
        cutlass::arch::warpgroup_reg_dealloc<kNumProducerRegisters>();
        if (is_leader_cta) {
            auto instr_desc =
                cute::UMMA::make_instr_desc_block_scaled<
                    b_dtype_t, a_dtype_t, float, cutlass::float_ue8m0_t,
                    UMMA_M, UMMA_N, cute::UMMA::Major::K,
                    cute::UMMA::Major::K>();
            auto sf_desc = mma::sm100::make_sf_desc(nullptr);
            auto a_desc = mma::sm100::make_umma_desc<
                cute::UMMA::Major::K, LOAD_BLOCK_M, BLOCK_K,
                kSwizzleAMode>(smem_a[0], 0, 0);
            auto b_desc = mma::sm100::make_umma_desc<
                cute::UMMA::Major::K, LOAD_BLOCK_N, BLOCK_K,
                kSwizzleBMode>(smem_b[0], 0, 0);
            const uint32_t a_desc_lo = lane_idx < kNumStages
                ? a_desc.lo + lane_idx * SMEM_A_SIZE_PER_STAGE / 16
                : 0;
            const uint32_t b_desc_lo = lane_idx < kNumStages
                ? b_desc.lo + lane_idx * SMEM_B_SIZE_PER_STAGE / 16
                : 0;
            uint32_t current_iter = 0;

            for_each_block([&](const uint32_t&, const uint32_t&,
                               const uint32_t&, const uint32_t&,
                               const uint32_t& valid_m) {
                mma::sm100::update_instr_desc_with_umma_n(
                    instr_desc, math::align(valid_m, 16u));
                const uint32_t accum_stage =
                    current_iter % kNumEpilogueStages;
                const uint32_t accum_phase =
                    (current_iter++ / kNumEpilogueStages) & 1;
                tmem_empty_barriers[accum_stage]->wait(
                    accum_phase ^ 1);
                ptx::tcgen05_after_thread_sync();

                #pragma unroll
                for (uint32_t k_block_idx = 0;
                     k_block_idx < kHidden / BLOCK_K;
                     advance_pipeline(k_block_idx)) {
                    full_barriers[stage_idx]->wait(phase);
                    ptx::tcgen05_after_thread_sync();
                    const uint32_t a_desc_base =
                        ptx::exchange(a_desc_lo, stage_idx);
                    const uint32_t b_desc_base =
                        ptx::exchange(b_desc_lo, stage_idx);
                    if (cute::elect_one_sync()) {
                        using utccp_t =
                            cute::SM100_UTCCP_4x32dp128bit_2cta;
                        #pragma unroll
                        for (uint32_t i = 0;
                             i < SF_BLOCK_M /
                                     kNumUTCCPAlignedElems;
                             ++i) {
                            mma::sm100::replace_smem_desc_addr(
                                sf_desc,
                                smem_sfa[stage_idx] +
                                    i * kNumUTCCPAlignedElems);
                            utccp_t::copy(
                                sf_desc,
                                kTmemStartColOfSFA + i * 4);
                        }
                        mma::sm100::replace_smem_desc_addr(
                            sf_desc, smem_sfb[stage_idx]);
                        utccp_t::copy(sf_desc, kTmemStartColOfSFB);

                        #pragma unroll
                        for (uint32_t k = 0;
                             k < BLOCK_K / UMMA_K; ++k) {
                            const auto runtime_instr_desc =
                                mma::sm100::
                                    make_runtime_instr_desc_with_sf_id(
                                        instr_desc, k, k);
                            a_desc.lo =
                                mma::sm100::advance_umma_desc_lo<
                                    cute::UMMA::Major::K,
                                    LOAD_BLOCK_M, kSwizzleAMode,
                                    a_dtype_t>(
                                    a_desc_base, 0, k * UMMA_K);
                            b_desc.lo =
                                mma::sm100::advance_umma_desc_lo<
                                    cute::UMMA::Major::K,
                                    LOAD_BLOCK_N, kSwizzleBMode,
                                    b_dtype_t>(
                                    b_desc_base, 0, k * UMMA_K);
                            ptx::SM100_MMA_MXF8F6F4_2x1SM_SS::fma(
                                b_desc, a_desc,
                                accum_stage * UMMA_N,
                                k_block_idx > 0 || k > 0,
                                runtime_instr_desc,
                                kTmemStartColOfSFB,
                                kTmemStartColOfSFA);
                        }
                    }
                    __syncwarp();

                    constexpr uint16_t kCTAMask = 0x3;
                    cutlass::arch::umma_arrive_multicast_2x1SM(
                        reinterpret_cast<uint64_t*>(
                            empty_barriers[stage_idx]),
                        kCTAMask);
                    if (k_block_idx ==
                        kHidden / BLOCK_K - 1) {
                        cutlass::arch::
                            umma_arrive_multicast_2x1SM(
                                reinterpret_cast<uint64_t*>(
                                    tmem_full_barriers[
                                        accum_stage]),
                                kCTAMask);
                    }
                    __syncwarp();
                }
            });
            if (current_iter > 0) {
                const uint32_t last = current_iter - 1;
                tmem_empty_barriers[
                    last % kNumEpilogueStages]
                    ->wait((last / kNumEpilogueStages) & 1);
            }
        }
    } else if (warp_idx == 3) {
        cutlass::arch::warpgroup_reg_dealloc<kNumProducerRegisters>();
        if constexpr (kCommClaim && !kGateUpPrepared) {
            if (is_leader_cta)
                cc_ring_produce(cc_counters + kCcRecClaim, kNumBlockNs, BLOCK_M);
        }
    } else if (
        warp_idx <
        (kNumNonEpilogueThreads +
         kNumEpilogueThreads) /
            32) {
        cutlass::arch::warpgroup_reg_alloc<kNumEpilogueRegisters>();
        DG_TRAP_ONLY_DEVICE_ASSERT(
            ptx::ld_shared(tmem_ptr_in_smem) == 0);
        const uint32_t epilogue_warp_idx = warp_idx - 4;
        uint32_t current_iter = 0;
        uint32_t tma_stage_idx = 0;
        const EpilogueOperatorArgs identity_epilogue_args{};
        epilogue::operators::Identity identity_epilogue(identity_epilogue_args);

        for_each_block([&](const uint32_t&, const uint32_t& pool_block_offset,
                           const uint32_t& m_block_idx,
                           const uint32_t& n_block_idx,
                           const uint32_t& valid_m) {
            const uint32_t accum_stage =
                current_iter % kNumEpilogueStages;
            const uint32_t accum_phase =
                (current_iter++ / kNumEpilogueStages) & 1;
            tmem_full_barriers[accum_stage]->wait(accum_phase);
            ptx::tcgen05_after_thread_sync();

            epilogue::sm100_store_cd_swap_ab<
                BLOCK_M, BLOCK_N, STORE_BLOCK_M,
                STORE_BLOCK_N, kSwizzleCDMode,
                kNumTMAStoreStages, kNumEpilogueThreads,
                0, GemmType::Normal, false>(
                output_storage, tma_stage_idx,
                accum_stage * UMMA_N,
                (pool_block_offset + m_block_idx) * BLOCK_M,
                n_block_idx * BLOCK_N, 0, false,
                math::align(valid_m, 16u),
                epilogue_warp_idx, lane_idx,
                identity_epilogue, false,
                tmem_empty_barriers[accum_stage],
                tmem_empty_barriers[accum_stage],
                tensor_map_output);
        });

        // The dgrad phase consumes gate/up from global memory. Drain the final
        // two TMA-store stages before publishing phase completion.
        if (epilogue_warp_idx == 0)
            cute::tma_store_wait<0>();
        __syncwarp();
        if constexpr (kCommClaim) {
            // Warp 0 issued and drained every TMA store of this CTA.
            if (epilogue_warp_idx == 0 && lane_idx == 0) {
                asm volatile("fence.proxy.async.global;" ::: "memory");
                __threadfence();
                ptx::red_add_rel(cc_counters + kCcRecDone, cc_ring_tiles);
            }
        }
      }
    }
    if (
        warp_idx >= kDispatchWarpStart &&
        warp_idx < kDispatchWarpStart + kNumDispatchWarps) {
        // The 1024-thread dgrad launch already reserves extra warps. Reuse one
        // warpgroup as the third role instead of increasing the launch size.
        constexpr uint32_t kNumDispatchRegisters =
            kBF16Mode ? 56 : 48;
        cutlass::arch::warpgroup_reg_dealloc<kNumDispatchRegisters>();
        if constexpr (
            kNumRanks > 1 &&
            !(kBF16Mode && kDispatchInputsPrepared)) {
            const uint32_t dispatch_warp_idx =
                warp_idx - kDispatchWarpStart;
            const uint32_t dispatch_thread_idx =
                dispatch_warp_idx * 32 + lane_idx;
            constexpr uint32_t kDispatchGridSyncIndex = 0;
            constexpr uint32_t kDispatchDoneGridSyncIndex = 1;
            constexpr uint32_t kBeforeBackwardPullBarrierTag = 4;
            constexpr uint32_t kDispatchNamedBarrierIdx = 15;

            if constexpr (kCommClaim) {
            // Ranks staged grad-y before launch. Warps claim chunks of the
            // global pool-row order, so any resident CTA can pull any row.
            if (dispatch_thread_idx == 0)
                cc_rank_barrier_once(0);
            ptx::sync_aligned(kNumDispatchThreads, kDispatchNamedBarrierIdx);
            auto* pull_buffer =
                reinterpret_cast<cd_dtype_t*>(smem_buffer) +
                dispatch_warp_idx * kHidden;
            auto* pull_mbarrier = dispatch_barriers[dispatch_warp_idx];
            uint32_t pull_mbarrier_phase = 0;
            uint32_t expert_idx = 0, expert_base = 0, pool_block_offset = 0;
            uint32_t num_tokens = static_cast<uint32_t>(__ldg(expert_counts));
            uint32_t num_pulled = 0;
            bool exhausted = false;
            while (not exhausted) {
                uint32_t chunk = 0;
                if (lane_idx == 0)
                    chunk = ptx::atomic_add(cc_counters + kCcPullClaim, 1u);
                chunk = __shfl_sync(0xffffffff, chunk, 0);
                for (uint32_t i = 0; i < kCcPullChunk; ++i) {
                    const uint32_t global_token = chunk * kCcPullChunk + i;
                    while (expert_idx < kNumExperts && global_token >= expert_base + num_tokens) {
                        expert_base += num_tokens;
                        pool_block_offset += math::ceil_div(num_tokens, BLOCK_M);
                        if (++expert_idx < kNumExperts)
                            num_tokens = static_cast<uint32_t>(__ldg(expert_counts + expert_idx));
                    }
                    if (expert_idx >= kNumExperts) {
                        exhausted = true;
                        break;
                    }
                    const uint32_t pool_row =
                        pool_block_offset * BLOCK_M + (global_token - expert_base);
                    const auto metadata = token_src_metadata[pool_row];
                    const auto* remote_grad_y = backward_sym_buffer.map(
                        backward_grad_y + static_cast<uint64_t>(metadata.token_idx) * kHidden,
                        metadata.rank_idx);
                    if (cute::elect_one_sync()) {
                        ptx::tma_load_1d(pull_buffer, remote_grad_y, pull_mbarrier,
                                         kHidden * sizeof(cd_dtype_t));
                    }
                    __syncwarp();
                    if (cute::elect_one_sync()) {
                        const auto* remote_weight = backward_sym_buffer.map(
                            backward_topk_weights +
                                static_cast<uint64_t>(metadata.token_idx) * num_topk +
                                metadata.topk_idx,
                            metadata.rank_idx);
                        if (route_weights_fp32 != nullptr) {
                            route_weights_fp32[pool_row] = *remote_weight;
                        } else {
                            route_weights[pool_row] = cd_dtype_t(*remote_weight);
                        }
                        ptx::mbarrier_arrive_and_set_tx(pull_mbarrier, kHidden * sizeof(cd_dtype_t));
                        ptx::mbarrier_wait_and_flip_phase(pull_mbarrier, pull_mbarrier_phase);
                        ptx::tma_store_1d(
                            grad_y_unweighted_output + static_cast<uint64_t>(pool_row) * kHidden,
                            pull_buffer, kHidden * sizeof(cd_dtype_t));
                        cute::tma_store_arrive();
                        ptx::tma_store_wait<0>();
                    }
                    __syncwarp();
                    ++num_pulled;
                }
            }
            __syncwarp();
            if (lane_idx == 0 && num_pulled > 0) {
                asm volatile("fence.proxy.async.global;" ::: "memory");
                __threadfence();
                ptx::red_add_rel(cc_counters + kCcPullDone, num_pulled);
            }
            } else {
            // All ranks stage their local BF16 grad-y before launch. This
            // system-scope barrier publishes those stores before remote TMA.
            trace_begin(3);
            comm::nvlink_barrier<
                kNumRanks, kNumSMs, kNumDispatchThreads,
                kDispatchGridSyncIndex,
                kBeforeBackwardPullBarrierTag>(
                backward_workspace, backward_sym_buffer,
                blockIdx.x, dispatch_thread_idx,
                [=]() {
                    ptx::sync_aligned(
                        kNumDispatchThreads,
                        kDispatchNamedBarrierIdx);
                },
                true, true);
            trace_end(3);

            auto* pull_buffer =
                reinterpret_cast<cd_dtype_t*>(smem_buffer) +
                dispatch_warp_idx * kHidden;
            auto* pull_mbarrier =
                dispatch_barriers[dispatch_warp_idx];
            uint32_t pull_mbarrier_phase = 0;
            uint32_t pool_block_offset = 0;

            #pragma unroll
            for (uint32_t expert_idx = 0;
                 expert_idx < kNumExperts; ++expert_idx) {
                const uint32_t num_tokens =
                    static_cast<uint32_t>(
                        __ldg(expert_counts + expert_idx));
                for (uint32_t token_idx =
                         blockIdx.x * kNumDispatchWarps +
                         dispatch_warp_idx;
                     token_idx < num_tokens;
                     token_idx +=
                         kNumSMs * kNumDispatchWarps) {
                    const uint32_t pool_row =
                        pool_block_offset * BLOCK_M +
                        token_idx;
                    const auto metadata =
                        token_src_metadata[pool_row];
                    const auto* remote_grad_y =
                        backward_sym_buffer.map(
                            backward_grad_y +
                                static_cast<uint64_t>(
                                    metadata.token_idx) *
                                    kHidden,
                            metadata.rank_idx);

                    if (cute::elect_one_sync()) {
                        ptx::tma_load_1d(
                            pull_buffer, remote_grad_y,
                            pull_mbarrier,
                            kHidden * sizeof(cd_dtype_t));
                    }
                    __syncwarp();

                    if (cute::elect_one_sync()) {
                        const auto* remote_weight =
                            backward_sym_buffer.map(
                                backward_topk_weights +
                                    static_cast<uint64_t>(
                                        metadata.token_idx) *
                                        num_topk +
                                    metadata.topk_idx,
                                metadata.rank_idx);
                        if (route_weights_fp32 != nullptr) {
                            route_weights_fp32[pool_row] =
                                *remote_weight;
                        } else {
                            route_weights[pool_row] =
                                cd_dtype_t(*remote_weight);
                        }

                        ptx::mbarrier_arrive_and_set_tx(
                            pull_mbarrier,
                            kHidden * sizeof(cd_dtype_t));
                        ptx::mbarrier_wait_and_flip_phase(
                            pull_mbarrier,
                            pull_mbarrier_phase);
                        ptx::tma_store_1d(
                            grad_y_unweighted_output +
                                static_cast<uint64_t>(
                                    pool_row) *
                                    kHidden,
                            pull_buffer,
                            kHidden * sizeof(cd_dtype_t));
                        cute::tma_store_arrive();
                        ptx::tma_store_wait<0>();
                    }
                    __syncwarp();
                }
                pool_block_offset +=
                    math::ceil_div(num_tokens, BLOCK_M);
            }

            // Stronger than the eventual per-expert handshake: every L2 tile
            // sees every dispatched row. This barrier runs concurrently with
            // recompute and joins only at the phase boundary below.
            trace_begin(4);
            comm::grid_sync<
                kNumSMs, kDispatchDoneGridSyncIndex>(
                backward_workspace, blockIdx.x,
                dispatch_thread_idx,
                [=]() {
                    ptx::sync_aligned(
                        kNumDispatchThreads,
                        kDispatchNamedBarrierIdx);
                });
            trace_end(4);
            }
        }
    } else if (warp_idx >= 12) {
        // W13 wgrad needs the exact BF16 value represented by the forward
        // FP8+UE8M0 pool.  Produce it while the recompute MMA is running, using
        // otherwise-idle warps.  Padding rows are explicitly zeroed so the
        // k-grouped wgrad mainloop can round K up to 64 without reading the
        // following expert.
        constexpr uint32_t kNumXPoolRegisters =
            kBF16Mode ? 56 : 40;
        cutlass::arch::warpgroup_reg_dealloc<
            kNumXPoolRegisters>();
        constexpr uint32_t kFirstXPoolWarp = 12;
        constexpr uint32_t kNumXPoolThreads =
            kNumThreads - kFirstXPoolWarp * 32;
        const uint32_t x_thread_idx =
            (warp_idx - kFirstXPoolWarp) * 32 + lane_idx;
        if constexpr (!(kBF16Mode && kDispatchInputsPrepared) && (kBF16Mode || kWriteWgradInputs)) {
          constexpr uint32_t kNumXPoolUnits = kCommClaim ? kNumSMs * kCcVirtFactor : 1;
          uint32_t cc_xpool_parity = 0;
          const auto cc_xpool_claim = [&]() -> uint32_t {
              if (x_thread_idx == 0)
                  cc_xpool_slot[cc_xpool_parity] = ptx::atomic_add(cc_counters + kCcXPoolClaim, 1u);
              ptx::sync_aligned(kNumXPoolThreads, kCcXPoolNamedBarrierIdx);
              const uint32_t value = cc_xpool_slot[cc_xpool_parity];
              cc_xpool_parity ^= 1;
              return value;
          };
          for (uint32_t xp_unit = kCommClaim ? cc_xpool_claim() : 0;
               xp_unit < kNumXPoolUnits;
               xp_unit = kCommClaim ? cc_xpool_claim() : kNumXPoolUnits) {
          uint32_t pool_block_offset = 0;
          uint32_t global_pool_block = 0;
          #pragma unroll
          for (uint32_t expert_idx = 0; expert_idx < kNumExperts;
               ++expert_idx) {
            const uint32_t num_tokens =
                static_cast<uint32_t>(__ldg(expert_counts + expert_idx));
            const uint32_t num_blocks =
                math::ceil_div(num_tokens, BLOCK_M);
            for (uint32_t m_block_idx = 0; m_block_idx < num_blocks;
                 ++m_block_idx, ++global_pool_block) {
                if (global_pool_block % (kCommClaim ? kNumXPoolUnits : kNumSMs) !=
                    (kCommClaim ? xp_unit : blockIdx.x))
                    continue;
                const uint32_t valid_m = cute::min(
                    num_tokens - m_block_idx * BLOCK_M, BLOCK_M);
                const uint32_t pool_block =
                    pool_block_offset + m_block_idx;
                if constexpr (!kBF16Mode) {
                    // 16 FP8 values share one UE8M0 byte (32-column group).
                    // Same per-element math as the scalar loop below.
                    constexpr uint32_t kVec = 16;
                    constexpr uint32_t kVecsPerRow = kHidden / kVec;
                    for (uint32_t linear = x_thread_idx;
                         linear < BLOCK_M * kVecsPerRow;
                         linear += kNumXPoolThreads) {
                        const uint32_t row = linear / kVecsPerRow;
                        const uint32_t col = (linear - row * kVecsPerRow) * kVec;
                        const uint32_t pool_row = pool_block * BLOCK_M + row;
                        uint4 out[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
                        if (row < valid_m) {
                            if (pool_row >= num_acts_rows) {
                                asm volatile("trap;");
                            }
                            const uint32_t sf_token =
                                pool_block * SF_BLOCK_M + (row & ~127u) +
                                (row & 31u) * 4 + ((row >> 5) & 3u);
                            const uint32_t packed_sf =
                                acts_sf_ptr[(col / 128) * acts_sf_stride + sf_token];
                            const uint32_t scale_bits =
                                ((packed_sf >> (((col / 32) & 3u) * 8)) & 0xffu) << 23;
                            const float scale = *reinterpret_cast<const float*>(&scale_bits);
                            const uint4 raw = *reinterpret_cast<const uint4*>(
                                acts_ptr + static_cast<uint64_t>(pool_row) * kHidden + col);
                            const auto* fp8 = reinterpret_cast<const cutlass::float_e4m3_t*>(&raw);
                            auto* bf16 = reinterpret_cast<cd_dtype_t*>(out);
                            #pragma unroll
                            for (uint32_t i = 0; i < kVec; ++i)
                                bf16[i] = cd_dtype_t(static_cast<float>(fp8[i]) * scale);
                        }
                        auto* dst = reinterpret_cast<uint4*>(
                            x_pool_output + static_cast<uint64_t>(pool_row) * kHidden + col);
                        dst[0] = out[0];
                        dst[1] = out[1];
                    }
                    continue;
                }
                for (uint32_t linear = x_thread_idx;
                     linear < BLOCK_M * kHidden;
                     linear += kNumXPoolThreads) {
                    const uint32_t row = linear / kHidden;
                    const uint32_t col = linear - row * kHidden;
                    const uint32_t pool_row =
                        pool_block * BLOCK_M + row;
                    cd_dtype_t value = cd_dtype_t(0.0f);
                    if (row < valid_m) {
                        if constexpr (kBF16Mode) {
                            const auto metadata =
                                token_src_metadata[pool_row];
                            value = *backward_sym_buffer.map(
                                backward_x +
                                    static_cast<uint64_t>(
                                        metadata.token_idx) *
                                        kHidden +
                                    col,
                                metadata.rank_idx);
                            if constexpr (kNumRanks == 1) {
                                grad_y_unweighted_output[
                                    static_cast<uint64_t>(pool_row) *
                                        kHidden +
                                    col] =
                                    *backward_sym_buffer.map(
                                        backward_grad_y +
                                            static_cast<uint64_t>(
                                                metadata.token_idx) *
                                                kHidden +
                                            col,
                                        metadata.rank_idx);
                                if (col == 0) {
                                    const float weight =
                                        *backward_sym_buffer.map(
                                            backward_topk_weights +
                                                static_cast<uint64_t>(
                                                    metadata.token_idx) *
                                                    num_topk +
                                                metadata.topk_idx,
                                            metadata.rank_idx);
                                    route_weights_fp32[pool_row] =
                                        weight;
                                }
                            }
                        } else {
                            if (pool_row >= num_acts_rows) {
                                asm volatile("trap;");
                            }
                            const uint32_t idx = row % BLOCK_M;
                            const uint32_t sf_token =
                                pool_block * SF_BLOCK_M +
                                (idx & ~127u) +
                                (idx & 31u) * 4 +
                                ((idx >> 5) & 3u);
                            const uint32_t sf_group = col / 128;
                            const uint32_t sf_byte = (col / 32) & 3u;
                            const uint32_t packed_sf =
                                acts_sf_ptr[
                                    sf_group * acts_sf_stride +
                                    sf_token];
                            const uint32_t exponent =
                                (packed_sf >> (sf_byte * 8)) &
                                0xffu;
                            const uint32_t scale_bits =
                                exponent << 23;
                            const float scale =
                                *reinterpret_cast<const float*>(
                                    &scale_bits);
                            value = cd_dtype_t(
                                static_cast<float>(
                                    acts_ptr[
                                        static_cast<uint64_t>(
                                            pool_row) *
                                            kHidden +
                                        col]) *
                                scale);
                        }
                    }
                    x_pool_output[
                        static_cast<uint64_t>(pool_row) * kHidden +
                        col] = value;
                }
            }
              pool_block_offset += num_blocks;
          }
          }
        }
    } else {
        constexpr uint32_t kNumIdleRegisters =
            kBF16Mode ? 56 : 24;
        cutlass::arch::warpgroup_reg_dealloc<
            kNumIdleRegisters>();
    }

    {
        const auto clear_wgrad_padding_rows = [&](const uint32_t pad_slot, const uint32_t pad_num_slots) {
            // Zero the padding rows of each expert's last pool block: grad_ye
            // (kHidden), h_weighted (H) and grad_gate_up (2H) columns. Each
            // block's rows are spread over every slot in 16-byte stores, so no
            // single CTA serializes a whole block (the old per-block owner
            // left a ~0.6 ms tail on the few CTAs that drew a block).
            constexpr uint32_t kVec = 8;  // BF16 values per 16-byte store
            DG_STATIC_ASSERT(kHidden % kVec == 0 && kIntermediateHidden % kVec == 0,
                             "padding clear needs 16-byte aligned rows");
            constexpr uint32_t kYeVecs = kHidden / kVec;
            constexpr uint32_t kHVecs = kIntermediateHidden / kVec;
            constexpr uint32_t kRowVecs = kYeVecs + 3 * kHVecs;
            const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
            uint32_t pad_pool_block_offset = 0;
            #pragma unroll
            for (uint32_t expert_idx = 0;
                 expert_idx < kNumExperts; ++expert_idx) {
                const uint32_t num_tokens =
                    static_cast<uint32_t>(
                        __ldg(expert_counts + expert_idx));
                const uint32_t num_blocks =
                    math::ceil_div(num_tokens, BLOCK_M);
                if (num_blocks != 0) {
                    const uint32_t last_valid =
                        num_tokens - (num_blocks - 1) * BLOCK_M;
                    const uint32_t pool_block =
                        pad_pool_block_offset + num_blocks - 1;
                    const uint32_t total =
                        (BLOCK_M - last_valid) * kRowVecs;
                    for (uint32_t linear = pad_slot * kNumThreads + threadIdx.x;
                         linear < total;
                         linear += pad_num_slots * kNumThreads) {
                        const uint32_t row_delta = linear / kRowVecs;
                        const uint32_t vec = linear - row_delta * kRowVecs;
                        const uint64_t pool_row =
                            pool_block * BLOCK_M + last_valid + row_delta;
                        if (vec < kYeVecs) {
                            reinterpret_cast<uint4*>(
                                grad_ye_output + pool_row * kHidden)[vec] = zero;
                        } else if (vec < kYeVecs + kHVecs) {
                            reinterpret_cast<uint4*>(
                                h_weighted_output + pool_row * kIntermediateHidden)[vec - kYeVecs] = zero;
                        } else {
                            reinterpret_cast<uint4*>(
                                grad_gate_up_output + pool_row * (2 * kIntermediateHidden))[vec - kYeVecs - kHVecs] =
                                zero;
                        }
                    }
                }
                pad_pool_block_offset += num_blocks;
            }
        };


      if constexpr (kSplitPhase < 2) {
        __syncthreads();
        if constexpr (
            kBF16Mode && kNumRanks == 1 &&
            !kDispatchInputsPrepared) {
            // In single-rank BF16 mode the x-pool warps also stage grad-y.
            // Their pool-block assignment is independent of the dgrad tile
            // assignment, so a cluster barrier is insufficient before W2
            // dgrad starts consuming the completed expert pool.
            constexpr uint32_t kLocalDispatchDoneGridSyncIndex = 1;
            trace_begin(5);
            comm::grid_sync<
                kNumSMs, kLocalDispatchDoneGridSyncIndex>(
                backward_workspace, blockIdx.x, threadIdx.x,
                []() { __syncthreads(); });
            trace_end(5);
        }
        if constexpr (
            (kBF16Mode ||
             kRouteWeightMode ==
                 RouteWeightMode::PostDown) &&
            !kDispatchInputsPrepared) {
            auto run_post_down_unit = [&](uint32_t unit_idx, uint32_t unit_stride) {
                uint32_t grad_pool_block_offset = 0;
                #pragma unroll
                for (uint32_t expert_idx = 0;
                     expert_idx < kNumExperts; ++expert_idx) {
                    const uint32_t num_tokens =
                        static_cast<uint32_t>(
                            __ldg(expert_counts + expert_idx));
                    const uint32_t num_padded_tokens =
                        math::ceil_div(num_tokens, BLOCK_M) *
                        BLOCK_M;
                    for (uint64_t linear =
                             static_cast<uint64_t>(unit_idx) *
                                 kNumThreads +
                             threadIdx.x;
                         linear <
                             static_cast<uint64_t>(
                                 num_padded_tokens) *
                                 kHidden;
                         linear +=
                             static_cast<uint64_t>(unit_stride) *
                             kNumThreads) {
                        const uint32_t token_idx =
                            linear / kHidden;
                        const uint32_t col =
                            linear -
                            static_cast<uint64_t>(token_idx) *
                                kHidden;
                        const uint32_t pool_row =
                            grad_pool_block_offset * BLOCK_M +
                            token_idx;
                        grad_ye_output[
                            static_cast<uint64_t>(pool_row) *
                                kHidden +
                            col] =
                            token_idx >= num_tokens
                            ? cd_dtype_t(0.0f)
                            : kRouteWeightMode ==
                                      RouteWeightMode::PostDown
                            ? cd_dtype_t(
                                  static_cast<float>(
                                      grad_y_unweighted_output[
                                          static_cast<uint64_t>(
                                              pool_row) *
                                              kHidden +
                                          col]) *
                                  (route_weights_fp32 != nullptr
                                       ? route_weights_fp32[
                                             pool_row]
                                       : static_cast<float>(
                                             route_weights[
                                                 pool_row])))
                            : grad_y_unweighted_output[
                                  static_cast<uint64_t>(
                                      pool_row) *
                                      kHidden +
                                  col];
                    }
                    grad_pool_block_offset +=
                        math::ceil_div(num_tokens, BLOCK_M);
                }
            };
            if constexpr (kCommClaim) {
                constexpr uint32_t kNumPostDownUnits = kNumSMs * kCcVirtFactor;
                uint32_t num_pd_done = 0;
                for (uint32_t unit = cc_claim_cta(kCcPostDownClaim); unit < kNumPostDownUnits;
                     unit = cc_claim_cta(kCcPostDownClaim)) {
                    run_post_down_unit(unit, kNumPostDownUnits);
                    ++num_pd_done;
                }
                if (threadIdx.x == 0) {
                    __threadfence();
                    if (num_pd_done > 0)
                        ptx::red_add_rel(cc_counters + kCcPostDownDone, num_pd_done);
                    cc_wait_count(kCcPostDownDone, kNumPostDownUnits);
                }
                __syncthreads();
            } else {
                run_post_down_unit(blockIdx.x, kNumSMs);
                if constexpr (kBF16Mode) {
                    constexpr uint32_t
                        kW2GradInputGridSyncIndex = 0;
                    trace_begin(6);
                    comm::grid_sync<
                        kNumSMs,
                        kW2GradInputGridSyncIndex>(
                        backward_workspace, blockIdx.x,
                        threadIdx.x,
                        []() { __syncthreads(); });
                    trace_end(6);
                } else {
                    // Standalone MXFP4 backward has no symmetric Workspace.
                    // Reuse its launch-epoch grid state for the same publication
                    // barrier before W2 dgrad consumes weighted grad-y.
                    full_grid_phase_barrier(6);
                }
            }
        }
        if constexpr (kCommClaim) {
            // Recompute tiles and pulled rows from every CTA must be visible
            // before dgrad. Each rank finishes its pulls before the barrier
            // that lets peers clear and reuse their combine planes.
            if (threadIdx.x == 0) {
                if constexpr (!kGateUpPrepared)
                    cc_wait_count(kCcRecDone, cc_total_blocks(BLOCK_M, kNumBlockNs));
                if constexpr (kNumRanks > 1) {
                    cc_wait_count(kCcPullDone, cc_total_tokens());
                    cc_rank_barrier_once(1);
                }
            }
            __syncthreads();
            if constexpr (kNumRanks > 1 && kDirectRemoteGradX && kCombineOrderMode == CombineOrderMode::FixedTopK) {
                auto* combine_buffer = const_cast<cd_dtype_t*>(backward_grad_y);
                const uint64_t num_plane_values =
                    static_cast<uint64_t>(num_topk) *
                    backward_workspace.num_max_tokens_per_rank * kHidden;
                constexpr uint32_t kNumClearUnits = kNumSMs * kCcVirtFactor;
                uint32_t num_cleared = 0;
                for (uint32_t unit = cc_claim_cta(kCcClearClaim); unit < kNumClearUnits;
                     unit = cc_claim_cta(kCcClearClaim)) {
                    for (uint64_t linear = static_cast<uint64_t>(unit) * kNumThreads + threadIdx.x;
                         linear < num_plane_values;
                         linear += static_cast<uint64_t>(kNumClearUnits) * kNumThreads)
                        combine_buffer[linear] = cd_dtype_t(0.0f);
                    ++num_cleared;
                }
                // The final claim's __syncthreads orders every thread's stores.
                if (threadIdx.x == 0) {
                    __threadfence();
                    if (num_cleared > 0)
                        ptx::red_add_rel(cc_counters + kCcClearDone, num_cleared);
                    cc_wait_count(kCcClearDone, kNumClearUnits);
                    cc_rank_barrier_once(2);
                }
                __syncthreads();
            }
            asm volatile("fence.proxy.async.global;" ::: "memory");
        } else if constexpr (kDirectRemoteGradX) {
            if constexpr (kNumRanks > 1) {
                // backward_grad_y aliases combine plane zero. All ranks must
                // finish remotely pulling it before any W13 dgrad epilogue
                // reuses the combine planes for direct grad-x writes.
                if constexpr (
                    !(kBF16Mode && kDispatchInputsPrepared)) {
                    constexpr uint32_t
                        kBeforeDirectGradXGridSyncIndex = 2;
                    constexpr uint32_t
                        kBeforeDirectGradXBarrierTag = 7;
                    trace_begin(7);
                    comm::nvlink_barrier<
                        kNumRanks, kNumSMs, kNumThreads,
                        kBeforeDirectGradXGridSyncIndex,
                        kBeforeDirectGradXBarrierTag>(
                        backward_workspace,
                        backward_sym_buffer,
                        blockIdx.x, threadIdx.x,
                        []() { __syncthreads(); });
                    trace_end(7);
                }

            }

            if constexpr (
                kCombineOrderMode ==
                CombineOrderMode::FixedTopK) {
                // FixedTopK consumes every physical slot, including invalid
                // routes. Clear all slot planes only after all grad-y pulls
                // have completed, then publish the clear before any direct
                // remote stores. This also makes repeated and single-rank
                // calls independent of stale valid routes.
                auto* combine_buffer =
                    const_cast<cd_dtype_t*>(backward_grad_y);
                const uint64_t num_plane_values =
                    static_cast<uint64_t>(num_topk) *
                    backward_workspace.num_max_tokens_per_rank *
                    kHidden;
                for (uint64_t linear =
                         static_cast<uint64_t>(blockIdx.x) *
                             kNumThreads +
                         threadIdx.x;
                     linear < num_plane_values;
                     linear +=
                         static_cast<uint64_t>(kNumSMs) *
                         kNumThreads) {
                    combine_buffer[linear] =
                        cd_dtype_t(0.0f);
                }

                if constexpr (kNumRanks > 1) {
                    // Do not let a rank remotely write direct grad-x until
                    // every destination has finished clearing its local
                    // slot planes.
                    constexpr uint32_t
                        kAfterGradYClearGridSyncIndex = 3;
                    constexpr uint32_t
                        kAfterGradYClearBarrierTag = 8;
                    trace_begin(8);
                    comm::nvlink_barrier<
                        kNumRanks, kNumSMs, kNumThreads,
                        kAfterGradYClearGridSyncIndex,
                        kAfterGradYClearBarrierTag>(
                        backward_workspace,
                        backward_sym_buffer,
                        blockIdx.x, threadIdx.x,
                        []() { __syncthreads(); });
                    trace_end(8);
                }
            }
        }
        if constexpr (!kBF16Mode) {
            // After Phase 1: warps 0..7 hit the else branch (24 regs), dispatch
            // warps 8..11 (EP>1) have 48 regs (or 24 in EP1), x_pool warps 12..
            // have 40 regs. Raise producers to 40 and every dgrad epilogue
            // warpgroup (warp_idx >= 4) to the full register-file share.
            constexpr uint32_t kNumDgradEpilogueRegisters =
                (((65536u - kNumNonEpilogueThreads * kNumProducerRegisters) /
                  kNumDgradEpilogueThreads) / 8u) * 8u;
            DG_STATIC_ASSERT(kNumDgradEpilogueRegisters >= 64 && kNumDgradEpilogueRegisters <= 208,
                             "Invalid dgrad epilogue register budget");
            if (warp_idx < 4) {
                cutlass::arch::warpgroup_reg_alloc<kNumProducerRegisters>();
            } else {
                cutlass::arch::warpgroup_reg_alloc<kNumDgradEpilogueRegisters>();
            }
        }
        const auto for_each_dgrad_block = [&](const auto& func) {
            if constexpr (kCommClaim) {
                cc_ring_consume(func);
                return;
            }
            uint32_t next_assigned_block = blockIdx.x;
            uint32_t global_block = 0;
            uint32_t pool_block_offset = 0;
            #pragma unroll
            for (uint32_t expert_idx = 0;
                 expert_idx < kNumExperts; ++expert_idx) {
                const uint32_t num_tokens =
                    static_cast<uint32_t>(
                        __ldg(expert_counts + expert_idx));
                const uint32_t num_m_blocks =
                    math::ceil_div(num_tokens, BLOCK_M);
                const uint32_t expert_blocks =
                    num_m_blocks * kNumDgradBlockNs;
                const uint32_t expert_end =
                    global_block + expert_blocks;

                while (next_assigned_block < global_block)
                    next_assigned_block += kNumSMs;
                while (next_assigned_block < expert_end) {
                    const uint32_t local_block =
                        next_assigned_block - global_block;
                    const uint32_t m_block_idx =
                        local_block / kNumDgradBlockNs;
                    const uint32_t n_block_idx =
                        local_block -
                        m_block_idx * kNumDgradBlockNs;
                    const uint32_t valid_m = cute::min(
                        num_tokens - m_block_idx * BLOCK_M,
                        BLOCK_M);
                    func(
                        expert_idx, pool_block_offset,
                        m_block_idx, n_block_idx, valid_m);
                    next_assigned_block += kNumSMs;
                }
                global_block = expert_end;
                pool_block_offset += num_m_blocks;
            }
        };

        trace_begin(9);
        comm::cluster_sync_with_relaxed_arrive();
        trace_end(9);

        trace_begin(10);
        comm::cluster_sync_with_relaxed_arrive();
        trace_end(10);

        // Reinitialize the drained pipelines in-place.  The FP32 accumulator
        // columns are phase-aliased; dgrad does not need the SFA/SFB columns.
        if (warp_idx == 0 && cute::elect_one_sync()) {
            #pragma unroll
            for (uint32_t i = 0; i < kNumStages; ++i) {
                // A and transposed-W2 TMA warps in both CTAs.
                full_barriers[i]->init(4);
                empty_barriers[i]->init(1);
            }
            #pragma unroll
            for (uint32_t i = 0; i < kNumEpilogueStages; ++i) {
                tmem_full_barriers[i]->init(1);
                tmem_empty_barriers[i]->init(
                    2 * kNumDgradEpilogueThreads);
            }
            cc_init_ring(kCcDgradRingWarps);
            cutlass::arch::fence_barrier_init();
        }
        trace_begin(11);
        comm::cluster_sync_with_relaxed_arrive();
        trace_end(11);

        stage_idx = 0;
        phase = 0;
        cc_ring_stage = 0, cc_ring_phase = 0, cc_ring_tiles = 0;
        if (warp_idx == 0) {
            // BF16 grad_y producer.  The 2-SM TMA instruction writes each
            // CTA's half-M operand and completes transactions on CTA0's
            // cluster barrier.
            for_each_dgrad_block(
                [&](const uint32_t&, const uint32_t& pool_block_offset,
                    const uint32_t& m_block_idx, const uint32_t&,
                    const uint32_t& valid_m) {
                    const uint32_t pool_block_idx =
                        pool_block_offset + m_block_idx;
                    acquire_dy_block(pool_block_idx, valid_m);
                    if constexpr (kConsumeDyBlocks) {
                        asm volatile("fence.proxy.async.global;" ::: "memory");
                    }
                    #pragma unroll 1
                    for (uint32_t k_block_idx = 0;
                         k_block_idx < kHidden / DGRAD_BLOCK_K;
                         advance_pipeline(k_block_idx)) {
                        empty_barriers[stage_idx]->wait(phase ^ 1);
                        uint32_t m_idx = pool_block_idx * BLOCK_M;
                        if (!is_leader_cta)
                            m_idx += math::align(valid_m, 16u) / 2;
                        if (cute::elect_one_sync()) {
                            tma::copy<
                                DGRAD_BLOCK_K, LOAD_BLOCK_M,
                                DGRAD_BLOCK_K * sizeof(cd_dtype_t),
                                cd_dtype_t>(
                                &tensor_map_grad_ye,
                                full_barriers[stage_idx],
                                smem_dgrad_a[stage_idx],
                                k_block_idx * DGRAD_BLOCK_K,
                                m_idx, 2);
                            if (is_leader_cta) {
                                full_barriers[stage_idx]
                                    ->arrive_and_expect_tx(
                                        SMEM_A_SIZE_PER_STAGE * 2);
                            } else {
                                full_barriers[stage_idx]->arrive(0u);
                            }
                        }
                        __syncwarp();
                    }
                });
        } else if (warp_idx == 1) {
            // Load the in-kernel dequantized transposed W2 workspace.  It is
            // shared by all M tiles for this expert instead of reconverting
            // the same packed weights for every token block.
            for_each_dgrad_block(
                [&](const uint32_t& expert_idx, const uint32_t&,
                    const uint32_t&, const uint32_t& n_block_idx,
                    const uint32_t&) {
                    // Check every K tile's dequant-ready state once per block, one lane per
                    // tile, instead of one serialized acquire per K step in the TMA loop.
                    if constexpr (kCommClaim || !kBF16Mode) {
                        if (!cc_skip_dequant) {
                        for (uint32_t k = lane_idx; k < kHidden / DGRAD_BLOCK_K; k += 32) {
                            const uint32_t weight_tile_idx =
                                (expert_idx * (kHidden / DGRAD_BLOCK_K) + k) * kNumDgradBlockNs + n_block_idx;
                            comm::wait_until([&]() {
                                return ptx::ld_acq(weight_tile_states + weight_tile_idx) == launch_epoch;
                            }, [&]() {
                                printf("DeepGEMM backward W2 tile timeout: rank=%d, tile=%u%c",
                                       backward_sym_buffer.rank_idx, weight_tile_idx, 10);
                            });
                        }
                        }
                        __syncwarp();
                        asm volatile("fence.proxy.async.global;" ::: "memory");
                    }
                    #pragma unroll 1
                    for (uint32_t k_block_idx = 0;
                         k_block_idx < kHidden / DGRAD_BLOCK_K;
                         advance_pipeline(k_block_idx)) {
                        constexpr bool weight_tile_ready = true;
                        empty_barriers[stage_idx]->wait(phase ^ 1);
                        if (weight_tile_ready) {
                            if (cute::elect_one_sync()) {
                                tma::copy<
                                    LOAD_BLOCK_N,
                                    DGRAD_BLOCK_K,
                                    DGRAD_BLOCK_K *
                                        sizeof(
                                            dgrad_b_dtype_t),
                                    dgrad_b_dtype_t>(
                                    &tensor_map_w2_dequant,
                                    full_barriers[stage_idx],
                                    smem_dgrad_b[stage_idx],
                                    n_block_idx *
                                        BLOCK_N,
                                    expert_idx *
                                            kHidden +
                                        k_block_idx *
                                            DGRAD_BLOCK_K,
                                    2);
                                if (is_leader_cta) {
                                    full_barriers[stage_idx]
                                        ->arrive_and_expect_tx(
                                            SMEM_B_SIZE_PER_STAGE *
                                            2);
                                } else {
                                    full_barriers[stage_idx]
                                        ->arrive(0u);
                                }
                            }
                        } else {
                            constexpr uint32_t
                                kPairsPerTile =
                                    LOAD_BLOCK_N *
                                    DGRAD_BLOCK_K / 2;
                            auto* smem_b_bytes =
                                reinterpret_cast<uint8_t*>(
                                    smem_dgrad_b[stage_idx]);
                            for (uint32_t pair_idx = lane_idx;
                                 pair_idx < kPairsPerTile;
                                 pair_idx += 32) {
                                const uint32_t local_k =
                                    pair_idx /
                                    (LOAD_BLOCK_N / 2);
                                const uint32_t
                                    local_n_pair =
                                        pair_idx %
                                        (LOAD_BLOCK_N / 2);
                                const uint32_t global_k =
                                    k_block_idx *
                                        DGRAD_BLOCK_K +
                                    local_k;
                                const uint32_t
                                    global_n_pair =
                                        n_block_idx *
                                            (LOAD_BLOCK_N /
                                             2) +
                                        local_n_pair;
                                const uint8_t packed =
                                    static_cast<uint8_t>(
                                        __ldg(
                                            w2_weights +
                                            (static_cast<
                                                 uint64_t>(
                                                 expert_idx) *
                                                 kHidden +
                                             global_k) *
                                                (kIntermediateHidden /
                                                 2) +
                                            global_n_pair));
                                const float scale = __ldg(
                                    w2_scales +
                                    (static_cast<uint64_t>(
                                         expert_idx) *
                                         kHidden +
                                     global_k) *
                                        (kIntermediateHidden /
                                         32) +
                                    n_block_idx *
                                        (LOAD_BLOCK_N / 32) +
                                    (local_n_pair * 2) /
                                        32);
                                uint32_t fp16x2;
                                asm volatile(
                                    "{\n"
                                    ".reg .b8 fp4;\n"
                                    ".reg .b8 unused1, unused2, unused3;\n"
                                    "mov.b32 {fp4, unused1, unused2, unused3}, %1;\n"
                                    "cvt.rn.f16x2.e2m1x2 %0, fp4;\n"
                                    "}\n"
                                    : "=r"(fp16x2)
                                    : "r"(
                                          static_cast<
                                              uint32_t>(
                                              packed)));
                                auto value_pair =
                                    *reinterpret_cast<
                                        __half2*>(&fp16x2);
                                value_pair = __hmul2(
                                    value_pair,
                                    __float2half2_rn(
                                        scale));
                                const auto
                                    value_pair_bf16 =
                                        __float22bfloat162_rn(
                                            __half22float2(
                                                value_pair));
                                const uint32_t
                                    scaled_pair =
                                        *reinterpret_cast<
                                            const uint32_t*>(
                                            &value_pair_bf16);
                                #pragma unroll
                                for (uint32_t i = 0;
                                     i < 2; ++i) {
                                    const uint32_t local_n =
                                        local_n_pair * 2 + i;
                                    const uint32_t row =
                                        local_n & 7;
                                    const uint32_t col_byte =
                                        local_k *
                                        sizeof(
                                            dgrad_b_dtype_t);
                                    const uint32_t
                                        byte_offset =
                                            (local_n >> 3) *
                                                8 * 128 +
                                            row * 128 +
                                            ((col_byte >> 4) ^
                                             row) *
                                                16 +
                                            (col_byte & 15);
                                    *reinterpret_cast<
                                        uint16_t*>(
                                        smem_b_bytes +
                                        byte_offset) =
                                        static_cast<
                                            uint16_t>(
                                            scaled_pair >>
                                            (i * 16));
                                }
                            }
                            cutlass::arch::
                                fence_view_async_shared();
                            if (cute::elect_one_sync())
                                full_barriers[stage_idx]
                                    ->arrive(0u);
                        }
                        __syncwarp();
                    }
                });
        } else if (warp_idx == 2) {
            if (is_leader_cta) {
                auto instr_desc =
                    cute::UMMA::make_instr_desc<
                        dgrad_b_dtype_t, cd_dtype_t, float,
                        UMMA_M, UMMA_N,
                        cute::UMMA::Major::MN,
                        cute::UMMA::Major::K>();
                auto a_desc = mma::sm100::make_umma_desc<
                    cute::UMMA::Major::K, LOAD_BLOCK_M,
                    DGRAD_BLOCK_K,
                    DGRAD_BLOCK_K * sizeof(cd_dtype_t)>(
                    smem_dgrad_a[0], 0, 0);
                auto b_desc = mma::sm100::make_umma_desc<
                    cute::UMMA::Major::MN, LOAD_BLOCK_N,
                    DGRAD_BLOCK_K,
                    DGRAD_BLOCK_K * sizeof(dgrad_b_dtype_t)>(
                    smem_dgrad_b[0], 0, 0);
                const uint32_t a_desc_lo = lane_idx < kNumStages
                    ? a_desc.lo +
                          lane_idx * SMEM_A_SIZE_PER_STAGE / 16
                    : 0;
                const uint32_t b_desc_lo = lane_idx < kNumStages
                    ? b_desc.lo +
                          lane_idx * SMEM_B_SIZE_PER_STAGE / 16
                    : 0;
                uint32_t current_iter = 0;

                for_each_dgrad_block(
                    [&](const uint32_t&, const uint32_t&,
                        const uint32_t&, const uint32_t&,
                        const uint32_t& valid_m) {
                        mma::sm100::update_instr_desc_with_umma_n(
                            instr_desc,
                            math::align(valid_m, 16u));
                        const auto runtime_instr_desc =
                            cute::UMMA::make_runtime_instr_desc(
                                instr_desc);
                        const uint32_t accum_stage =
                            current_iter % kNumEpilogueStages;
                        const uint32_t accum_phase =
                            (current_iter++ /
                             kNumEpilogueStages) &
                            1;
                        tmem_empty_barriers[accum_stage]->wait(
                            accum_phase ^ 1);
                        ptx::tcgen05_after_thread_sync();

                        #pragma unroll 1
                        for (uint32_t k_block_idx = 0;
                             k_block_idx <
                                 kHidden / DGRAD_BLOCK_K;
                             advance_pipeline(k_block_idx)) {
                            full_barriers[stage_idx]->wait(phase);
                            ptx::tcgen05_after_thread_sync();
                            const uint32_t a_desc_base =
                                ptx::exchange(
                                    a_desc_lo, stage_idx);
                            const uint32_t b_desc_base =
                                ptx::exchange(
                                    b_desc_lo, stage_idx);
                            if (cute::elect_one_sync()) {
                                #pragma unroll
                                for (uint32_t k = 0;
                                     k <
                                         DGRAD_BLOCK_K /
                                             DGRAD_UMMA_K;
                                     ++k) {
                                    a_desc.lo =
                                        mma::sm100::
                                            advance_umma_desc_lo<
                                                cute::UMMA::Major::K,
                                                LOAD_BLOCK_M,
                                                DGRAD_BLOCK_K *
                                                    sizeof(
                                                        cd_dtype_t),
                                                cd_dtype_t>(
                                                a_desc_base, 0,
                                                k *
                                                    DGRAD_UMMA_K);
                                    b_desc.lo =
                                        mma::sm100::
                                            advance_umma_desc_lo<
                                                cute::UMMA::Major::MN,
                                                LOAD_BLOCK_N,
                                                DGRAD_BLOCK_K *
                                                    sizeof(
                                                        dgrad_b_dtype_t),
                                                dgrad_b_dtype_t>(
                                                b_desc_base, 0,
                                                k *
                                                    DGRAD_UMMA_K);
                                    ptx::
                                        SM100_MMA_F16BF16_2x1SM_SS::
                                            fma(
                                                b_desc, a_desc,
                                                accum_stage *
                                                    UMMA_N,
                                                k_block_idx > 0 ||
                                                    k > 0,
                                                runtime_instr_desc);
                                }
                            }
                            __syncwarp();
                            constexpr uint16_t kCTAMask = 0x3;
                            cutlass::arch::
                                umma_arrive_multicast_2x1SM(
                                    reinterpret_cast<uint64_t*>(
                                        empty_barriers[
                                            stage_idx]),
                                    kCTAMask);
                            if (k_block_idx ==
                                kHidden / DGRAD_BLOCK_K - 1) {
                                cutlass::arch::
                                    umma_arrive_multicast_2x1SM(
                                        reinterpret_cast<uint64_t*>(
                                            tmem_full_barriers[
                                                accum_stage]),
                                        kCTAMask);
                            }
                            __syncwarp();
                        }
                    });
                if (current_iter > 0) {
                    const uint32_t last = current_iter - 1;
                    tmem_empty_barriers[
                        last % kNumEpilogueStages]
                        ->wait(
                            (last / kNumEpilogueStages) & 1);
                }
            }
        } else if (warp_idx == 3) {
            if constexpr (kCommClaim) {
                if (is_leader_cta)
                    cc_ring_produce(cc_counters + kCcDgradClaim, kNumDgradBlockNs, BLOCK_M);
            }
        } else if (warp_idx >= 4) {
            const uint32_t epilogue_warp_idx = warp_idx - 4;
            const uint32_t epilogue_thread_idx =
                epilogue_warp_idx * 32 + lane_idx;
            uint32_t current_iter = 0;

            for_each_dgrad_block(
                [&](const uint32_t&, const uint32_t& pool_block_offset,
                    const uint32_t& m_block_idx,
                    const uint32_t& n_block_idx,
                    const uint32_t& valid_m) {
                    acquire_dy_block(pool_block_offset + m_block_idx, valid_m);
                    const uint32_t accum_stage =
                        current_iter % kNumEpilogueStages;
                    const uint32_t accum_phase =
                        (current_iter++ /
                         kNumEpilogueStages) &
                        1;
                    tmem_full_barriers[accum_stage]->wait(
                        accum_phase);
                    ptx::tcgen05_after_thread_sync();
                    const uint32_t effective_m =
                        math::align(valid_m, 16u);

                    if constexpr (kRegW2Fp4) {
                        // Every epilogue warpgroup owns disjoint 16-row slices; no smem staging
                        // and no epilogue-wide named barrier. Element math is the parent's.
                        constexpr uint32_t kGroups = kNumDgradEpilogueThreads / 128;
                        const uint32_t group = epilogue_warp_idx / 4;
                        const uint32_t warp = epilogue_warp_idx % 4;
                        const bool has_activation_clamp = activation_limit > 0.0f;
                        // 8-row units, start group rotated per tile: 30 units over 7 groups
                        // instead of 15 16-row slices (critical group 3 slices = 6 units).
                        const uint32_t num_units = effective_m / 8;
                        const uint32_t rot = (current_iter - 1) % kGroups;
                        for (uint32_t u = (group + kGroups - rot) % kGroups; u < num_units; u += kGroups) {
                            {
                                const uint32_t first_row = u * 8 + 2 * (lane_idx % 4);
                                const uint32_t first_col = n_block_idx * BLOCK_N + warp * 32 +
                                    2 * (lane_idx / 8) + ((lane_idx & 4) ? 8 : 0);
                                // Hoist all 10 read-only global loads (2 route weights + 4 gate/up pairs)
                                // before TMEM load/cast/shuffle to overlap L2/DRAM latency.
                                float rw_pre[2];
                                uint32_t gate_pre[2][2];
                                uint32_t up_pre[2][2];
                                uint32_t ghe_pre[2][2];
                                #pragma unroll
                                for (uint32_t j = 0; j < 2; ++j) {
                                    const uint32_t local_m = first_row + j;
                                    if (local_m < valid_m) {
                                        const uint32_t pool_row = (pool_block_offset + m_block_idx) * BLOCK_M + local_m;
                                        const uint64_t act_row = static_cast<uint64_t>(pool_row) * (2*kIntermediateHidden);
                                        rw_pre[j] = route_weights_fp32 != nullptr
                                            ? __ldg(route_weights_fp32 + pool_row)
                                            : static_cast<float>(cutlass::bfloat16_t::bitcast(__ldg(reinterpret_cast<const uint16_t*>(route_weights + pool_row))));
                                        #pragma unroll
                                        for (uint32_t k = 0; k < 2; ++k) {
                                            const uint32_t hidden_col = first_col + k * 16;
                                            const uint32_t gate_col = (hidden_col / 8) * 16 + (hidden_col & 7);
                                            gate_pre[k][j] = __ldg(reinterpret_cast<const uint32_t*>(gate_up_output + act_row + gate_col));
                                            up_pre[k][j] = __ldg(reinterpret_cast<const uint32_t*>(gate_up_output + act_row + gate_col + 8));
                                            if constexpr (kHasGradHExtra) {
                                                ghe_pre[k][j] = __ldg(reinterpret_cast<const uint32_t*>(
                                                    grad_h_extra + static_cast<uint64_t>(pool_row) * kIntermediateHidden + hidden_col));
                                            }
                                        }
                                    }
                                }
                                const uint32_t addr = accum_stage * UMMA_N + u * 8;
                                uint32_t values[8];
                                cute::SM100_TMEM_LOAD_16dp256b1x::copy(
                                    addr, values[0], values[1], values[2], values[3]);
                                cute::SM100_TMEM_LOAD_16dp256b1x::copy(
                                    addr | 0x00100000, values[4], values[5], values[6], values[7]);
                                cutlass::arch::fence_view_async_tmem_load();
                                uint32_t packed[4];
                                #pragma unroll
                                for (uint32_t r = 0; r < 4; ++r) {
                                    const uint32_t value = math::cast_into_bf16_and_pack(values[2*r], values[2*r+1]);
                                    const uint32_t peer = __shfl_xor_sync(0xffffffffu, value, 4);
                                    packed[r] = (lane_idx & 4)
                                        ? __byte_perm(peer, value, 0x7632)
                                        : __byte_perm(value, peer, 0x5410);
                                }
                                const bool fuse_rg = (kRouteWeightMode == RouteWeightMode::PreDown) &&
                                    kComputeRouteGrad && (h_act_output == h_weighted_output);
                                float rg_acc[2] = {0.0f, 0.0f};
                                #pragma unroll
                                for (uint32_t k = 0; k < 2; ++k) {
                                    const uint32_t p0 = packed[2*k], p1 = packed[2*k+1];
                                    const uint32_t sent = (lane_idx & 4) ? p0 : p1;
                                    const uint32_t peer = __shfl_xor_sync(0xffffffffu, sent, 4);
                                    const uint32_t q0 = (lane_idx & 4) ? peer : p0;
                                    const uint32_t q1 = (lane_idx & 4) ? p1 : peer;
                                    #pragma unroll
                                    for (uint32_t j = 0; j < 2; ++j) {
                                        const uint32_t local_m = first_row + j;
                                        if (local_m >= valid_m) continue;
                                        const uint32_t pool_row = (pool_block_offset + m_block_idx) * BLOCK_M + local_m;
                                        const uint32_t hidden_col = first_col + k * 16;
                                        const uint64_t row_offset = static_cast<uint64_t>(pool_row) * kIntermediateHidden + hidden_col;
                                        const uint64_t act_row = static_cast<uint64_t>(pool_row) * (2*kIntermediateHidden);
                                        const uint32_t dh_pair = j ? q1 : q0;
                                        const uint32_t gate_pair = gate_pre[k][j];
                                        const uint32_t up_pair = up_pre[k][j];
                                        const float route_weight = rw_pre[j];
                                        uint32_t h_pair = 0, hw_pair = 0, dg_pair = 0, du_pair = 0, grad_h_sum_pair = 0;
                                        #pragma unroll
                                        for (uint32_t half = 0; half < 2; ++half) {
                                            cd_dtype_t grad_h_w2 = reinterpret_cast<const cd_dtype_t*>(&dh_pair)[half];
                                            if constexpr (kHasGradHExtra) {
                                                const cd_dtype_t ghe = reinterpret_cast<const cd_dtype_t*>(&ghe_pre[k][j])[half];
                                                grad_h_w2 = cd_dtype_t(__fadd_rn(static_cast<float>(grad_h_w2), static_cast<float>(ghe)));
                                                grad_h_sum_pair |= static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&grad_h_w2)) << (16*half);
                                            }
                                            const cd_dtype_t grad_h_bf16 =
                                                kRouteWeightMode == RouteWeightMode::PostDown
                                                ? grad_h_w2
                                                : cd_dtype_t(static_cast<float>(grad_h_w2) * route_weight);
                                            const float grad_h = static_cast<float>(grad_h_bf16);
                                            const float gate_unclamped = static_cast<float>(reinterpret_cast<const cd_dtype_t*>(&gate_pair)[half]);
                                            const float up_unclamped = static_cast<float>(reinterpret_cast<const cd_dtype_t*>(&up_pair)[half]);
                                            const bool gate_in_range = !has_activation_clamp || gate_unclamped <= activation_limit;
                                            const bool up_in_range = !has_activation_clamp ||
                                                (up_unclamped >= -activation_limit && up_unclamped <= activation_limit);
                                            const float gate = has_activation_clamp
                                                ? cute::min(gate_unclamped, activation_limit) : gate_unclamped;
                                            const float up = has_activation_clamp
                                                ? cute::min(cute::max(up_unclamped, -activation_limit), activation_limit)
                                                : up_unclamped;
                                            float z;
                                            float dz_dgate;
                                            if constexpr (kActivationType == ActivationType::GeGLU) {
                                                constexpr float kAlpha = 1.5957691216057308f;
                                                constexpr float kBeta = 0.044715f;
                                                constexpr float kThreeBeta = 0.134145f;
                                                const float gate_sq = __fmul_rn(gate, gate);
                                                z = __fmul_rn(__fmul_rn(kAlpha, gate), __fadd_rn(1.0f, __fmul_rn(kBeta, gate_sq)));
                                                dz_dgate = __fmul_rn(kAlpha, __fadd_rn(1.0f, __fmul_rn(kThreeBeta, gate_sq)));
                                            } else {
                                                z = gate;
                                                dz_dgate = 1.0f;
                                            }
                                            // In MXFP4 kRegW2Fp4, SiTU fast_math=True uses __expf/__fdividef to match FP8 forward; fast_math=False keeps precise expf and 1.0f/denom.
                                            const float neg_exp = (kActivationType == ActivationType::SiTU && !kFastMath) ? expf(-z) : __expf(-z);
                                            const float denom = __fadd_rn(1.0f, neg_exp);
                                            const float sig = (kActivationType == ActivationType::SiTU && !kFastMath) ? (1.0f / denom) : __fdividef(1.0f, denom);
                                            cd_dtype_t h_act_bf16;
                                            cd_dtype_t grad_gate_bf16;
                                            cd_dtype_t grad_up_bf16;
                                            if constexpr (kActivationType == ActivationType::SiTU) {
                                                const float tg = kFastMath ? __tanhf(gate / kSituBeta) : tanhf(gate / kSituBeta);
                                                const float sg = __fmul_rn(__fmul_rn(kSituBeta, tg), sig);
                                                float su = up;
                                                float du = 1.0f;
                                                if constexpr (kSituLinearBeta != cute::numeric_limits<float>::infinity()) {
                                                    const float tu = kFastMath ? __tanhf(up / kSituLinearBeta) : tanhf(up / kSituLinearBeta);
                                                    su = __fmul_rn(kSituLinearBeta, tu);
                                                    du = kFastMath ? __fsub_rn(1.0f, __fmul_rn(tu, tu)) : __fmaf_rn(-tu, tu, 1.0f);
                                                }
                                                const float dg = kFastMath
                                                    ? __fadd_rn(__fmul_rn(__fsub_rn(1.0f, __fmul_rn(tg, tg)), sig), __fmul_rn(sg, __fsub_rn(1.0f, sig)))
                                                    : __fmaf_rn(__fmaf_rn(-tg, tg, 1.0f), sig, __fmul_rn(sg, __fsub_rn(1.0f, sig)));
                                                h_act_bf16 = cd_dtype_t(__fmul_rn(sg, su));
                                                grad_gate_bf16 = cd_dtype_t(gate_in_range ? __fmul_rn(__fmul_rn(grad_h, su), dg) : 0.0f);
                                                grad_up_bf16 = cd_dtype_t(up_in_range ? __fmul_rn(__fmul_rn(grad_h, sg), du) : 0.0f);
                                            } else {
                                                const float activated_gate = __fmul_rn(gate, sig);
                                                h_act_bf16 = cd_dtype_t(__fmul_rn(activated_gate, up));
                                                const float one_minus_sig = __fsub_rn(1.0f, sig);
                                                const float gate_sig = __fmul_rn(gate, sig);
                                                const float activation_grad = __fadd_rn(
                                                    sig, __fmul_rn(__fmul_rn(gate_sig, one_minus_sig), dz_dgate));
                                                grad_gate_bf16 = cd_dtype_t(
                                                    gate_in_range ? __fmul_rn(__fmul_rn(grad_h, up), activation_grad) : 0.0f);
                                                grad_up_bf16 = cd_dtype_t(
                                                    up_in_range ? __fmul_rn(grad_h, activated_gate) : 0.0f);
                                            }
                                            const cd_dtype_t h_weighted_bf16 =
                                                kRouteWeightMode == RouteWeightMode::PostDown
                                                ? h_act_bf16
                                                : cd_dtype_t(__fmul_rn(static_cast<float>(h_act_bf16), route_weight));
                                            if (fuse_rg) {
                                                rg_acc[j] = __fmaf_rn(static_cast<float>(grad_h_w2), static_cast<float>(h_act_bf16), rg_acc[j]);
                                            }
                                            h_pair |= static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&h_act_bf16)) << (16*half);
                                            hw_pair |= static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&h_weighted_bf16)) << (16*half);
                                            dg_pair |= static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&grad_gate_bf16)) << (16*half);
                                            du_pair |= static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&grad_up_bf16)) << (16*half);
                                        }
                                        // Parent store order: grad_h, h_act, h_weighted, grad_gate, grad_up.
                                        // When h_act_output == h_weighted_output (fused wgrad), neither grad_h nor h_act is read after Kernel A
                                        // (PreDown fuses route_grad partials; PostDown reads grad_y * down_unweighted instead).
                                        if (!fuse_rg && (!kCommClaim || h_act_output != h_weighted_output)) {
                                            *reinterpret_cast<uint32_t*>(grad_h_output + row_offset) = kHasGradHExtra ? grad_h_sum_pair : dh_pair;
                                            *reinterpret_cast<uint32_t*>(h_act_output + row_offset) = h_pair;
                                        }
                                        if constexpr (kWriteWgradInputs) {
                                            *reinterpret_cast<uint32_t*>(h_weighted_output + row_offset) = hw_pair;
                                        }
                                        *reinterpret_cast<uint32_t*>(grad_gate_up_output + act_row + hidden_col) = dg_pair;
                                        *reinterpret_cast<uint32_t*>(grad_gate_up_output + act_row + kIntermediateHidden + hidden_col) = du_pair;
                                    }
                                }
                                if (fuse_rg) {
                                    // Reduce the 8 lanes (stride 4) owning the same row within this warp.
                                    #pragma unroll
                                    for (uint32_t j = 0; j < 2; ++j) {
                                        float v = rg_acc[j];
                                        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 16));
                                        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 8));
                                        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
                                        const uint32_t local_m = first_row + j;
                                        if (lane_idx < 4 && local_m < valid_m) {
                                            const uint32_t pool_row = (pool_block_offset + m_block_idx) * BLOCK_M + local_m;
                                            reinterpret_cast<float*>(grad_h_output)[
                                                static_cast<uint64_t>(pool_row) * (kNumDgradBlockNs * 4) +
                                                n_block_idx * 4 + warp] = v;
                                        }
                                    }
                                }
                            }
                        }
                    } else if constexpr (kRegisterW2Epilogue) {
                        // Six independent warpgroups own disjoint row slices.
                        // Every epilogue thread still releases the original TMEM slot.
                        constexpr uint32_t kGroups = kNumDgradEpilogueThreads / 128;
                        const uint32_t group = epilogue_warp_idx / 4;
                        const uint32_t warp = epilogue_warp_idx % 4;
                        for (uint32_t s = group; s < effective_m / STORE_BLOCK_M; s += kGroups) {
                            #pragma unroll
                            for (uint32_t i = 0; i < STORE_BLOCK_M / 8; ++i) {
                                const uint32_t addr = accum_stage * UMMA_N + s * STORE_BLOCK_M + i * 8;
                                uint32_t values[8];
                                cute::SM100_TMEM_LOAD_16dp256b1x::copy(
                                    addr, values[0], values[1], values[2], values[3]);
                                cute::SM100_TMEM_LOAD_16dp256b1x::copy(
                                    addr | 0x00100000, values[4], values[5], values[6], values[7]);
                                cutlass::arch::fence_view_async_tmem_load();
                                uint32_t packed[4];
                                #pragma unroll
                                for (uint32_t r = 0; r < 4; ++r) {
                                    // Same BF16 conversion as the shared-transpose parent.
                                    const uint32_t value = math::cast_into_bf16_and_pack(values[2*r], values[2*r+1]);
                                    const uint32_t peer = __shfl_xor_sync(0xffffffffu, value, 4);
                                    packed[r] = (lane_idx & 4)
                                        ? __byte_perm(peer, value, 0x7632)
                                        : __byte_perm(value, peer, 0x5410);
                                }
                                const uint32_t first_row = s * STORE_BLOCK_M + i * 8 + 2 * (lane_idx % 4);
                                const uint32_t first_col = n_block_idx * BLOCK_N + warp * 32 +
                                    2 * (lane_idx / 8) + ((lane_idx & 4) ? 8 : 0);
                                #pragma unroll
                                for (uint32_t k = 0; k < 2; ++k) {
                                    const uint32_t p0 = packed[2*k], p1 = packed[2*k+1];
                                    const uint32_t sent = (lane_idx & 4) ? p0 : p1;
                                    const uint32_t peer = __shfl_xor_sync(0xffffffffu, sent, 4);
                                    const uint32_t q0 = (lane_idx & 4) ? peer : p0;
                                    const uint32_t q1 = (lane_idx & 4) ? p1 : peer;
                                    // Every lane executes the register exchange before masking tails.
                                    #pragma unroll
                                    for (uint32_t j = 0; j < 2; ++j) {
                                        const uint32_t local_m = first_row + j;
                                        if (local_m >= valid_m) continue;
                                        const uint32_t pool_row = (pool_block_offset + m_block_idx) * BLOCK_M + local_m;
                                        const uint32_t hidden_col = first_col + k * 16;
                                        const uint64_t row_offset = static_cast<uint64_t>(pool_row) * kIntermediateHidden + hidden_col;
                                        const uint64_t gate_offset = static_cast<uint64_t>(pool_row) * (2*kIntermediateHidden) + hidden_col;
                                        const uint32_t dh_pair = j ? q1 : q0;
                                        const uint32_t gate_pair = *reinterpret_cast<const uint32_t*>(gate_up_output + gate_offset);
                                        const uint32_t up_pair = *reinterpret_cast<const uint32_t*>(gate_up_output + gate_offset + kIntermediateHidden);
                                        uint32_t h_pair = 0, dg_pair = 0, du_pair = 0, grad_h_sum_pair = 0;
                                        uint32_t ghe_pair_reg = 0u;
                                        if constexpr (kHasGradHExtra) {
                                            ghe_pair_reg = __ldg(reinterpret_cast<const uint32_t*>(grad_h_extra + row_offset));
                                        }
                                        #pragma unroll
                                        for (uint32_t half = 0; half < 2; ++half) {
                                            cd_dtype_t grad_h_w2 = reinterpret_cast<const cd_dtype_t*>(&dh_pair)[half];
                                            if constexpr (kHasGradHExtra) {
                                                const cd_dtype_t ghe = reinterpret_cast<const cd_dtype_t*>(&ghe_pair_reg)[half];
                                                grad_h_w2 = cd_dtype_t(__fadd_rn(static_cast<float>(grad_h_w2), static_cast<float>(ghe)));
                                                grad_h_sum_pair |= static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&grad_h_w2)) << (16*half);
                                            }
                                            const float grad_h = static_cast<float>(grad_h_w2);
                                            const float gate_unclamped = static_cast<float>(reinterpret_cast<const cd_dtype_t*>(&gate_pair)[half]);
                                            const float up_unclamped = static_cast<float>(reinterpret_cast<const cd_dtype_t*>(&up_pair)[half]);
                                            // BEGIN unchanged parent scalar arithmetic
                                            const bool has_activation_clamp =
                                                kBF16Mode
                                                ? activation_limit !=
                                                      cute::numeric_limits<
                                                          float>::infinity()
                                                : activation_limit > 0.0f;
                                            const bool gate_in_range =
                                                !has_activation_clamp ||
                                                gate_unclamped <=
                                                    activation_limit;
                                            const bool up_in_range =
                                                !has_activation_clamp ||
                                                (up_unclamped >=
                                                     -activation_limit &&
                                                 up_unclamped <=
                                                     activation_limit);
                                            const float gate =
                                                has_activation_clamp
                                                ? cute::min(
                                                      gate_unclamped,
                                                      activation_limit)
                                                : gate_unclamped;
                                            const float up =
                                                has_activation_clamp
                                                ? cute::min(
                                                      cute::max(
                                                          up_unclamped,
                                                          -activation_limit),
                                                      activation_limit)
                                                : up_unclamped;
                                            float z;
                                            float dz_dgate;
                                            if constexpr (
                                                kActivationType ==
                                                ActivationType::GeGLU) {
                                                constexpr float kAlpha =
                                                    1.5957691216057308f;
                                                constexpr float kBeta = 0.044715f;
                                                // Python evaluates 3.0 * beta in FP64 before
                                                // converting the scalar to FP32. Multiplying
                                                // the already-rounded kBeta by 3.0f is one ULP
                                                // lower and changes BF16 ties in GeGLU dgate.
                                                constexpr float kThreeBeta = 0.134145f;
                                                const float gate_sq =
                                                    __fmul_rn(gate, gate);
                                                z = __fmul_rn(
                                                    __fmul_rn(kAlpha, gate),
                                                    __fadd_rn(
                                                        1.0f,
                                                        __fmul_rn(
                                                            kBeta, gate_sq)));
                                                dz_dgate = __fmul_rn(
                                                    kAlpha,
                                                    __fadd_rn(
                                                        1.0f,
                                                        __fmul_rn(
                                                            kThreeBeta,
                                                            gate_sq)));
                                            } else {
                                                z = gate;
                                                dz_dgate = 1.0f;
                                            }
                                            const float neg_exp =
                                                ((!kBF16Mode || kFastMath) &&
                                                 kActivationType != ActivationType::SiTU)
                                                ? __expf(-z)
                                                : expf(-z);
                                            const float denom =
                                                __fadd_rn(1.0f, neg_exp);
                                            const float sig =
                                                1.0f / denom;
                                            cd_dtype_t h_act_bf16;
                                            cd_dtype_t grad_gate_bf16;
                                            cd_dtype_t grad_up_bf16;
                                            if constexpr (kActivationType == ActivationType::SiTU) {
                                                // SiTU fast backward changes only tanh. Keep
                                                // the precise sigmoid and BF16 boundaries.
                                                const float tg = kFastMath
                                                    ? __tanhf(gate / kSituBeta)
                                                    : tanhf(gate / kSituBeta);
                                                const float sg = __fmul_rn(__fmul_rn(kSituBeta, tg), sig);
                                                float su = up;
                                                float du = 1.0f;
                                                if constexpr (kSituLinearBeta != cute::numeric_limits<float>::infinity()) {
                                                    const float tu = kFastMath
                                                        ? __tanhf(up / kSituLinearBeta)
                                                        : tanhf(up / kSituLinearBeta);
                                                    su = __fmul_rn(kSituLinearBeta, tu);
                                                    // CuTe contracts the precise up derivative into one FMA.
                                                    du = kFastMath
                                                        ? __fsub_rn(1.0f, __fmul_rn(tu, tu))
                                                        : __fmaf_rn(-tu, tu, 1.0f);
                                                }
                                                // Match the CuTe SiTU derivative FMA boundaries.
                                                const float dg = kFastMath
                                                    ? __fadd_rn(
                                                          __fmul_rn(__fsub_rn(1.0f, __fmul_rn(tg, tg)), sig),
                                                          __fmul_rn(sg, __fsub_rn(1.0f, sig)))
                                                    : __fmaf_rn(
                                                          __fmaf_rn(-tg, tg, 1.0f), sig,
                                                          __fmul_rn(sg, __fsub_rn(1.0f, sig)));
                                                h_act_bf16 = cd_dtype_t(__fmul_rn(sg, su));
                                                grad_gate_bf16 = cd_dtype_t(__fmul_rn(__fmul_rn(grad_h, su), dg));
                                                grad_up_bf16 = cd_dtype_t(__fmul_rn(__fmul_rn(grad_h, sg), du));
                                            } else if constexpr (
                                                kBF16Mode &&
                                                kActivationType ==
                                                    ActivationType::SwiGLU) {
                                                if (!has_activation_clamp) {
                                                    // Native grouped experts materialize
                                                    // BF16 SiLU, BF16 SiLU*up, and BF16
                                                    // grad_h*up before aten::silu_backward.
                                                    const cd_dtype_t silu_bf16 =
                                                        cd_dtype_t(
                                                            gate / denom);
                                                    h_act_bf16 =
                                                        cd_dtype_t(
                                                            __fmul_rn(
                                                                static_cast<
                                                                    float>(
                                                                    silu_bf16),
                                                                up));
                                                    const cd_dtype_t
                                                        grad_silu_bf16 =
                                                            cd_dtype_t(
                                                                __fmul_rn(
                                                                    grad_h,
                                                                    up));
                                                    const float
                                                        one_minus_sig =
                                                            __fsub_rn(
                                                                1.0f, sig);
                                                    const float
                                                        silu_inner =
                                                            __fadd_rn(
                                                                1.0f,
                                                                __fmul_rn(
                                                                    gate,
                                                                    one_minus_sig));
                                                    const float
                                                        grad_silu_sig =
                                                            __fmul_rn(
                                                                static_cast<
                                                                    float>(
                                                                    grad_silu_bf16),
                                                                sig);
                                                    grad_gate_bf16 =
                                                        cd_dtype_t(
                                                            __fmul_rn(
                                                                grad_silu_sig,
                                                                silu_inner));
                                                    grad_up_bf16 =
                                                        cd_dtype_t(
                                                            __fmul_rn(
                                                                grad_h,
                                                                static_cast<
                                                                    float>(
                                                                    silu_bf16)));
                                                } else {
                                                    const float
                                                        activated_gate =
                                                            __fmul_rn(
                                                                gate, sig);
                                                    h_act_bf16 =
                                                        cd_dtype_t(
                                                            __fmul_rn(
                                                                activated_gate,
                                                                up));
                                                    const float
                                                        one_minus_sig =
                                                            __fsub_rn(
                                                                1.0f, sig);
                                                    const float gate_sig =
                                                        __fmul_rn(
                                                            gate, sig);
                                                    const float
                                                        activation_grad =
                                                            __fadd_rn(
                                                                sig,
                                                                __fmul_rn(
                                                                    __fmul_rn(
                                                                        gate_sig,
                                                                        one_minus_sig),
                                                                    dz_dgate));
                                                    grad_gate_bf16 =
                                                        cd_dtype_t(
                                                            gate_in_range
                                                            ? __fmul_rn(
                                                                  __fmul_rn(
                                                                      grad_h,
                                                                      up),
                                                                  activation_grad)
                                                            : 0.0f);
                                                    grad_up_bf16 =
                                                        cd_dtype_t(
                                                            up_in_range
                                                            ? __fmul_rn(
                                                                  grad_h,
                                                                  activated_gate)
                                                            : 0.0f);
                                                }
                                            } else {
                                                const float activated_gate =
                                                    __fmul_rn(gate, sig);
                                                h_act_bf16 =
                                                    cd_dtype_t(
                                                        __fmul_rn(
                                                            activated_gate, up));
                                                const float one_minus_sig =
                                                    __fsub_rn(1.0f, sig);
                                                const float gate_sig =
                                                    __fmul_rn(gate, sig);
                                                const float activation_grad =
                                                    __fadd_rn(
                                                        sig,
                                                        __fmul_rn(
                                                            __fmul_rn(
                                                                gate_sig,
                                                                one_minus_sig),
                                                            dz_dgate));
                                                grad_gate_bf16 =
                                                    cd_dtype_t(
                                                        gate_in_range
                                                        ? __fmul_rn(
                                                              __fmul_rn(
                                                                  grad_h,
                                                                  up),
                                                              activation_grad)
                                                        : 0.0f);
                                                grad_up_bf16 =
                                                    cd_dtype_t(
                                                        up_in_range
                                                        ? __fmul_rn(
                                                              grad_h,
                                                              activated_gate)
                                                        : 0.0f);
                                            }
                                            // END unchanged parent scalar arithmetic
                                            h_pair |= static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&h_act_bf16)) << (16*half);
                                            dg_pair |= static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&grad_gate_bf16)) << (16*half);
                                            du_pair |= static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&grad_up_bf16)) << (16*half);
                                        }
                                        // Post-down policy: preserve all parent stores, including aliases.
                                        *reinterpret_cast<uint32_t*>(grad_h_output + row_offset) = kHasGradHExtra ? grad_h_sum_pair : dh_pair;
                                        *reinterpret_cast<uint32_t*>(h_act_output + row_offset) = h_pair;
                                        *reinterpret_cast<uint32_t*>(h_weighted_output + row_offset) = h_pair;
                                        *reinterpret_cast<uint32_t*>(grad_gate_up_output + gate_offset) = dg_pair;
                                        *reinterpret_cast<uint32_t*>(grad_gate_up_output + gate_offset + kIntermediateHidden) = du_pair;
                                    }
                                }
                            }
                        }
                    } else {
                    for (uint32_t s = 0;
                         s < effective_m / STORE_BLOCK_M; ++s) {
                        cutlass::arch::NamedBarrier::sync(
                            kNumDgradEpilogueThreads, 0);
                        if constexpr (kStageGateUp) {
                            // Recompute's TMA stores are drained before dgrad.
                            // Stage gate/up in the idle output/scale storage
                            // while the first output tile receives TMEM dgrad.
                            #pragma unroll
                            for (uint32_t linear = epilogue_thread_idx * 8;
                                 linear < STORE_BLOCK_M * BLOCK_N;
                                 linear += kNumDgradEpilogueThreads * 8) {
                                const uint32_t local_m =
                                    s * STORE_BLOCK_M + linear / BLOCK_N;
                                if (local_m < valid_m) {
                                    const uint64_t offset =
                                        static_cast<uint64_t>(
                                            (pool_block_offset + m_block_idx) * BLOCK_M + local_m) *
                                            (2 * kIntermediateHidden) +
                                        n_block_idx * BLOCK_N + linear % BLOCK_N;
                                    ptx::cp_async_cg<256>(
                                        reinterpret_cast<const uint4*>(gate_up_output + offset),
                                        reinterpret_cast<uint4*>(smem_cd[1] + linear));
                                    ptx::cp_async_cg<256>(
                                        reinterpret_cast<const uint4*>(gate_up_output + offset + kIntermediateHidden),
                                        reinterpret_cast<uint4*>(smem_up + linear));
                                }
                            }
                            cutlass::arch::cp_async_fence();
                        }
                        if (epilogue_warp_idx <
                            kNumEpilogueThreads / 32) {
                            #pragma unroll
                            for (uint32_t i = 0;
                                 i < STORE_BLOCK_M / 8; ++i) {
                                const uint32_t tmem_addr =
                                    accum_stage * UMMA_N +
                                    s * STORE_BLOCK_M + i * 8;
                                uint32_t values[8];
                                cute::SM100_TMEM_LOAD_16dp256b1x::
                                    copy(
                                        tmem_addr, values[0],
                                        values[1], values[2],
                                        values[3]);
                                cute::SM100_TMEM_LOAD_16dp256b1x::
                                    copy(
                                        tmem_addr | 0x00100000,
                                        values[4], values[5],
                                        values[6], values[7]);
                                cutlass::arch::
                                    fence_view_async_tmem_load();

                                constexpr uint32_t kBankBytes = 16;
                                const uint32_t outer_atom =
                                    (epilogue_warp_idx / 2) *
                                    STORE_BLOCK_M * 128;
                                const uint32_t inner_atom =
                                    i * 8 * 128;
                                const uint32_t row = lane_idx % 8;
                                const uint32_t col =
                                    (epilogue_warp_idx % 2) * 4 +
                                    lane_idx / 8;
                                auto* smem_ptr =
                                    reinterpret_cast<uint8_t*>(
                                        smem_cd[0]) +
                                    outer_atom + inner_atom +
                                    row * (kBankBytes * 8) +
                                    (col ^ row) * kBankBytes;
                                ptx::SM90_U32x4_STSM_T<int>::copy(
                                    math::cast_into_bf16_and_pack(
                                        values[0], values[1]),
                                    math::cast_into_bf16_and_pack(
                                        values[2], values[3]),
                                    math::cast_into_bf16_and_pack(
                                        values[4], values[5]),
                                    math::cast_into_bf16_and_pack(
                                        values[6], values[7]),
                                    smem_ptr);
                            }
                        }
                        if constexpr (kStageGateUp)
                            cutlass::arch::cp_async_wait<0>();
                        cutlass::arch::NamedBarrier::sync(
                            kNumDgradEpilogueThreads, 0);

                        #pragma unroll
                        for (uint32_t linear =
                                 epilogue_thread_idx;
                             linear <
                                 STORE_BLOCK_M * BLOCK_N;
                             linear +=
                                 kNumDgradEpilogueThreads) {
                            const uint32_t row =
                                linear / BLOCK_N;
                            const uint32_t n =
                                linear - row * BLOCK_N;
                            const uint32_t local_m =
                                s * STORE_BLOCK_M + row;
                            if (local_m >= valid_m)
                                continue;

                            const uint32_t n_atom = n / 64;
                            const uint32_t n_in_atom =
                                n - n_atom * 64;
                            const uint32_t row_in_atom =
                                row & 7;
                            const uint32_t smem_byte_offset =
                                n_atom *
                                    STORE_BLOCK_M * 128 +
                                (row >> 3) * 8 * 128 +
                                row_in_atom * 128 +
                                ((n_in_atom >> 3) ^
                                 row_in_atom) *
                                    16 +
                                (n_in_atom & 7) *
                                    sizeof(cd_dtype_t);
                            cd_dtype_t grad_h_w2 =
                                *reinterpret_cast<
                                    cd_dtype_t*>(
                                    reinterpret_cast<
                                        uint8_t*>(
                                        smem_cd[0]) +
                                    smem_byte_offset);
                            const uint32_t pool_row =
                                (pool_block_offset +
                                 m_block_idx) *
                                    BLOCK_M +
                                local_m;
                            const uint32_t hidden_col =
                                n_block_idx * BLOCK_N + n;
                            const float route_weight =
                                route_weights_fp32 != nullptr
                                ? route_weights_fp32[pool_row]
                                : static_cast<float>(
                                      route_weights[pool_row]);
                            if constexpr (kHasGradHExtra) {
                                const uint16_t ghe_bits = __ldg(reinterpret_cast<const uint16_t*>(
                                    grad_h_extra + static_cast<uint64_t>(pool_row) * kIntermediateHidden + hidden_col));
                                grad_h_w2 = cd_dtype_t(__fadd_rn(
                                    static_cast<float>(grad_h_w2),
                                    static_cast<float>(cutlass::bfloat16_t::bitcast(ghe_bits))));
                            }
                            const cd_dtype_t grad_h_bf16 =
                                kRouteWeightMode ==
                                        RouteWeightMode::PostDown
                                ? grad_h_w2
                                : cd_dtype_t(
                                      static_cast<float>(
                                          grad_h_w2) *
                                      route_weight);
                            // Clamped BF16 SwiGLU fuses route multiplication
                            // into the FP32 VJP. Do not insert a BF16 round.
                            const bool clamped_swiglu =
                                kBF16Mode &&
                                kActivationType == ActivationType::SwiGLU &&
                                activation_limit !=
                                    cute::numeric_limits<float>::infinity();
                            const float grad_h =
                                clamped_swiglu &&
                                        kRouteWeightMode == RouteWeightMode::PreDown
                                ? __fmul_rn(static_cast<float>(grad_h_w2),
                                            route_weight)
                                : static_cast<float>(grad_h_bf16);
                            // This is the W2 dgrad output before any pre-down
                            // route multiplication. In post-down mode its GEMM
                            // input was already weighted BF16 grad-y.
                            grad_h_output[
                                static_cast<uint64_t>(
                                    pool_row) *
                                    kIntermediateHidden +
                                hidden_col] =
                                grad_h_w2;
                            const uint32_t chunk =
                                hidden_col / 8;
                            const uint32_t in_chunk =
                                hidden_col & 7;
                            const uint32_t gate_col =
                                kBF16Mode
                                ? hidden_col
                                : chunk * 16 + in_chunk;
                            const uint32_t up_col =
                                kBF16Mode
                                ? kIntermediateHidden +
                                      hidden_col
                                : gate_col + 8;
                            const float gate_unclamped =
                                kStageGateUp
                                ? static_cast<float>(smem_cd[1][linear])
                                : static_cast<float>(
                                    gate_up_output[
                                        static_cast<uint64_t>(
                                            pool_row) *
                                            (2 *
                                             kIntermediateHidden) +
                                        gate_col]);
                            const float up_unclamped =
                                kStageGateUp
                                ? static_cast<float>(smem_up[linear])
                                : static_cast<float>(
                                    gate_up_output[
                                        static_cast<uint64_t>(
                                            pool_row) *
                                            (2 *
                                             kIntermediateHidden) +
                                        up_col]);

                            const bool has_activation_clamp =
                                kBF16Mode
                                ? activation_limit !=
                                      cute::numeric_limits<
                                          float>::infinity()
                                : activation_limit > 0.0f;
                            const bool gate_in_range =
                                !has_activation_clamp ||
                                gate_unclamped <=
                                    activation_limit;
                            const bool up_in_range =
                                !has_activation_clamp ||
                                (up_unclamped >=
                                     -activation_limit &&
                                 up_unclamped <=
                                     activation_limit);
                            const float gate =
                                has_activation_clamp
                                ? cute::min(
                                      gate_unclamped,
                                      activation_limit)
                                : gate_unclamped;
                            const float up =
                                has_activation_clamp
                                ? cute::min(
                                      cute::max(
                                          up_unclamped,
                                          -activation_limit),
                                      activation_limit)
                                : up_unclamped;
                            float z;
                            float dz_dgate;
                            if constexpr (
                                kActivationType ==
                                ActivationType::GeGLU) {
                                constexpr float kAlpha =
                                    1.5957691216057308f;
                                constexpr float kBeta = 0.044715f;
                                // Python evaluates 3.0 * beta in FP64 before
                                // converting the scalar to FP32. Multiplying
                                // the already-rounded kBeta by 3.0f is one ULP
                                // lower and changes BF16 ties in GeGLU dgate.
                                constexpr float kThreeBeta = 0.134145f;
                                const float gate_sq =
                                    __fmul_rn(gate, gate);
                                z = __fmul_rn(
                                    __fmul_rn(kAlpha, gate),
                                    __fadd_rn(
                                        1.0f,
                                        __fmul_rn(
                                            kBeta, gate_sq)));
                                dz_dgate = __fmul_rn(
                                    kAlpha,
                                    __fadd_rn(
                                        1.0f,
                                        __fmul_rn(
                                            kThreeBeta,
                                            gate_sq)));
                            } else {
                                z = gate;
                                dz_dgate = 1.0f;
                            }
                            const float neg_exp =
                                ((!kBF16Mode || kFastMath) &&
                                 kActivationType != ActivationType::SiTU)
                                ? __expf(-z)
                                : expf(-z);
                            const float denom =
                                __fadd_rn(1.0f, neg_exp);
                            const float sig =
                                1.0f / denom;
                            cd_dtype_t h_act_bf16;
                            float h_act_fp32 = 0.0f;
                            cd_dtype_t grad_gate_bf16;
                            cd_dtype_t grad_up_bf16;
                            if constexpr (kActivationType == ActivationType::SiTU) {
                                // SiTU fast backward changes only tanh. Keep
                                // the precise sigmoid and BF16 boundaries.
                                const float tg = kFastMath
                                    ? __tanhf(gate / kSituBeta)
                                    : tanhf(gate / kSituBeta);
                                const float sg = __fmul_rn(__fmul_rn(kSituBeta, tg), sig);
                                float su = up;
                                float du = 1.0f;
                                if constexpr (kSituLinearBeta != cute::numeric_limits<float>::infinity()) {
                                    const float tu = kFastMath
                                        ? __tanhf(up / kSituLinearBeta)
                                        : tanhf(up / kSituLinearBeta);
                                    su = __fmul_rn(kSituLinearBeta, tu);
                                    // CuTe contracts the precise up derivative into one FMA.
                                    du = kFastMath
                                        ? __fsub_rn(1.0f, __fmul_rn(tu, tu))
                                        : __fmaf_rn(-tu, tu, 1.0f);
                                }
                                // Match the CuTe SiTU derivative FMA boundaries.
                                const float dg = kFastMath
                                    ? __fadd_rn(
                                          __fmul_rn(__fsub_rn(1.0f, __fmul_rn(tg, tg)), sig),
                                          __fmul_rn(sg, __fsub_rn(1.0f, sig)))
                                    : __fmaf_rn(
                                          __fmaf_rn(-tg, tg, 1.0f), sig,
                                          __fmul_rn(sg, __fsub_rn(1.0f, sig)));
                                h_act_bf16 = cd_dtype_t(__fmul_rn(sg, su));
                                grad_gate_bf16 = cd_dtype_t(gate_in_range ? __fmul_rn(__fmul_rn(grad_h, su), dg) : 0.0f);
                                grad_up_bf16 = cd_dtype_t(up_in_range ? __fmul_rn(__fmul_rn(grad_h, sg), du) : 0.0f);
                            } else if constexpr (
                                kBF16Mode &&
                                kActivationType ==
                                    ActivationType::SwiGLU) {
                                if (!has_activation_clamp) {
                                    // Native grouped experts materialize
                                    // BF16 SiLU, BF16 SiLU*up, and BF16
                                    // grad_h*up before aten::silu_backward.
                                    const cd_dtype_t silu_bf16 =
                                        cd_dtype_t(
                                            gate / denom);
                                    h_act_bf16 =
                                        cd_dtype_t(
                                            __fmul_rn(
                                                static_cast<
                                                    float>(
                                                    silu_bf16),
                                                up));
                                    const cd_dtype_t
                                        grad_silu_bf16 =
                                            cd_dtype_t(
                                                __fmul_rn(
                                                    grad_h,
                                                    up));
                                    const float
                                        one_minus_sig =
                                            __fsub_rn(
                                                1.0f, sig);
                                    const float
                                        silu_inner =
                                            __fadd_rn(
                                                1.0f,
                                                __fmul_rn(
                                                    gate,
                                                    one_minus_sig));
                                    const float
                                        grad_silu_sig =
                                            __fmul_rn(
                                                static_cast<
                                                    float>(
                                                    grad_silu_bf16),
                                                sig);
                                    grad_gate_bf16 =
                                        cd_dtype_t(
                                            __fmul_rn(
                                                grad_silu_sig,
                                                silu_inner));
                                    grad_up_bf16 =
                                        cd_dtype_t(
                                            __fmul_rn(
                                                grad_h,
                                                static_cast<
                                                    float>(
                                                    silu_bf16)));
                                } else {
                                    // Same FP32 boundaries/expression as native
                                    // exact clamped SwiGLU, including SiLU VJP.
                                    const float activated_gate = gate / denom;
                                    h_act_fp32 =
                                        __fmul_rn(activated_gate, up);
                                    h_act_bf16 = cd_dtype_t(h_act_fp32);
                                    const float silu_factor = __fmaf_rn(
                                        gate, __fsub_rn(1.0f, sig), 1.0f);
                                    grad_gate_bf16 = cd_dtype_t(
                                        gate_in_range
                                        ? __fmul_rn(
                                              __fmul_rn(
                                                  __fmul_rn(grad_h, up), sig),
                                              silu_factor)
                                        : 0.0f);
                                    grad_up_bf16 = cd_dtype_t(
                                        up_in_range
                                        ? __fmul_rn(grad_h, activated_gate)
                                        : 0.0f);
                                }
                            } else {
                                const float activated_gate =
                                    __fmul_rn(gate, sig);
                                h_act_bf16 =
                                    cd_dtype_t(
                                        __fmul_rn(
                                            activated_gate, up));
                                const float one_minus_sig =
                                    __fsub_rn(1.0f, sig);
                                const float gate_sig =
                                    __fmul_rn(gate, sig);
                                const float activation_grad =
                                    __fadd_rn(
                                        sig,
                                        __fmul_rn(
                                            __fmul_rn(
                                                gate_sig,
                                                one_minus_sig),
                                            dz_dgate));
                                grad_gate_bf16 =
                                    cd_dtype_t(
                                        gate_in_range
                                        ? __fmul_rn(
                                              __fmul_rn(
                                                  grad_h,
                                                  up),
                                              activation_grad)
                                        : 0.0f);
                                grad_up_bf16 =
                                    cd_dtype_t(
                                        up_in_range
                                        ? __fmul_rn(
                                              grad_h,
                                              activated_gate)
                                        : 0.0f);
                            }
                            h_act_output[
                                static_cast<uint64_t>(
                                    pool_row) *
                                    kIntermediateHidden +
                                hidden_col] =
                                h_act_bf16;
                            // PRE_DOWN may phase-alias h_act and h_weighted.
                            // Preserve unweighted h until its route-gradient
                            // reduction, then overwrite it in a later phase.
                            if (!(
                                    kBF16Mode &&
                                    kRouteWeightMode ==
                                        RouteWeightMode::PreDown &&
                                    h_act_output ==
                                        h_weighted_output)) {
                                h_weighted_output[
                                    static_cast<uint64_t>(
                                        pool_row) *
                                        kIntermediateHidden +
                                    hidden_col] =
                                    kRouteWeightMode ==
                                            RouteWeightMode::PostDown
                                    ? h_act_bf16
                                    : cd_dtype_t(__fmul_rn(
                                          clamped_swiglu
                                          ? h_act_fp32
                                          : static_cast<float>(h_act_bf16),
                                          route_weight));
                            }
                            grad_gate_up_output[
                                static_cast<uint64_t>(
                                    pool_row) *
                                    (2 *
                                     kIntermediateHidden) +
                                hidden_col] =
                                grad_gate_bf16;
                            grad_gate_up_output[
                                static_cast<uint64_t>(
                                    pool_row) *
                                    (2 *
                                     kIntermediateHidden) +
                                kIntermediateHidden +
                                hidden_col] =
                                grad_up_bf16;
                        }
                    }
                    }
                    ptx::tcgen05_before_thread_sync();
                    tmem_empty_barriers[accum_stage]->arrive(0u);
                });
            if constexpr (kCommClaim) {
                __syncwarp();
                if (lane_idx == 0 && cc_ring_tiles > 0) {
                    __threadfence();
                    ptx::red_add_rel(cc_counters + kCcDgradDone, cc_ring_tiles);
                }
            }

        }

        if constexpr (kConsumeDyBlocks) {
            // The coupled producer completes its cross-rank last-reader
            // barrier before exiting. This wait therefore retires every peer's
            // dY reads before W13 can overwrite that source plane with dX.
            asm volatile("griddepcontrol.wait;" ::: "memory");
        }
        __syncthreads();
        if constexpr (
            kCompileW13Dgrad ||
            (kComputeRouteGrad && !kInputsPrepared)) {
            // W13 dgrad and PRE_DOWN route reduction both consume rows
            // produced by every CTA in the preceding L2-dgrad/SwiGLU phase.
            // Cluster synchronization is insufficient here: an early cluster
            // can otherwise read rows whose owning cluster has not stored
            // them yet.  Route-only autograd must take this barrier even when
            // W13 dgrad is compile-time disabled.
            if constexpr (kCommClaim) {
                if (threadIdx.x == 0)
                    cc_wait_count(kCcDgradDone, (kNumDgradEpilogueThreads / 32) *
                                                cc_total_blocks(BLOCK_M, kNumDgradBlockNs));
                __syncthreads();
                asm volatile("fence.proxy.async.global;" ::: "memory");
            } else {
                full_grid_phase_barrier(12);
            }
        }

        if constexpr (kCompileW13Dgrad) {
            if constexpr (kBF16Mode) {
                // In phase-ordered mode these outputs may still contain the
                // forward gate values or reverse-dispatched grad-y in every
                // row that the active activation tiles did not visit. Clear
                // per-expert block padding and the unused capacity tail only
                // after all active gate reads have completed.
                uint32_t padding_pool_block_offset = 0;
                #pragma unroll
                for (uint32_t expert_idx = 0;
                     expert_idx < kNumExperts; ++expert_idx) {
                    const uint32_t num_tokens =
                        static_cast<uint32_t>(
                            __ldg(
                                expert_counts +
                                expert_idx));
                    const uint32_t num_blocks =
                        math::ceil_div(
                            num_tokens, BLOCK_M);
                    const uint32_t num_padded_tokens =
                        num_blocks * BLOCK_M;
                    const uint32_t padding_rows =
                        num_padded_tokens - num_tokens;
                    for (uint64_t linear =
                             static_cast<uint64_t>(
                                 blockIdx.x) *
                                 kNumThreads +
                             threadIdx.x;
                         linear <
                             static_cast<uint64_t>(
                                 padding_rows) *
                                 (2 *
                                  kIntermediateHidden);
                         linear +=
                             static_cast<uint64_t>(
                                 kNumSMs) *
                                 kNumThreads) {
                        const uint32_t row =
                            linear /
                            (2 * kIntermediateHidden);
                        const uint32_t col =
                            linear -
                            static_cast<uint64_t>(row) *
                                (2 *
                                 kIntermediateHidden);
                        const uint32_t pool_row =
                            padding_pool_block_offset *
                                BLOCK_M +
                            num_tokens + row;
                        grad_gate_up_output[
                            static_cast<uint64_t>(
                                pool_row) *
                                (2 *
                                 kIntermediateHidden) +
                            col] =
                            cd_dtype_t(0.0f);
                    }
                    for (uint64_t linear =
                             static_cast<uint64_t>(
                                 blockIdx.x) *
                                 kNumThreads +
                             threadIdx.x;
                         linear <
                             static_cast<uint64_t>(
                                 padding_rows) *
                                 kIntermediateHidden;
                         linear +=
                             static_cast<uint64_t>(
                                 kNumSMs) *
                                 kNumThreads) {
                        const uint32_t row =
                            linear /
                            kIntermediateHidden;
                        const uint32_t col =
                            linear -
                            static_cast<uint64_t>(row) *
                                kIntermediateHidden;
                        const uint32_t pool_row =
                            padding_pool_block_offset *
                                BLOCK_M +
                            num_tokens + row;
                        h_weighted_output[
                            static_cast<uint64_t>(
                                pool_row) *
                                kIntermediateHidden +
                            col] =
                            cd_dtype_t(0.0f);
                    }
                    padding_pool_block_offset +=
                        num_blocks;
                }
                const uint32_t capacity_tail_start =
                    padding_pool_block_offset * BLOCK_M;
                const uint32_t capacity_tail_rows =
                    num_pool_rows - capacity_tail_start;
                for (uint64_t linear =
                         static_cast<uint64_t>(
                             blockIdx.x) *
                             kNumThreads +
                         threadIdx.x;
                     linear <
                         static_cast<uint64_t>(
                             capacity_tail_rows) *
                             (2 *
                              kIntermediateHidden);
                     linear +=
                         static_cast<uint64_t>(
                             kNumSMs) *
                             kNumThreads) {
                    grad_gate_up_output[
                        static_cast<uint64_t>(
                            capacity_tail_start) *
                            (2 *
                             kIntermediateHidden) +
                        linear] =
                        cd_dtype_t(0.0f);
                }
                for (uint64_t linear =
                         static_cast<uint64_t>(
                             blockIdx.x) *
                             kNumThreads +
                         threadIdx.x;
                     linear <
                         static_cast<uint64_t>(
                             capacity_tail_rows) *
                             kIntermediateHidden;
                     linear +=
                         static_cast<uint64_t>(
                             kNumSMs) *
                             kNumThreads) {
                    h_weighted_output[
                        static_cast<uint64_t>(
                            capacity_tail_start) *
                            kIntermediateHidden +
                        linear] =
                        cd_dtype_t(0.0f);
                }
                full_grid_phase_barrier(13);
            }
        }

        if constexpr (
            kComputeRouteGrad && !kInputsPrepared) {
                // The activation epilogue spans multiple N-tile CTAs. Reduce
                // each route term only after all tiles are visible so the
                // router gradient has a fixed FP32 summation order instead of
                // depending on cross-CTA atomic arrival order.
                constexpr uint32_t kRouteColumns =
                    kRouteWeightMode ==
                            RouteWeightMode::PostDown
                        ? kHidden
                        : kIntermediateHidden;
                // FireTitan's POST_DOWN path uses Triton's tl.sum with a
                // power-of-two BLOCK_H and BLOCK_H / 256 warps (clamped to
                // [4, 32]). For the production hidden sizes this gives 2, 4,
                // or 8 elements per thread. Preserve that exact logical
                // layout; changing the columns assigned to a lane changes the
                // FP32 reduction result.
                constexpr uint32_t kTritonRouteBlockH = [] {
                    uint32_t value = 1;
                    while (value < kRouteColumns && value < 8192)
                        value <<= 1;
                    return value;
                }();
                constexpr uint32_t kTritonRouteNumWarps = [] {
                    uint32_t value =
                        kTritonRouteBlockH / 256;
                    value = value < 4 ? 4 : value;
                    return value > 32 ? 32 : value;
                }();
                constexpr uint32_t kTritonRouteThreads =
                    kTritonRouteNumWarps * 32;
                constexpr uint32_t
                    kTritonRouteValuesPerThread =
                        kTritonRouteBlockH /
                        kTritonRouteThreads;
                DG_STATIC_ASSERT(
                    kTritonRouteValuesPerThread == 2 ||
                        kTritonRouteValuesPerThread == 4 ||
                        kTritonRouteValuesPerThread == 8,
                    "Unsupported Triton route reduction width");
                constexpr uint32_t kRouteInputPow2 = [] {
                    uint32_t value = 1;
                    const uint32_t vectorized_columns =
                        kRouteColumns / 4;
                    while (value < 512 &&
                           (value << 1) <=
                               vectorized_columns)
                        value <<= 1;
                    return value;
                }();
                auto* route_lane_sums =
                    reinterpret_cast<float*>(smem_gemm_base);
                auto* route_control =
                    reinterpret_cast<uint32_t*>(smem_gemm_base);
                if (threadIdx.x == 0) {
                    uint32_t total_route_rows = 0;
                    #pragma unroll
                    for (uint32_t expert_idx = 0;
                         expert_idx < kNumExperts;
                         ++expert_idx) {
                        total_route_rows +=
                            static_cast<uint32_t>(
                                __ldg(
                                    expert_counts +
                                    expert_idx));
                    }
                    route_control[0] =
                        total_route_rows;
                }
                __syncthreads();
                const uint32_t total_route_rows =
                    route_control[0];
                // route_lane_sums aliases route_control. Every warp must
                // read the row count before any warp overwrites the scratch.
                __syncthreads();
                const uint32_t route_output_pow2 =
                    total_route_rows > 0
                    ? 1u << (31 - __clz(
                                 total_route_rows))
                    : 1u;
                constexpr uint32_t
                    kInitialRouteGroupThreads =
                        cute::min(
                            kRouteInputPow2, 32u);
                const uint32_t route_block_height =
                    cute::min(
                        route_output_pow2,
                        512u /
                            kInitialRouteGroupThreads);
                const uint32_t route_group_threads =
                    cute::min(
                        kRouteInputPow2,
                        512u / route_block_height);
                // Barrier 0 is reserved for CTA-wide synchronization. Use
                // only IDs 1–15 for multi-warp groups, including when there
                // are 16 physical groups of 64 threads in the CTA.
                const uint32_t num_route_groups_per_cta =
                    route_group_threads > 32
                    ? cute::min(kNumThreads / route_group_threads, 15u)
                    : kNumThreads / route_group_threads;
                const uint32_t route_group_idx =
                    threadIdx.x / route_group_threads;
                const uint32_t route_group_lane_idx =
                    threadIdx.x &
                    (route_group_threads - 1);
                const uint32_t global_route_group =
                    blockIdx.x *
                        num_route_groups_per_cta +
                    route_group_idx;
                const uint32_t num_route_groups =
                    kNumSMs *
                    num_route_groups_per_cta;
                uint32_t cc_route_row = 0, cc_route_end = 0, cc_route_base = 0, cc_route_rows = 0;
                const auto cc_route_claim = [&]() -> uint32_t {
                    if (++cc_route_row < cc_route_end)
                        return cc_route_row;
                    uint32_t chunk = 0;
                    if (route_group_lane_idx == 0)
                        chunk = ptx::atomic_add(cc_counters + kCcRouteClaim, 1u);
                    if (route_group_threads > 32) {
                        if (route_group_lane_idx == 0)
                            cc_route_slot[route_group_idx] = chunk;
                        // Barrier 0 is CTA-wide; groups use IDs 1-15.
                        ptx::sync_aligned(route_group_threads, route_group_idx + 1);
                        chunk = cc_route_slot[route_group_idx];
                        ptx::sync_aligned(route_group_threads, route_group_idx + 1);
                    } else {
                        const uint32_t group_mask = route_group_threads == 32
                            ? 0xffffffffu
                            : ((1u << route_group_threads) - 1u) << (lane_idx & ~(route_group_threads - 1));
                        chunk = __shfl_sync(group_mask, chunk, lane_idx & ~(route_group_threads - 1));
                    }
                    cc_route_row = chunk * kCcRouteChunk;
                    cc_route_end = cc_route_row + kCcRouteChunk;
                    return cc_route_row;
                };
                if constexpr (kCommClaim) {
                    // Groups past the 15 barrier IDs take no rows.
                    if (route_group_idx < num_route_groups_per_cta) {
                        cc_route_row = 0xffffffffu;
                        cc_route_row = cc_route_claim();
                    }
                }
                uint32_t route_pool_block_offset = 0;
                uint32_t route_expert_base = 0;
                #pragma unroll
                for (uint32_t expert_idx = 0;
                     expert_idx < kNumExperts; ++expert_idx) {
                    const uint32_t num_tokens =
                        static_cast<uint32_t>(
                            __ldg(expert_counts + expert_idx));
                    const uint32_t route_start_idx = kCommClaim
                        ? (cc_route_row - cc_route_base)
                        : ((global_route_group + num_route_groups - (route_expert_base % num_route_groups)) %
                           num_route_groups);
                    for (uint32_t token_idx = route_start_idx;
                         route_group_idx < num_route_groups_per_cta &&
                             token_idx < num_tokens;
                         token_idx = kCommClaim ? cc_route_claim() - cc_route_base
                                                : token_idx + num_route_groups) {
                        const uint32_t pool_row =
                            route_pool_block_offset * BLOCK_M +
                            token_idx;
                        if constexpr (kCommClaim)
                            ++cc_route_rows;
                        float grad_route = 0.0f;
                        if constexpr (false) {
                            float grad_y[
                                kTritonRouteValuesPerThread];
                            float down[
                                kTritonRouteValuesPerThread];
                            #pragma unroll
                            for (uint32_t i = 0;
                                 i <
                                     kTritonRouteValuesPerThread;
                                 ++i) {
                                const uint32_t col =
                                    route_group_lane_idx +
                                    i * kTritonRouteThreads;
                                grad_y[i] =
                                    col < kHidden
                                    ? static_cast<float>(
                                          grad_y_unweighted_output[
                                              static_cast<uint64_t>(
                                                  pool_row) *
                                                  kHidden +
                                              col])
                                    : 0.0f;
                                down[i] =
                                    col < kHidden
                                    ? static_cast<float>(
                                          down_unweighted_output[
                                              static_cast<uint64_t>(
                                                  pool_row) *
                                                  kHidden +
                                              col])
                                    : 0.0f;
                            }

                            if constexpr (
                                kTritonRouteValuesPerThread ==
                                2) {
                                grad_route = __fmaf_rn(
                                    grad_y[0], down[0],
                                    __fmul_rn(
                                        grad_y[1], down[1]));
                            } else if constexpr (
                                kTritonRouteValuesPerThread ==
                                4) {
                                const float even =
                                    __fmaf_rn(
                                        grad_y[0], down[0],
                                        __fmul_rn(
                                            grad_y[2],
                                            down[2]));
                                const float odd =
                                    __fmaf_rn(
                                        grad_y[1], down[1],
                                        __fmul_rn(
                                            grad_y[3],
                                            down[3]));
                                grad_route =
                                    __fadd_rn(even, odd);
                            } else {
                                const float pair_02 =
                                    __fmaf_rn(
                                        grad_y[0], down[0],
                                        __fmul_rn(
                                            grad_y[2],
                                            down[2]));
                                const float pair_13 =
                                    __fmaf_rn(
                                        grad_y[1], down[1],
                                        __fmul_rn(
                                            grad_y[3],
                                            down[3]));
                                const float pair_46 =
                                    __fmaf_rn(
                                        grad_y[4], down[4],
                                        __fmul_rn(
                                            grad_y[6],
                                            down[6]));
                                const float pair_57 =
                                    __fmaf_rn(
                                        grad_y[5], down[5],
                                        __fmul_rn(
                                            grad_y[7],
                                            down[7]));
                                grad_route = __fadd_rn(
                                    __fadd_rn(
                                        pair_02, pair_46),
                                    __fadd_rn(
                                        pair_13, pair_57));
                            }

                            // Triton first performs a butterfly reduction
                            // within each physical warp.
                            #pragma unroll
                            for (uint32_t offset = 16;
                                 offset > 0;
                                 offset >>= 1) {
                                grad_route = __fadd_rn(
                                    grad_route,
                                    __shfl_xor_sync(
                                        0xffffffff,
                                        grad_route,
                                        offset));
                            }

                            const uint32_t warp_in_group =
                                route_group_lane_idx / 32;
                            const uint32_t lane_in_warp =
                                route_group_lane_idx & 31;
                            if (lane_in_warp == 0) {
                                route_lane_sums[
                                    route_group_idx *
                                        kTritonRouteNumWarps +
                                    warp_in_group] =
                                    grad_route;
                            }
                            ptx::sync_aligned(
                                kTritonRouteThreads,
                                route_group_idx + 1);

                            // Triton loads the power-of-two set of warp
                            // partials into the first warp and reduces it with
                            // the same butterfly tree.
                            if (warp_in_group == 0) {
                                grad_route =
                                    route_lane_sums[
                                        route_group_idx *
                                            kTritonRouteNumWarps +
                                        (lane_in_warp &
                                         (kTritonRouteNumWarps -
                                          1))];
                                #pragma unroll
                                for (uint32_t offset =
                                         kTritonRouteNumWarps /
                                         2;
                                     offset > 0;
                                     offset >>= 1) {
                                    grad_route = __fadd_rn(
                                        grad_route,
                                        __shfl_xor_sync(
                                            0xffffffff,
                                            grad_route,
                                            offset));
                                }
                            }
                        } else {
                            float lane_sums[4] = {
                                0.0f, 0.0f, 0.0f, 0.0f};
                            if constexpr (
                                kRouteWeightMode ==
                                RouteWeightMode::PostDown) {
                                for (uint32_t col_base =
                                         route_group_lane_idx *
                                         4;
                                     col_base < kHidden;
                                     col_base +=
                                         route_group_threads *
                                         4) {
                                    #pragma unroll
                                    for (uint32_t i = 0; i < 4;
                                         ++i) {
                                        const uint32_t col =
                                            col_base + i;
                                        const float grad_y =
                                            static_cast<float>(
                                                grad_y_unweighted_output[
                                                    static_cast<
                                                        uint64_t>(
                                                        pool_row) *
                                                        kHidden +
                                                    col]);
                                        const float down =
                                            static_cast<float>(
                                                down_unweighted_output[
                                                    static_cast<
                                                        uint64_t>(
                                                        pool_row) *
                                                        kHidden +
                                                    col]);
                                        lane_sums[i] =
                                            __fadd_rn(
                                                lane_sums[i],
                                                __fmul_rn(
                                                    grad_y,
                                                    down));
                                    }
                                }
                            } else if (kRegW2Fp4 && h_act_output == h_weighted_output) {
                                constexpr uint32_t kRoutePartials = kNumDgradBlockNs * 4;
                                const auto* rp = reinterpret_cast<const float*>(grad_h_output) +
                                    static_cast<uint64_t>(pool_row) * kRoutePartials;
                                for (uint32_t s = route_group_lane_idx; s < kRoutePartials; s += route_group_threads) {
                                    lane_sums[0] = __fadd_rn(lane_sums[0], rp[s]);
                                }
                            } else {
                                for (uint32_t col_base =
                                         route_group_lane_idx *
                                         4;
                                     col_base <
                                         kIntermediateHidden;
                                     col_base +=
                                         route_group_threads *
                                         4) {
                                    const uint64_t base_off =
                                        static_cast<uint64_t>(pool_row) * kIntermediateHidden + col_base;
                                    const uint2 gh_v = *reinterpret_cast<const uint2*>(grad_h_output + base_off);
                                    const uint2 ha_v = *reinterpret_cast<const uint2*>(h_act_output + base_off);
                                    const auto* gh4 = reinterpret_cast<const cd_dtype_t*>(&gh_v);
                                    const auto* ha4 = reinterpret_cast<const cd_dtype_t*>(&ha_v);
                                    #pragma unroll
                                    for (uint32_t i = 0; i < 4; ++i) {
                                        lane_sums[i] = __fadd_rn(
                                            lane_sums[i],
                                            __fmul_rn(static_cast<float>(gh4[i]), static_cast<float>(ha4[i])));
                                    }
                                }
                            }
                            grad_route = __fadd_rn(
                                __fadd_rn(
                                    lane_sums[0],
                                    lane_sums[1]),
                                lane_sums[2]);
                            grad_route = __fadd_rn(
                                grad_route, lane_sums[3]);

                            route_lane_sums[threadIdx.x] =
                                grad_route;
                            if (route_group_threads > 32) {
                                for (uint32_t offset =
                                         route_group_threads /
                                         2;
                                     offset >= 32;
                                     offset >>= 1) {
                                    ptx::sync_aligned(
                                        route_group_threads,
                                        route_group_idx + 1);
                                    if (route_group_lane_idx <
                                        offset) {
                                        grad_route =
                                            __fadd_rn(
                                                grad_route,
                                                route_lane_sums[
                                                    threadIdx.x +
                                                    offset]);
                                        route_lane_sums[
                                            threadIdx.x] =
                                            grad_route;
                                    }
                                }
                            }
                            if (route_group_lane_idx < 32) {
                                #pragma unroll
                                for (uint32_t offset = 16;
                                     offset > 0;
                                     offset >>= 1) {
                                    grad_route =
                                        __fadd_rn(
                                            grad_route,
                                            __shfl_down_sync(
                                                0xffffffff,
                                                grad_route,
                                                offset));
                                }
                            }
                        }
                        if (route_group_lane_idx == 0) {
                            grad_route_output[pool_row] =
                                grad_route;
                            if (backward_grad_route != nullptr) {
                                const auto metadata =
                                    token_src_metadata[pool_row];
                                auto* remote_grad_route =
                                    backward_sym_buffer.map(
                                        backward_grad_route +
                                            static_cast<uint64_t>(
                                                metadata.token_idx) *
                                                num_topk +
                                            metadata.topk_idx,
                                        metadata.rank_idx);
                                *remote_grad_route = grad_route;
                            }
                        }
                        if (route_group_threads > 32) {
                            ptx::sync_aligned(
                                route_group_threads,
                                route_group_idx + 1);
                        } else {
                            __syncwarp();
                        }
                    }
                    route_expert_base += num_tokens;
                    route_pool_block_offset +=
                        math::ceil_div(num_tokens, BLOCK_M);
                    cc_route_base += num_tokens;
                }
                if constexpr (kCommClaim) {
                    // Lane 0 of the group issued every local and remote route store.
                    if (route_group_lane_idx == 0 && cc_route_rows > 0) {
                        __threadfence_system();
                        ptx::red_add_rel(cc_counters + kCcRouteDone, cc_route_rows);
                    }
                }
        }
        if constexpr (
            kCompileW13Dgrad &&
            kBF16Mode &&
            kRouteWeightMode == RouteWeightMode::PreDown &&
            !kInputsPrepared) {
                if (h_act_output == h_weighted_output) {
                    // Every route reduction must consume unweighted h before
                    // the shared storage becomes the W2-wgrad input.
                    full_grid_phase_barrier(14);
                    uint32_t pool_block_offset = 0;
                    #pragma unroll
                    for (uint32_t expert_idx = 0;
                         expert_idx < kNumExperts; ++expert_idx) {
                        const uint32_t num_tokens =
                            static_cast<uint32_t>(
                                __ldg(
                                    expert_counts +
                                    expert_idx));
                        for (uint64_t linear =
                                 static_cast<uint64_t>(
                                     blockIdx.x) *
                                     kNumThreads +
                                 threadIdx.x;
                             linear <
                                 static_cast<uint64_t>(
                                     num_tokens) *
                                     kIntermediateHidden;
                             linear +=
                                 static_cast<uint64_t>(
                                     kNumSMs) *
                                 kNumThreads) {
                            const uint32_t token_idx =
                                linear /
                                kIntermediateHidden;
                            const uint32_t col =
                                linear -
                                static_cast<uint64_t>(
                                    token_idx) *
                                    kIntermediateHidden;
                            const uint32_t pool_row =
                                pool_block_offset * BLOCK_M +
                                token_idx;
                            const uint64_t offset =
                                static_cast<uint64_t>(
                                    pool_row) *
                                    kIntermediateHidden +
                                col;
                            h_weighted_output[offset] =
                                cd_dtype_t(
                                    static_cast<float>(
                                        h_act_output[offset]) *
                                    route_weights_fp32[
                                        pool_row]);
                        }
                        pool_block_offset +=
                            math::ceil_div(
                                num_tokens, BLOCK_M);
                    }
                }
        }

        // All W2/SiTU writers and all peers' source-dY reads have retired.
        // Publish partial-block padding before either W13 or factor VJPs run.

        if constexpr (kClearWgradPadding && kSplitPhase == 1)
            clear_wgrad_padding_rows(blockIdx.x, kNumSMs);
      }  // W2 / SiTU / factor-input publication phase

        if constexpr (kCompileW13Dgrad && kSplitPhase != 1) {
            // Phase 3: dequantize canonical [W1; W3] once per launch, then
            // consume it as the transposed BF16 operand for W13 dgrad.  This
            // phase starts only after L2 dgrad/SwiGLU has drained both TMEM
            // accumulator stages, so the same 512-column allocation is reused.

            const uint32_t w13_launch_epoch =
                launch_epoch ^ 0x80000000u;

            const auto for_each_w13_dgrad_block =
                [&](const auto& func) {
                    if constexpr (kCommClaim) {
                        cc_ring_consume(func);
                        return;
                    }
                    uint32_t next_assigned_block =
                        blockIdx.x;
                    uint32_t global_block = 0;
                    uint32_t pool_block_offset = 0;
                    #pragma unroll
                    for (uint32_t expert_idx = 0;
                         expert_idx < kNumExperts;
                         ++expert_idx) {
                        const uint32_t num_tokens =
                            static_cast<uint32_t>(
                                __ldg(
                                    expert_counts +
                                    expert_idx));
                        const uint32_t num_m_blocks =
                            math::ceil_div(
                                num_tokens, UMMA_N);
                        const uint32_t expert_blocks =
                            num_m_blocks *
                            kNumW13DgradBlockNs;
                        const uint32_t expert_end =
                            global_block +
                            expert_blocks;

                        while (next_assigned_block <
                               global_block)
                            next_assigned_block +=
                                kNumSMs;
                        while (next_assigned_block <
                               expert_end) {
                            const uint32_t local_block =
                                next_assigned_block -
                                global_block;
                            const uint32_t m_block_idx = local_block / kNumW13DgradBlockNs;
                            const uint32_t n_block_idx = local_block - m_block_idx * kNumW13DgradBlockNs;
                            const uint32_t valid_m =
                                cute::min(
                                    num_tokens -
                                        m_block_idx *
                                            UMMA_N,
                                    UMMA_N);
                            func(
                                expert_idx,
                                pool_block_offset,
                                m_block_idx,
                                n_block_idx,
                                valid_m);
                            next_assigned_block +=
                                kNumSMs;
                        }
                        global_block = expert_end;
                        pool_block_offset +=
                            math::ceil_div(num_tokens, BLOCK_M);
                    }
                };

            trace_begin(15);
            comm::cluster_sync_with_relaxed_arrive();
            trace_end(15);
            if (warp_idx == 0 &&
                cute::elect_one_sync()) {
                #pragma unroll
                for (uint32_t i = 0;
                     i < kNumStages; ++i) {
                    full_barriers[i]->init(4);
                    empty_barriers[i]->init(1);
                }
                #pragma unroll
                for (uint32_t i = 0;
                     i < kNumEpilogueStages; ++i) {
                    tmem_full_barriers[i]->init(1);
                    tmem_empty_barriers[i]->init(
                        2 *
                        kNumDgradEpilogueThreads);
                }
                cc_init_ring(kCcDgradRingWarps);
                cutlass::arch::fence_barrier_init();
            }
            trace_begin(16);
            comm::cluster_sync_with_relaxed_arrive();
            trace_end(16);
            trace_begin(21);

            stage_idx = 0;
            phase = 0;
            cc_ring_stage = 0, cc_ring_phase = 0, cc_ring_tiles = 0;
            if (warp_idx == 0) {
                for_each_w13_dgrad_block(
                    [&](const uint32_t&,
                        const uint32_t&
                            pool_block_offset,
                        const uint32_t&
                            m_block_idx,
                        const uint32_t&,
                        const uint32_t& valid_m) {
                        const uint32_t pool_row_begin =
                            pool_block_offset * BLOCK_M +
                            m_block_idx * UMMA_N;
                        #pragma unroll
                        for (uint32_t split_idx = 0;
                             split_idx <
                                 kNumW13DgradSplits;
                             ++split_idx) {
                            #pragma unroll 1
                            for (uint32_t k_block_idx = 0;
                                 k_block_idx <
                                     (2 *
                                      kIntermediateHidden) /
                                         (DGRAD_BLOCK_K *
                                          kNumW13DgradSplits);
                                 advance_pipeline(
                                     k_block_idx)) {
                                empty_barriers[stage_idx]
                                    ->wait(phase ^ 1);
                                uint32_t m_idx = pool_row_begin;
                                if (!is_leader_cta)
                                    m_idx +=
                                        math::align(
                                            valid_m, 16u) /
                                        2;
                                if (cute::elect_one_sync()) {
                                    tma::copy<
                                        DGRAD_BLOCK_K,
                                        LOAD_BLOCK_M,
                                        DGRAD_BLOCK_K *
                                            sizeof(
                                                cd_dtype_t),
                                        cd_dtype_t>(
                                        &tensor_map_grad_gate_up,
                                        full_barriers[
                                            stage_idx],
                                        smem_dgrad_a[
                                            stage_idx],
                                        split_idx *
                                                ((2 *
                                                  kIntermediateHidden) /
                                                 kNumW13DgradSplits) +
                                            k_block_idx *
                                                DGRAD_BLOCK_K,
                                        m_idx, 2);
                                    if (is_leader_cta) {
                                        full_barriers[
                                            stage_idx]
                                            ->arrive_and_expect_tx(
                                                SMEM_A_SIZE_PER_STAGE *
                                                2);
                                    } else {
                                        full_barriers[
                                            stage_idx]
                                            ->arrive(0u);
                                    }
                                }
                                __syncwarp();
                            }
                        }
                    });
            } else if (warp_idx == 1) {
                for_each_w13_dgrad_block(
                    [&](const uint32_t& expert_idx,
                        const uint32_t&,
                        const uint32_t&,
                        const uint32_t&
                            n_block_idx,
                        const uint32_t&) {
                        // One acquire per K tile, spread over the lanes, before the TMA loop.
                        if constexpr (kCommClaim || !kBF16Mode) {
                            if (!cc_skip_dequant) {
                            constexpr uint32_t kNumW13K = (2 * kIntermediateHidden) / DGRAD_BLOCK_K;
                            for (uint32_t k = lane_idx; k < kNumW13K; k += 32) {
                                const uint32_t weight_tile_idx =
                                    (expert_idx * kNumW13K + k) * kNumW13DgradBlockNs + n_block_idx;
                                comm::wait_until([&]() {
                                    return ptx::ld_acq(weight_tile_states + kNumW2WeightTileStates +
                                                       weight_tile_idx) == w13_launch_epoch;
                                }, [&]() {
                                    printf("DeepGEMM backward W13 tile timeout: rank=%d, tile=%u%c",
                                           backward_sym_buffer.rank_idx, weight_tile_idx, 10);
                                });
                            }
                            }
                            __syncwarp();
                            asm volatile("fence.proxy.async.global;" ::: "memory");
                        }
                        #pragma unroll
                        for (uint32_t split_idx = 0;
                             split_idx <
                                 kNumW13DgradSplits;
                             ++split_idx) {
                            #pragma unroll 1
                            for (uint32_t k_block_idx = 0;
                                 k_block_idx <
                                     (2 *
                                      kIntermediateHidden) /
                                         (DGRAD_BLOCK_K *
                                          kNumW13DgradSplits);
                                 advance_pipeline(
                                     k_block_idx)) {
                                const uint32_t
                                    global_k_block_idx =
                                        split_idx *
                                            ((2 *
                                              kIntermediateHidden) /
                                             (DGRAD_BLOCK_K *
                                              kNumW13DgradSplits)) +
                                        k_block_idx;
                                const uint32_t
                                    weight_tile_idx =
                                        (expert_idx *
                                             ((2 *
                                               kIntermediateHidden) /
                                              DGRAD_BLOCK_K) +
                                         global_k_block_idx) *
                                            kNumW13DgradBlockNs +
                                        n_block_idx;
                                empty_barriers[stage_idx]
                                    ->wait(phase ^ 1);
                                if (cute::elect_one_sync()) {
                                    tma::copy<
                                        LOAD_BLOCK_N,
                                        DGRAD_BLOCK_K,
                                        DGRAD_BLOCK_K *
                                            sizeof(
                                                dgrad_b_dtype_t),
                                        dgrad_b_dtype_t>(
                                        // Each dgrad K tile is wholly gate or up.
                                        // Preserve accumulation order; only its source changes.
                                        kSeparateW13 && global_k_block_idx * DGRAD_BLOCK_K >= kIntermediateHidden
                                            ? &tensor_map_w13_weights : &tensor_map_w13_dequant,
                                        full_barriers[
                                            stage_idx],
                                        smem_dgrad_b[
                                            stage_idx],
                                        n_block_idx *
                                            BLOCK_N,
                                        kSeparateW13
                                            ? expert_idx * kIntermediateHidden +
                                                  (global_k_block_idx * DGRAD_BLOCK_K) % kIntermediateHidden
                                            : expert_idx * (2 * kIntermediateHidden) +
                                                  global_k_block_idx * DGRAD_BLOCK_K,
                                        2);
                                    if (is_leader_cta) {
                                        full_barriers[
                                            stage_idx]
                                            ->arrive_and_expect_tx(
                                                SMEM_B_SIZE_PER_STAGE *
                                                2);
                                    } else {
                                        full_barriers[
                                            stage_idx]
                                            ->arrive(0u);
                                    }
                                }
                                __syncwarp();
                            }
                        }
                    });
            } else if (warp_idx == 2) {
                if (is_leader_cta) {
                    auto instr_desc =
                        cute::UMMA::make_instr_desc<
                            dgrad_b_dtype_t,
                            cd_dtype_t, float,
                            UMMA_M, UMMA_N,
                            cute::UMMA::Major::MN,
                            cute::UMMA::Major::K>();
                    auto a_desc =
                        mma::sm100::make_umma_desc<
                            cute::UMMA::Major::K,
                            LOAD_BLOCK_M,
                            DGRAD_BLOCK_K,
                            DGRAD_BLOCK_K *
                                sizeof(cd_dtype_t)>(
                            smem_dgrad_a[0], 0, 0);
                    auto b_desc =
                        mma::sm100::make_umma_desc<
                            cute::UMMA::Major::MN,
                            LOAD_BLOCK_N,
                            DGRAD_BLOCK_K,
                            DGRAD_BLOCK_K *
                                sizeof(
                                    dgrad_b_dtype_t)>(
                            smem_dgrad_b[0], 0, 0);
                    const uint32_t a_desc_lo =
                        lane_idx < kNumStages
                        ? a_desc.lo +
                              lane_idx *
                                  SMEM_A_SIZE_PER_STAGE /
                                  16
                        : 0;
                    const uint32_t b_desc_lo =
                        lane_idx < kNumStages
                        ? b_desc.lo +
                              lane_idx *
                                  SMEM_B_SIZE_PER_STAGE /
                                  16
                        : 0;
                    uint32_t current_iter = 0;

                    for_each_w13_dgrad_block(
                        [&](const uint32_t&,
                            const uint32_t&,
                            const uint32_t&,
                            const uint32_t&,
                            const uint32_t&
                                valid_m) {
                            mma::sm100::
                                update_instr_desc_with_umma_n(
                                    instr_desc,
                                    math::align(
                                        valid_m, 16u));
                            const auto
                                runtime_instr_desc =
                                    cute::UMMA::
                                        make_runtime_instr_desc(
                                            instr_desc);
                            #pragma unroll
                            for (uint32_t split_idx = 0;
                                 split_idx <
                                     kNumW13DgradSplits;
                                 ++split_idx) {
                                const uint32_t accum_stage =
                                    current_iter %
                                    kNumEpilogueStages;
                                const uint32_t accum_phase =
                                    (current_iter++ /
                                     kNumEpilogueStages) &
                                    1;
                                tmem_empty_barriers[
                                    accum_stage]
                                    ->wait(
                                        accum_phase ^ 1);
                                ptx::tcgen05_after_thread_sync();

                                #pragma unroll 1
                                for (uint32_t
                                         k_block_idx = 0;
                                     k_block_idx <
                                         (2 *
                                          kIntermediateHidden) /
                                             (DGRAD_BLOCK_K *
                                              kNumW13DgradSplits);
                                     advance_pipeline(
                                         k_block_idx)) {
                                    full_barriers[
                                        stage_idx]
                                        ->wait(phase);
                                    ptx::tcgen05_after_thread_sync();
                                    const uint32_t
                                        a_desc_base =
                                            ptx::exchange(
                                                a_desc_lo,
                                                stage_idx);
                                    const uint32_t
                                        b_desc_base =
                                            ptx::exchange(
                                                b_desc_lo,
                                                stage_idx);
                                    if (cute::elect_one_sync()) {
                                        #pragma unroll
                                        for (uint32_t k = 0;
                                             k <
                                                 DGRAD_BLOCK_K /
                                                     DGRAD_UMMA_K;
                                             ++k) {
                                            a_desc.lo =
                                                mma::sm100::
                                                    advance_umma_desc_lo<
                                                        cute::UMMA::Major::K,
                                                        LOAD_BLOCK_M,
                                                        DGRAD_BLOCK_K *
                                                            sizeof(
                                                                cd_dtype_t),
                                                        cd_dtype_t>(
                                                        a_desc_base,
                                                        0,
                                                        k *
                                                            DGRAD_UMMA_K);
                                            b_desc.lo =
                                                mma::sm100::
                                                    advance_umma_desc_lo<
                                                        cute::UMMA::Major::MN,
                                                        LOAD_BLOCK_N,
                                                        DGRAD_BLOCK_K *
                                                            sizeof(
                                                                dgrad_b_dtype_t),
                                                        dgrad_b_dtype_t>(
                                                        b_desc_base,
                                                        0,
                                                        k *
                                                            DGRAD_UMMA_K);
                                            ptx::
                                                SM100_MMA_F16BF16_2x1SM_SS::
                                                    fma(
                                                        b_desc,
                                                        a_desc,
                                                        accum_stage *
                                                            UMMA_N,
                                                        k_block_idx >
                                                                0 ||
                                                            k > 0,
                                                        runtime_instr_desc);
                                        }
                                    }
                                    __syncwarp();
                                    constexpr uint16_t
                                        kCTAMask = 0x3;
                                    cutlass::arch::
                                        umma_arrive_multicast_2x1SM(
                                            reinterpret_cast<
                                                uint64_t*>(
                                                empty_barriers[
                                                    stage_idx]),
                                            kCTAMask);
                                    if (k_block_idx ==
                                        (2 *
                                         kIntermediateHidden) /
                                                (DGRAD_BLOCK_K *
                                                 kNumW13DgradSplits) -
                                            1) {
                                        cutlass::arch::
                                            umma_arrive_multicast_2x1SM(
                                                reinterpret_cast<
                                                    uint64_t*>(
                                                    tmem_full_barriers[
                                                        accum_stage]),
                                                kCTAMask);
                                    }
                                    __syncwarp();
                                }
                            }
                        });
                    if (current_iter > 0) {
                        const uint32_t last =
                            current_iter - 1;
                        tmem_empty_barriers[
                            last %
                            kNumEpilogueStages]
                            ->wait(
                                (last /
                                 kNumEpilogueStages) &
                                1);
                    }
                }
            } else if (warp_idx == 3) {
                if constexpr (kCommClaim) {
                    if (is_leader_cta)
                        cc_ring_produce(cc_counters + kCcW13Claim, kNumW13DgradBlockNs, UMMA_N);
                }
            } else if (warp_idx >= 4) {
                const uint32_t epilogue_warp_idx =
                    warp_idx - 4;
                const uint32_t epilogue_thread_idx =
                    epilogue_warp_idx * 32 +
                    lane_idx;
                uint32_t current_iter = 0;

                for_each_w13_dgrad_block(
                    [&](const uint32_t&,
                        const uint32_t&
                            pool_block_offset,
                        const uint32_t&
                            m_block_idx,
                        const uint32_t&
                            n_block_idx,
                        const uint32_t& valid_m) {
                        const uint32_t accum_stage =
                            current_iter %
                            kNumEpilogueStages;
                        const uint32_t accum_phase =
                            (current_iter /
                             kNumEpilogueStages) &
                            1;
                        current_iter +=
                            kNumW13DgradSplits;
                        tmem_full_barriers[accum_stage]->wait(
                            accum_phase);
                        if constexpr (kBF16Mode)
                            tmem_full_barriers[
                                accum_stage ^ 1]
                                ->wait(accum_phase);
                        ptx::tcgen05_after_thread_sync();
                        const uint32_t effective_m =
                            math::align(valid_m, 16u);


                        if constexpr (kRegisterW13Epilogue) {
                            // Each warpgroup reads its own row slices. TMEM lane
                            // ownership depends on the warp within its group.
                            constexpr uint32_t kGroups =
                                kNumDgradEpilogueThreads / 128;
                            const uint32_t group = epilogue_warp_idx / 4;
                            const uint32_t warp = epilogue_warp_idx % 4;
                            for (uint32_t s = group;
                                 s < effective_m / STORE_BLOCK_M;
                                 s += kGroups) {
                                #pragma unroll
                                for (uint32_t i = 0; i < STORE_BLOCK_M / 8; ++i) {
                                    const uint32_t addr = accum_stage * UMMA_N +
                                        s * STORE_BLOCK_M + i * 8;
                                    const uint32_t other = (accum_stage ^ 1) * UMMA_N +
                                        s * STORE_BLOCK_M + i * 8;
                                    uint32_t w1[8], w3[8];
                                    cute::SM100_TMEM_LOAD_16dp256b1x::copy(
                                        addr, w1[0], w1[1], w1[2], w1[3]);
                                    cute::SM100_TMEM_LOAD_16dp256b1x::copy(
                                        addr | 0x00100000, w1[4], w1[5], w1[6], w1[7]);
                                    cute::SM100_TMEM_LOAD_16dp256b1x::copy(
                                        other, w3[0], w3[1], w3[2], w3[3]);
                                    cute::SM100_TMEM_LOAD_16dp256b1x::copy(
                                        other | 0x00100000, w3[4], w3[5], w3[6], w3[7]);
                                    cutlass::arch::fence_view_async_tmem_load();
                                    const uint32_t local_m = s * STORE_BLOCK_M +
                                        i * 8 + 2 * (lane_idx % 4) + (lane_idx / 4) % 2;
                                    const uint32_t out_col = n_block_idx * BLOCK_N +
                                        warp * 32 + (lane_idx / 8) * 2;
                                    uint32_t* pool_dst = nullptr;
                                    uint32_t* remote_dst = nullptr;
                                    if (local_m < valid_m) {
                                        const uint32_t pool_row =
                                            pool_block_offset * BLOCK_M + m_block_idx * UMMA_N + local_m;
                                        if constexpr (kWriteGradXPool) {
                                            pool_dst = reinterpret_cast<uint32_t*>(
                                                grad_x_pool_output +
                                                static_cast<uint64_t>(pool_row) * kHidden + out_col);
                                        }
                                        if constexpr (kDirectRemoteGradX) {
                                            const auto metadata = token_src_metadata[pool_row];
                                            auto* dst = const_cast<cd_dtype_t*>(backward_grad_y) +
                                                ((static_cast<uint64_t>(metadata.topk_idx) *
                                                  backward_workspace.num_max_tokens_per_rank +
                                                  metadata.token_idx) * kHidden + out_col);
                                            remote_dst = reinterpret_cast<uint32_t*>(
                                                backward_sym_buffer.map(dst, metadata.rank_idx));
                                        }
                                    }
                                    #pragma unroll
                                    for (uint32_t r = 0; r < 4; ++r) {
                                        // Preserve the parent's separate BF16 rounding,
                                        // followed by a rounded BF16 addition.
                                        const uint32_t a = math::cast_into_bf16_and_pack(
                                            w1[2 * r], w1[2 * r + 1]);
                                        const uint32_t b = math::cast_into_bf16_and_pack(
                                            w3[2 * r], w3[2 * r + 1]);
                                        const auto sum = __hadd2_rn(
                                            *reinterpret_cast<const nv_bfloat162*>(&a),
                                            *reinterpret_cast<const nv_bfloat162*>(&b));
                                        const uint32_t value =
                                            *reinterpret_cast<const uint32_t*>(&sum);
                                        // All lanes shuffle before the tail-store predicate.
                                        const uint32_t peer = __shfl_xor_sync(0xffffffffu, value, 4);
                                        const uint32_t packed = (lane_idx & 4)
                                            ? __byte_perm(peer, value, 0x7632)
                                            : __byte_perm(value, peer, 0x5410);
                                        if (local_m < valid_m) {
                                            if constexpr (kWriteGradXPool)
                                                pool_dst[r * 4] = packed;
                                            if constexpr (kDirectRemoteGradX)
                                                remote_dst[r * 4] = packed;
                                        }
                                    }
                                }
                            }
                        } else {
                        for (uint32_t s = 0;
                             s <
                                 effective_m /
                                     STORE_BLOCK_M;
                             ++s) {
                            cutlass::arch::
                                NamedBarrier::sync(
                                    kNumDgradEpilogueThreads,
                                    0);
                            // The four proven loader warps own the 4 KiB
                            // TMEM-to-shared mapping. Extra dgrad epilogue
                            // warps participate only in the global scatter.
                            if (epilogue_warp_idx <
                                kNumEpilogueThreads /
                                    32) {
                                #pragma unroll
                                for (uint32_t i = 0;
                                     i <
                                         STORE_BLOCK_M /
                                             8;
                                     ++i) {
                                    const uint32_t tmem_addr =
                                        accum_stage * UMMA_N +
                                        s * STORE_BLOCK_M +
                                        i * 8;
                                    uint32_t w1_values[8];
                                    uint32_t w3_values[8];
                                    cute::
                                        SM100_TMEM_LOAD_16dp256b1x::
                                            copy(
                                                tmem_addr,
                                                w1_values[0],
                                                w1_values[1],
                                                w1_values[2],
                                                w1_values[3]);
                                    cute::
                                        SM100_TMEM_LOAD_16dp256b1x::
                                            copy(
                                                tmem_addr |
                                                    0x00100000,
                                                w1_values[4],
                                                w1_values[5],
                                                w1_values[6],
                                                w1_values[7]);
                                    if constexpr (kBF16Mode) {
                                        const uint32_t
                                            w3_tmem_addr =
                                                (accum_stage ^
                                                 1) *
                                                    UMMA_N +
                                                s *
                                                    STORE_BLOCK_M +
                                                i * 8;
                                        cute::
                                            SM100_TMEM_LOAD_16dp256b1x::
                                                copy(
                                                    w3_tmem_addr,
                                                    w3_values[0],
                                                    w3_values[1],
                                                    w3_values[2],
                                                    w3_values[3]);
                                        cute::
                                            SM100_TMEM_LOAD_16dp256b1x::
                                                copy(
                                                    w3_tmem_addr |
                                                        0x00100000,
                                                    w3_values[4],
                                                    w3_values[5],
                                                    w3_values[6],
                                                    w3_values[7]);
                                    }
                                    cutlass::arch::
                                        fence_view_async_tmem_load();

                                    constexpr uint32_t
                                        kBankBytes = 16;
                                    const uint32_t
                                        outer_atom =
                                            (epilogue_warp_idx /
                                             2) *
                                            STORE_BLOCK_M *
                                            128;
                                    const uint32_t
                                        inner_atom =
                                            i * 8 * 128;
                                    const uint32_t row =
                                        lane_idx % 8;
                                    const uint32_t col =
                                        (epilogue_warp_idx %
                                         2) *
                                            4 +
                                        lane_idx / 8;
                                    auto* smem_ptr =
                                        reinterpret_cast<
                                            uint8_t*>(
                                            smem_cd[0]) +
                                        outer_atom +
                                        inner_atom +
                                        row *
                                            (kBankBytes *
                                             8) +
                                        (col ^ row) *
                                            kBankBytes;
                                    const auto add_bf16_pair =
                                        [](uint32_t a,
                                           uint32_t b,
                                           uint32_t c,
                                           uint32_t d) {
                                            const uint32_t
                                                w1_packed =
                                                    math::
                                                        cast_into_bf16_and_pack(
                                                            a,
                                                            b);
                                            const uint32_t
                                                w3_packed =
                                                    math::
                                                        cast_into_bf16_and_pack(
                                                            c,
                                                            d);
                                            const auto w1 =
                                                *reinterpret_cast<
                                                    const nv_bfloat162*>(
                                                    &w1_packed);
                                            const auto w3 =
                                                *reinterpret_cast<
                                                    const nv_bfloat162*>(
                                                    &w3_packed);
                                            const auto sum =
                                                __hadd2_rn(
                                                    w1, w3);
                                            return *reinterpret_cast<
                                                const uint32_t*>(
                                                &sum);
                                        };
                                    if constexpr (kBF16Mode) {
                                        ptx::
                                            SM90_U32x4_STSM_T<int>::
                                                copy(
                                                    add_bf16_pair(
                                                        w1_values[0],
                                                        w1_values[1],
                                                        w3_values[0],
                                                        w3_values[1]),
                                                    add_bf16_pair(
                                                        w1_values[2],
                                                        w1_values[3],
                                                        w3_values[2],
                                                        w3_values[3]),
                                                    add_bf16_pair(
                                                        w1_values[4],
                                                        w1_values[5],
                                                        w3_values[4],
                                                        w3_values[5]),
                                                    add_bf16_pair(
                                                        w1_values[6],
                                                        w1_values[7],
                                                        w3_values[6],
                                                        w3_values[7]),
                                                    smem_ptr);
                                    } else {
                                        ptx::
                                            SM90_U32x4_STSM_T<int>::
                                                copy(
                                                    math::
                                                        cast_into_bf16_and_pack(
                                                            w1_values[0],
                                                            w1_values[1]),
                                                    math::
                                                        cast_into_bf16_and_pack(
                                                            w1_values[2],
                                                            w1_values[3]),
                                                    math::
                                                        cast_into_bf16_and_pack(
                                                            w1_values[4],
                                                            w1_values[5]),
                                                    math::
                                                        cast_into_bf16_and_pack(
                                                            w1_values[6],
                                                            w1_values[7]),
                                                    smem_ptr);
                                    }
                                }
                            }
                            cutlass::arch::
                                NamedBarrier::sync(
                                    kNumDgradEpilogueThreads,
                                    0);

                            if constexpr (
                                kWideGradXStore) {
                                DG_STATIC_ASSERT(
                                    BLOCK_N % 8 == 0,
                                    "Wide grad-x stores require eight-column alignment");
                                DG_STATIC_ASSERT(
                                    kHidden % 8 == 0,
                                    "Wide grad-x stores require aligned output rows");
                                #pragma unroll
                                for (uint32_t linear =
                                         epilogue_thread_idx;
                                     linear <
                                         STORE_BLOCK_M *
                                             (BLOCK_N / 8);
                                     linear +=
                                         kNumDgradEpilogueThreads) {
                                    const uint32_t row =
                                        linear /
                                        (BLOCK_N / 8);
                                    const uint32_t n =
                                        (linear -
                                         row *
                                             (BLOCK_N / 8)) *
                                        8;
                                    const uint32_t local_m =
                                        s * STORE_BLOCK_M +
                                        row;
                                    if (local_m >= valid_m)
                                        continue;
                                    const uint32_t n_atom =
                                        n / 64;
                                    const uint32_t
                                        n_in_atom =
                                            n -
                                            n_atom * 64;
                                    const uint32_t
                                        row_in_atom =
                                            row & 7;
                                    const uint32_t
                                        smem_byte_offset =
                                            n_atom *
                                                STORE_BLOCK_M *
                                                128 +
                                            (row >> 3) *
                                                8 * 128 +
                                            row_in_atom * 128 +
                                            ((n_in_atom >> 3) ^
                                             row_in_atom) *
                                                16;
                                    const auto packed =
                                        *reinterpret_cast<
                                            const uint4*>(
                                            reinterpret_cast<
                                                const uint8_t*>(
                                                smem_cd[0]) +
                                            smem_byte_offset);
                                    const uint32_t pool_row =
                                        pool_block_offset * BLOCK_M +
                                        m_block_idx * UMMA_N + local_m;
                                    const uint32_t out_col =
                                        n_block_idx *
                                            BLOCK_N +
                                        n;
                                    if constexpr (
                                        kWriteGradXPool) {
                                        *reinterpret_cast<
                                            uint4*>(
                                            grad_x_pool_output +
                                            static_cast<
                                                uint64_t>(
                                                pool_row) *
                                                kHidden +
                                            out_col) = packed;
                                    }
                                    if constexpr (
                                        kDirectRemoteGradX) {
                                        const auto metadata =
                                            token_src_metadata[
                                                pool_row];
                                        auto* combine_buffer =
                                            const_cast<
                                                cd_dtype_t*>(
                                                backward_grad_y);
                                        auto* dst =
                                            combine_buffer +
                                            ((static_cast<
                                                  uint64_t>(
                                                  metadata
                                                      .topk_idx) *
                                                  backward_workspace
                                                      .num_max_tokens_per_rank +
                                              metadata
                                                  .token_idx) *
                                                 kHidden +
                                             out_col);
                                        *reinterpret_cast<
                                            uint4*>(
                                            backward_sym_buffer
                                                .map(
                                                    dst,
                                                    metadata
                                                        .rank_idx)) =
                                            packed;
                                    }
                                }
                            } else if constexpr (
                                kVectorizedGradXStore) {
                                #pragma unroll
                                for (uint32_t linear =
                                         epilogue_thread_idx;
                                     linear <
                                         STORE_BLOCK_M *
                                             (BLOCK_N / 2);
                                     linear +=
                                         kNumDgradEpilogueThreads) {
                                    const uint32_t row =
                                        linear /
                                        (BLOCK_N / 2);
                                    const uint32_t n =
                                        (linear -
                                         row *
                                             (BLOCK_N / 2)) *
                                        2;
                                    const uint32_t local_m =
                                        s * STORE_BLOCK_M +
                                        row;
                                    if (local_m >= valid_m)
                                        continue;
                                    const uint32_t
                                        row_in_atom =
                                            row & 7;
                                    const auto load_bf16_bits =
                                        [&](const uint32_t
                                                element_n) {
                                            const uint32_t
                                                n_atom =
                                                    element_n /
                                                    64;
                                            const uint32_t
                                                n_in_atom =
                                                    element_n -
                                                    n_atom *
                                                        64;
                                            const uint32_t
                                                smem_byte_offset =
                                                    n_atom *
                                                        STORE_BLOCK_M *
                                                        128 +
                                                    (row >> 3) *
                                                        8 *
                                                        128 +
                                                    row_in_atom *
                                                        128 +
                                                    ((n_in_atom >>
                                                      3) ^
                                                     row_in_atom) *
                                                        16 +
                                                    (n_in_atom &
                                                     7) *
                                                        sizeof(
                                                            cd_dtype_t);
                                            return *reinterpret_cast<
                                                uint16_t*>(
                                                reinterpret_cast<
                                                    uint8_t*>(
                                                    smem_cd[0]) +
                                                smem_byte_offset);
                                        };
                                    const uint32_t packed =
                                        static_cast<uint32_t>(
                                            load_bf16_bits(n)) |
                                        (static_cast<uint32_t>(
                                             load_bf16_bits(
                                                 n + 1))
                                         << 16);
                                    const uint32_t pool_row =
                                        pool_block_offset * BLOCK_M +
                                        m_block_idx * UMMA_N + local_m;
                                    const uint32_t out_col =
                                        n_block_idx *
                                            BLOCK_N +
                                        n;
                                    if constexpr (
                                        kWriteGradXPool) {
                                        *reinterpret_cast<
                                            uint32_t*>(
                                            grad_x_pool_output +
                                            static_cast<
                                                uint64_t>(
                                                pool_row) *
                                                kHidden +
                                            out_col) = packed;
                                    }
                                    if constexpr (
                                        kDirectRemoteGradX) {
                                        const auto metadata =
                                            token_src_metadata[
                                                pool_row];
                                        auto* combine_buffer =
                                            const_cast<
                                                cd_dtype_t*>(
                                                backward_grad_y);
                                        auto* dst =
                                            combine_buffer +
                                            ((static_cast<
                                                  uint64_t>(
                                                  metadata
                                                      .topk_idx) *
                                                  backward_workspace
                                                      .num_max_tokens_per_rank +
                                              metadata
                                                  .token_idx) *
                                                 kHidden +
                                             out_col);
                                        *reinterpret_cast<
                                            uint32_t*>(
                                            backward_sym_buffer
                                                .map(
                                                    dst,
                                                    metadata
                                                        .rank_idx)) =
                                            packed;
                                    }
                                }
                            } else {
                                #pragma unroll
                                for (uint32_t linear =
                                         epilogue_thread_idx;
                                     linear <
                                         STORE_BLOCK_M *
                                             BLOCK_N;
                                     linear +=
                                         kNumDgradEpilogueThreads) {
                                    const uint32_t row =
                                        linear / BLOCK_N;
                                    const uint32_t n =
                                        linear -
                                        row * BLOCK_N;
                                    const uint32_t local_m =
                                        s *
                                            STORE_BLOCK_M +
                                        row;
                                    if (local_m >= valid_m)
                                        continue;
                                    const uint32_t n_atom =
                                        n / 64;
                                    const uint32_t
                                        n_in_atom =
                                            n -
                                            n_atom * 64;
                                    const uint32_t
                                        row_in_atom =
                                            row & 7;
                                    const uint32_t
                                        smem_byte_offset =
                                            n_atom *
                                                STORE_BLOCK_M *
                                                128 +
                                            (row >> 3) *
                                                8 * 128 +
                                            row_in_atom *
                                                128 +
                                            ((n_in_atom >> 3) ^
                                             row_in_atom) *
                                                16 +
                                            (n_in_atom & 7) *
                                                sizeof(
                                                    cd_dtype_t);
                                    const uint32_t pool_row =
                                        pool_block_offset * BLOCK_M +
                                        m_block_idx * UMMA_N + local_m;
                                    const uint32_t out_col =
                                        n_block_idx *
                                            BLOCK_N +
                                        n;
                                    const auto value =
                                        *reinterpret_cast<
                                            cd_dtype_t*>(
                                            reinterpret_cast<
                                                uint8_t*>(
                                                smem_cd[0]) +
                                            smem_byte_offset);
                                    if constexpr (
                                        kWriteGradXPool) {
                                        grad_x_pool_output[
                                            static_cast<
                                                uint64_t>(
                                                pool_row) *
                                                kHidden +
                                            out_col] = value;
                                    }
                                    if constexpr (
                                        kDirectRemoteGradX) {
                                        const auto metadata =
                                            token_src_metadata[
                                                pool_row];
                                        auto* combine_buffer =
                                            const_cast<
                                                cd_dtype_t*>(
                                                backward_grad_y);
                                        auto* dst =
                                            combine_buffer +
                                            ((static_cast<
                                                  uint64_t>(
                                                  metadata
                                                      .topk_idx) *
                                                  backward_workspace
                                                      .num_max_tokens_per_rank +
                                              metadata
                                                  .token_idx) *
                                                 kHidden +
                                             out_col);
                                        *backward_sym_buffer
                                             .map(
                                                 dst,
                                                 metadata
                                                     .rank_idx) =
                                            value;
                                    }
                                }
                            }
                        }
                        }
                        ptx::tcgen05_before_thread_sync();
                        tmem_empty_barriers[accum_stage]
                            ->arrive(0u);
                        if constexpr (kBF16Mode)
                            tmem_empty_barriers[
                                accum_stage ^ 1]
                                ->arrive(0u);
                    });
                if constexpr (kCommClaim) {
                    __syncwarp();
                    if (lane_idx == 0 && cc_ring_tiles > 0) {
                        if constexpr (kNumRanks > 1) __threadfence_system(); else __threadfence();
                        ptx::red_add_rel(cc_counters + kCcW13Done, cc_ring_tiles);
                    }
                }
            }
        }

        trace_end(21);
        if constexpr (kCommClaim) {
            if (threadIdx.x == 0) {
                cc_wait_count(kCcW13Done, (kNumDgradEpilogueThreads / 32) *
                                          cc_total_blocks(UMMA_N, kNumW13DgradBlockNs));
                if constexpr (kComputeRouteGrad)
                    cc_wait_count(kCcRouteDone, cc_total_tokens());
                if constexpr (kNumRanks > 1) {
                    __threadfence_system();
                    cc_rank_barrier_once(3);
                } else {
                    __threadfence();
                }
            }
            __syncthreads();
        } else if constexpr (kNumRanks > 1 && kSplitPhase != 1) {
            if constexpr (
                kDirectRemoteGradX || kComputeRouteGrad) {
                // Publish every direct grad-x and route-gradient NVLink store
                // before any destination rank consumes its source planes.
                constexpr uint32_t
                    kDirectGradXDoneGridSyncIndex = 1;
                constexpr uint32_t
                    kDirectGradXDoneBarrierTag = 9;
                if constexpr (kTraceKernel) {
                    // Decompose the otherwise identical NVLink barrier so the
                    // trace distinguishes local compute/grid skew from the
                    // cross-rank signal and its publication grid sync.
                    trace_begin(17);
                    comm::grid_sync<
                        kNumSMs,
                        kDirectGradXDoneGridSyncIndex>(
                        backward_workspace,
                        blockIdx.x,
                        threadIdx.x,
                        []() { __syncthreads(); });
                    trace_end(17);

                    if (blockIdx.x == 0)
                        trace_begin(18);
                    comm::nvlink_barrier<
                        kNumRanks, kNumSMs, kNumThreads,
                        kDirectGradXDoneGridSyncIndex,
                        kDirectGradXDoneBarrierTag>(
                        backward_workspace,
                        backward_sym_buffer,
                        blockIdx.x,
                        threadIdx.x,
                        []() { __syncthreads(); },
                        false, false);
                    if (blockIdx.x == 0)
                        trace_end(18);

                    trace_begin(19);
                    comm::grid_sync<
                        kNumSMs,
                        kDirectGradXDoneGridSyncIndex>(
                        backward_workspace,
                        blockIdx.x,
                        threadIdx.x,
                        []() { __syncthreads(); });
                    trace_end(19);
                } else {
                    comm::nvlink_barrier<
                        kNumRanks, kNumSMs, kNumThreads,
                        kDirectGradXDoneGridSyncIndex,
                        kDirectGradXDoneBarrierTag>(
                        backward_workspace,
                        backward_sym_buffer,
                        blockIdx.x,
                        threadIdx.x,
                        []() { __syncthreads(); });
                }
            }
        }


        if constexpr (kClearWgradPadding && kSplitPhase == 0) {
            if constexpr (kCommClaim) {
                constexpr uint32_t kNumPadUnits = kNumSMs * kCcVirtFactor;
                for (uint32_t unit = cc_claim_cta(kCcPadClaim); unit < kNumPadUnits;
                     unit = cc_claim_cta(kCcPadClaim))
                    clear_wgrad_padding_rows(unit, kNumPadUnits);
            } else {
                clear_wgrad_padding_rows(blockIdx.x, kNumSMs);
            }
        }

        __syncthreads();
        if constexpr (kCommClaim) {
            // Every CTA of the grid passes here once; the last one resets the
            // counters for the next launch.
            if (threadIdx.x == 0) {
                __threadfence();
                if (ptx::atomic_add(cc_counters + kCcExit, 1u) == kNumSMs - 1) {
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumCcCounters; ++i)
                        cc_st_release(cc_counters + i, 0u);
                    __threadfence();
                }
            }
        }
        trace_begin(20);
        comm::cluster_sync_with_relaxed_arrive();
        trace_end(20);
        trace_end(0);
        if (warp_idx == 0)
            Allocator().free(0, kNumTmemCols);
    }
#endif
}

// Retain the original launch bounds outside the opt-in dY pipeline.
template <
    uint32_t kHidden, uint32_t kIntermediateHidden,
    uint32_t kNumExperts,
    uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
    uint32_t SF_BLOCK_M, uint32_t SF_BLOCK_N,
    uint32_t kNumStages,
    uint32_t kNumSMs,
    uint32_t kNumRanks = 1,
    bool kCompileW13Dgrad = true,
    bool kBF16Mode = false,
    ActivationType kActivationType = ActivationType::SwiGLU,
    bool kFastMath = false,
    RouteWeightMode kRouteWeightMode = RouteWeightMode::PreDown,
    CombineOrderMode kCombineOrderMode = CombineOrderMode::FixedTopK,
    bool kInputsPrepared = false,
    bool kDispatchInputsPrepared = false,
    bool kDirectRemoteGradX = false,
    bool kWriteGradXPool = true,
    bool kClearWgradPadding = false,
    bool kComputeRouteGrad = false,
    bool kTraceKernel = false,
    bool kVectorizedGradXStore = false,
    bool kWideGradXStore = false,
    float kSituBeta = 4.0f,
    float kSituLinearBeta = cute::numeric_limits<float>::infinity(),
    bool kSeparateW13 = false,
    uint32_t kNumNonEpilogueThreads = 128,
    uint32_t kNumEpilogueThreads = 128,
    uint32_t kNumThreads =
        kNumNonEpilogueThreads + kNumEpilogueThreads +
        768,
    bool kConsumeDyBlocks = false, int kSplitPhase = 0, bool kCommClaim = false,
    bool kGateUpPrepared = false,
    bool kHasGradHExtra = false,
    bool kWriteWgradInputs = true>
CUTLASS_GLOBAL __launch_bounds__(kNumThreads, 1) void
sm100_fp8_fp4_mega_moe_backward_wave_impl(
    const int* expert_counts,
    const __grid_constant__ layout::SymBuffer<kNumRanks> backward_sym_buffer,
    const __grid_constant__ layout::Workspace backward_workspace,
    const cutlass::bfloat16_t* backward_grad_y,
    const cutlass::bfloat16_t* backward_x,
    const float* backward_topk_weights,
    float* backward_grad_route,
    const layout::TokenSrcMetadata* token_src_metadata,
    const uint32_t num_topk,
    const uint32_t num_pool_rows,
    const uint32_t num_acts_rows,
    const uint32_t acts_sf_stride,
    const __grid_constant__ cute::TmaDescriptor tensor_map_acts,
    const __grid_constant__ cute::TmaDescriptor tensor_map_acts_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_weights,
    const __grid_constant__ cute::TmaDescriptor tensor_map_weights_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_output,
    const __grid_constant__ cute::TmaDescriptor tensor_map_grad_ye,
    const __grid_constant__ cute::TmaDescriptor tensor_map_w2_dequant,
    const __grid_constant__ cute::TmaDescriptor tensor_map_w2_weights,
    const __grid_constant__ cute::TmaDescriptor tensor_map_w2_scales,
    const __grid_constant__ cute::TmaDescriptor tensor_map_w13_dequant,
    const __grid_constant__ cute::TmaDescriptor tensor_map_w13_weights,
    const __grid_constant__ cute::TmaDescriptor tensor_map_w13_scales,
    const __grid_constant__ cute::TmaDescriptor tensor_map_grad_gate_up,
    const cutlass::float_e4m3_t* acts_ptr,
    const uint32_t* acts_sf_ptr,
    const int8_t* w2_weights,
    const float* w2_scales,
    cutlass::bfloat16_t* w2_dequant_scratch,
    const int8_t* w13_weights,
    const float* w13_scales,
    cutlass::bfloat16_t* w13_dequant_scratch,
    const cutlass::bfloat16_t* gate_up_output,
    cutlass::bfloat16_t* grad_ye_output,
    cutlass::bfloat16_t* grad_y_unweighted_output,
    cutlass::bfloat16_t* route_weights,
    float* route_weights_fp32,
    cutlass::bfloat16_t* grad_h_output,
    cutlass::bfloat16_t* grad_gate_up_output,
    cutlass::bfloat16_t* h_act_output,
    cutlass::bfloat16_t* h_weighted_output,
    cutlass::bfloat16_t* x_pool_output,
    cutlass::bfloat16_t* grad_x_pool_output,
    const cutlass::bfloat16_t* down_unweighted_output,
    float* grad_route_output,
    uint32_t* weight_tile_states,
    const uint32_t launch_epoch,
    const float activation_limit,
    uint64_t* kernel_trace,
    const cutlass::bfloat16_t* grad_h_extra = nullptr) {
    DG_STATIC_ASSERT(!kConsumeDyBlocks, "Select the matching backward launch entry point");
    sm100_fp8_fp4_mega_moe_backward_wave_impl_body<
        kHidden, kIntermediateHidden, kNumExperts, BLOCK_M,
        BLOCK_N, BLOCK_K, SF_BLOCK_M, SF_BLOCK_N,
        kNumStages, kNumSMs, kNumRanks, kCompileW13Dgrad,
        kBF16Mode, kActivationType, kFastMath, kRouteWeightMode,
        kCombineOrderMode, kInputsPrepared, kDispatchInputsPrepared, kDirectRemoteGradX,
        kWriteGradXPool, kClearWgradPadding, kComputeRouteGrad, kTraceKernel,
        kVectorizedGradXStore, kWideGradXStore, kSituBeta, kSituLinearBeta,
        kSeparateW13, kNumNonEpilogueThreads, kNumEpilogueThreads, kNumThreads,
        kConsumeDyBlocks, kSplitPhase, kCommClaim, kGateUpPrepared, kHasGradHExtra, kWriteWgradInputs>(
        expert_counts, backward_sym_buffer, backward_workspace, backward_grad_y,
        backward_x, backward_topk_weights, backward_grad_route, token_src_metadata,
        num_topk, num_pool_rows, num_acts_rows, acts_sf_stride,
        tensor_map_acts, tensor_map_acts_sf, tensor_map_weights, tensor_map_weights_sf,
        tensor_map_output, tensor_map_grad_ye, tensor_map_w2_dequant, tensor_map_w2_weights,
        tensor_map_w2_scales, tensor_map_w13_dequant, tensor_map_w13_weights, tensor_map_w13_scales,
        tensor_map_grad_gate_up, acts_ptr, acts_sf_ptr, w2_weights,
        w2_scales, w2_dequant_scratch, w13_weights, w13_scales,
        w13_dequant_scratch, gate_up_output, grad_ye_output, grad_y_unweighted_output,
        route_weights, route_weights_fp32, grad_h_output, grad_gate_up_output,
        h_act_output, h_weighted_output, x_pool_output, grad_x_pool_output,
        down_unweighted_output, grad_route_output, weight_tile_states, launch_epoch,
        activation_limit, kernel_trace, grad_h_extra);
}

template <
    uint32_t kHidden, uint32_t kIntermediateHidden,
    uint32_t kNumExperts,
    uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
    uint32_t SF_BLOCK_M, uint32_t SF_BLOCK_N,
    uint32_t kNumStages,
    uint32_t kNumSMs,
    uint32_t kNumRanks = 1,
    bool kCompileW13Dgrad = true,
    bool kBF16Mode = false,
    ActivationType kActivationType = ActivationType::SwiGLU,
    bool kFastMath = false,
    RouteWeightMode kRouteWeightMode = RouteWeightMode::PreDown,
    CombineOrderMode kCombineOrderMode = CombineOrderMode::FixedTopK,
    bool kInputsPrepared = false,
    bool kDispatchInputsPrepared = false,
    bool kDirectRemoteGradX = false,
    bool kWriteGradXPool = true,
    bool kClearWgradPadding = false,
    bool kComputeRouteGrad = false,
    bool kTraceKernel = false,
    bool kVectorizedGradXStore = false,
    bool kWideGradXStore = false,
    float kSituBeta = 4.0f,
    float kSituLinearBeta = cute::numeric_limits<float>::infinity(),
    bool kSeparateW13 = false,
    uint32_t kNumNonEpilogueThreads = 128,
    uint32_t kNumEpilogueThreads = 128,
    uint32_t kNumThreads =
        kNumNonEpilogueThreads + kNumEpilogueThreads +
        768,
    bool kConsumeDyBlocks = false, int kSplitPhase = 0, bool kCommClaim = false,
    bool kGateUpPrepared = false,
    bool kHasGradHExtra = false,
    bool kWriteWgradInputs = true>
CUTLASS_GLOBAL __maxnreg__(56) void
sm100_fp8_fp4_mega_moe_backward_wave_impl_pipeline(
    const int* expert_counts,
    const __grid_constant__ layout::SymBuffer<kNumRanks> backward_sym_buffer,
    const __grid_constant__ layout::Workspace backward_workspace,
    const cutlass::bfloat16_t* backward_grad_y,
    const cutlass::bfloat16_t* backward_x,
    const float* backward_topk_weights,
    float* backward_grad_route,
    const layout::TokenSrcMetadata* token_src_metadata,
    const uint32_t num_topk,
    const uint32_t num_pool_rows,
    const uint32_t num_acts_rows,
    const uint32_t acts_sf_stride,
    const __grid_constant__ cute::TmaDescriptor tensor_map_acts,
    const __grid_constant__ cute::TmaDescriptor tensor_map_acts_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_weights,
    const __grid_constant__ cute::TmaDescriptor tensor_map_weights_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_output,
    const __grid_constant__ cute::TmaDescriptor tensor_map_grad_ye,
    const __grid_constant__ cute::TmaDescriptor tensor_map_w2_dequant,
    const __grid_constant__ cute::TmaDescriptor tensor_map_w2_weights,
    const __grid_constant__ cute::TmaDescriptor tensor_map_w2_scales,
    const __grid_constant__ cute::TmaDescriptor tensor_map_w13_dequant,
    const __grid_constant__ cute::TmaDescriptor tensor_map_w13_weights,
    const __grid_constant__ cute::TmaDescriptor tensor_map_w13_scales,
    const __grid_constant__ cute::TmaDescriptor tensor_map_grad_gate_up,
    const cutlass::float_e4m3_t* acts_ptr,
    const uint32_t* acts_sf_ptr,
    const int8_t* w2_weights,
    const float* w2_scales,
    cutlass::bfloat16_t* w2_dequant_scratch,
    const int8_t* w13_weights,
    const float* w13_scales,
    cutlass::bfloat16_t* w13_dequant_scratch,
    const cutlass::bfloat16_t* gate_up_output,
    cutlass::bfloat16_t* grad_ye_output,
    cutlass::bfloat16_t* grad_y_unweighted_output,
    cutlass::bfloat16_t* route_weights,
    float* route_weights_fp32,
    cutlass::bfloat16_t* grad_h_output,
    cutlass::bfloat16_t* grad_gate_up_output,
    cutlass::bfloat16_t* h_act_output,
    cutlass::bfloat16_t* h_weighted_output,
    cutlass::bfloat16_t* x_pool_output,
    cutlass::bfloat16_t* grad_x_pool_output,
    const cutlass::bfloat16_t* down_unweighted_output,
    float* grad_route_output,
    uint32_t* weight_tile_states,
    const uint32_t launch_epoch,
    const float activation_limit,
    uint64_t* kernel_trace,
    const cutlass::bfloat16_t* grad_h_extra = nullptr) {
    DG_STATIC_ASSERT(kConsumeDyBlocks, "Select the matching backward launch entry point");
    sm100_fp8_fp4_mega_moe_backward_wave_impl_body<
        kHidden, kIntermediateHidden, kNumExperts, BLOCK_M,
        BLOCK_N, BLOCK_K, SF_BLOCK_M, SF_BLOCK_N,
        kNumStages, kNumSMs, kNumRanks, kCompileW13Dgrad,
        kBF16Mode, kActivationType, kFastMath, kRouteWeightMode,
        kCombineOrderMode, kInputsPrepared, kDispatchInputsPrepared, kDirectRemoteGradX,
        kWriteGradXPool, kClearWgradPadding, kComputeRouteGrad, kTraceKernel,
        kVectorizedGradXStore, kWideGradXStore, kSituBeta, kSituLinearBeta,
        kSeparateW13, kNumNonEpilogueThreads, kNumEpilogueThreads, kNumThreads,
        kConsumeDyBlocks, kSplitPhase, kCommClaim, kGateUpPrepared, kHasGradHExtra, kWriteWgradInputs>(
        expert_counts, backward_sym_buffer, backward_workspace, backward_grad_y,
        backward_x, backward_topk_weights, backward_grad_route, token_src_metadata,
        num_topk, num_pool_rows, num_acts_rows, acts_sf_stride,
        tensor_map_acts, tensor_map_acts_sf, tensor_map_weights, tensor_map_weights_sf,
        tensor_map_output, tensor_map_grad_ye, tensor_map_w2_dequant, tensor_map_w2_weights,
        tensor_map_w2_scales, tensor_map_w13_dequant, tensor_map_w13_weights, tensor_map_w13_scales,
        tensor_map_grad_gate_up, acts_ptr, acts_sf_ptr, w2_weights,
        w2_scales, w2_dequant_scratch, w13_weights, w13_scales,
        w13_dequant_scratch, gate_up_output, grad_ye_output, grad_y_unweighted_output,
        route_weights, route_weights_fp32, grad_h_output, grad_gate_up_output,
        h_act_output, h_weighted_output, x_pool_output, grad_x_pool_output,
        down_unweighted_output, grad_route_output, weight_tile_states, launch_epoch,
        activation_limit, kernel_trace, grad_h_extra);
}

}  // namespace deep_gemm
