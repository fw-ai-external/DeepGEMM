#pragma once

#include <deep_gemm/layout/mega_mhc_normal.cuh>
#include <deep_gemm/ptx/ld_st.cuh>
#include <deep_gemm/ptx/utils.cuh>

namespace deep_gemm::sched::mega_mhc_normal {

using namespace layout::mega_mhc_normal;

// Capped Shifted uses an execution epoch because a graph node keeps its grid ID
// across replays. The epoch is stable until every CTA has finished using the barriers.
// Keep the epoch and exit counter in the unused tail of the first barrier line.
struct Epoch {
    static constexpr uint64_t kEpochOffset = kSplitBarrierLineBytes / 2;
    static constexpr uint64_t kExitCountOffset = kEpochOffset + sizeof(uint64_t);
    DG_STATIC_ASSERT(kExitCountOffset + sizeof(uint32_t) <= kSplitBarrierLineBytes,
                     "Epoch and exit count must fit in the first barrier line");

    static CUTLASS_DEVICE uint64_t get(uint64_t* barriers) {
        return ptx::ld_acq_gpu(math::advance_ptr<uint64_t>(barriers, kEpochOffset));
    }

    static CUTLASS_DEVICE void retire(uint64_t* barriers, const uint32_t num_ctas) {
        const auto exit_count = math::advance_ptr<uint32_t>(barriers, kExitCountOffset);
        if (ptx::atomic_add_rel(exit_count, 1) == num_ctas - 1) {
            __threadfence();
            *exit_count = 0;
            const auto epoch = math::advance_ptr<uint64_t>(barriers, kEpochOffset);
            ptx::st_rel(epoch, *epoch + 1);
        }
    }
};

// Every split arrives once; wait observes all split writes through the
// terminal release sequence. wait_init prevents a producer from racing the tag.
template <uint32_t kBarrierIndex, bool kUseEpoch>
struct SplitBarrier {
    static CUTLASS_DEVICE uint64_t* get_ptr(uint64_t* gmem_split_barriers, const uint32_t m_block_idx) {
        const auto line_idx = static_cast<uint64_t>(kBarrierIndex) * kNumMaxMBlocks + m_block_idx;
        return math::advance_ptr<uint64_t>(gmem_split_barriers, line_idx * kSplitBarrierLineBytes);
    }

    static CUTLASS_DEVICE uint64_t encode_state(uint64_t* barriers, const uint32_t num_arrived_splits = 0) {
        const auto tag = kUseEpoch ? Epoch::get(barriers) : ptx::get_grid_idx();
        return (tag + 1) * kNumSplitBarriers * kNumMaxSplits + num_arrived_splits;
    }

    static CUTLASS_DEVICE void init(uint64_t* gmem_split_barriers, const uint32_t& m_block_idx) {
        ptx::st_rel(get_ptr(gmem_split_barriers, m_block_idx), encode_state(gmem_split_barriers));
    }

    template <uint32_t kNumSplits>
    static CUTLASS_DEVICE void wait_init(uint64_t* gmem_split_barriers, const uint32_t& m_block_idx) {
        const auto current_barrier_base = encode_state(gmem_split_barriers);
        const auto split_barrier_ptr = get_ptr(gmem_split_barriers, m_block_idx);
        // Unsigned distance rejects stale tags but accepts any current arrival count.
        while (ptx::ld_acq_gpu(split_barrier_ptr) - current_barrier_base >= kNumSplits);
    }

    template <uint32_t kNumSplits>
    static CUTLASS_DEVICE void arrive(uint64_t* gmem_split_barriers, const uint32_t& m_block_idx) {
        const auto state_ptr = get_ptr(gmem_split_barriers, m_block_idx);
        // NOTES: SM100 can retire the release reduction asynchronously while this CTA starts its next task.
        ptx::red_async_inc_rel(state_ptr);
    }

    template <uint32_t kNumSplits>
    static CUTLASS_DEVICE void wait(uint64_t* gmem_split_barriers, const uint32_t& m_block_idx) {
        const auto all_splits_arrived_state = encode_state(gmem_split_barriers, kNumSplits);
        const auto split_barrier_ptr = get_ptr(gmem_split_barriers, m_block_idx);
        while (ptx::ld_acq_gpu(split_barrier_ptr) != all_splits_arrived_state);
    }
};

// Norm is used only by Shifted after materializing X1 and its statistics.
using Norm = SplitBarrier<0, true>;
template <bool kIsShifted>
using Mix = SplitBarrier<1, kIsShifted>;

} // namespace deep_gemm::sched::mega_mhc_normal
