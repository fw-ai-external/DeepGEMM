# Serving MQA compatibility after #525

The fork keeps its own dense and paged MQA kernels (`csrc/jit_kernels/impls/sm100_mqa_logits.hpp`,
`sm90_fp8_mqa_logits.hpp`, plus the fork-only compressed BF16 kernel
`sm100_bf16_mqa_logits.hpp`). #525 changed only `tests/test_attention.py` here, so the following
holds on top of the merge:

- `fp8_fp4_mqa_logits` carries two call shapes under one name.
  - **Fork shape (default)**: pass `clean_logits`, `logits_dtype` or nothing at all. This is the
    previous API: dense or compressed logits at the caller's dtype (`clean_logits=True` returns
    `[seq_len, seq_len_kv]` FP32 logits with the invalid span cleaned to `-inf`), non-MX FP8 with
    per-token float scales on both architectures, and BF16 weights with BF16 logits.
  - **#525 shape**: pass a positive `max_seqlen_k` and no `clean_logits`. The output is compressed
    to `[seq_len, max_seqlen_k]` and uncleaned, and its dtype is fixed by the architecture (BF16 on
    SM100, FP32 on SM90). This is the shape documented in `README.md` and
    `docs/scaling-factor-format.md`, and it is implemented as the fork shape with
    `clean_logits=False` and the architecture's dtype, so the two spellings produce bitwise
    identical logits.
  - Python `bool` is an `int` subclass, so a `bool` in the positional 6th slot is read as
    `clean_logits` and an integer as `max_seqlen_k`.
- `fp8_fp4_paged_mqa_logits` keeps the fork signature
  (`clean_logits=False`, `logits_dtype=torch.float32`, `indices=None`), which covers #525's varlen
  `next_n == 1` layout as well as the fork's fixed 2D `context_lens` layout. #525's paged contract is
  this call with `logits_dtype=torch.bfloat16` on SM100; SM90's #525 dtype is FP32, which is the
  default.
- `fp8_mqa_logits` / `fp8_paged_mqa_logits` remain the FP32 wrappers over the fork shape.
- Metadata must match its kernel. `get_mqa_logits_metadata` and `get_paged_mqa_logits_metadata` are
  the fork schedulers, and they serve both shapes because both shapes launch the fork kernels. There
  are no `get_legacy_*` entry points: the fork kernels are the default, so the frozen `*_legacy`
  copies the first #525 draft carried were dropped.
- Sparse MQA logits (`fp8_fp4_sparse_mqa_logits`, `fp8_fp4_paged_sparse_mqa_logits` and their
  metadata builders) follow upstream unchanged.

`tests/test_attention.py::test_mqa_logits_entry_point_shapes` covers both shapes, the wrapper
equivalence and the paged dtype path; the rest of that file is the fork's existing matrix. GPU
runtime and model qualification are separate from source compilation.
