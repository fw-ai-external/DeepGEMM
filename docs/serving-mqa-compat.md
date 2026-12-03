# Serving MQA compatibility after #525

The fork keeps its own dense and paged MQA kernels (`csrc/jit_kernels/impls/sm100_mqa_logits.hpp`,
`sm90_fp8_mqa_logits.hpp`, plus the fork-only compressed BF16 kernel
`sm100_bf16_mqa_logits.hpp`). #525 changed only `tests/test_attention.py` in this area, so the
following holds on top of the merge.

## Dense prefill: `fp8_fp4_mqa_logits`

One Python name carries two call shapes. They differ intentionally in output width, dtype and
cleaning, not in the kernel that runs.

- **Fork shape (default)**: pass `clean_logits`, `logits_dtype`, or nothing at all. This is the
  previous API: dense or compressed logits at the caller's dtype. `clean_logits=True` returns
  `[seq_len, seq_len_kv]` FP32 logits with the invalid span cleaned to `-inf`; `clean_logits=False`
  with `max_seqlen_k=0` returns the same dense shape uncleaned. A positive `max_seqlen_k` returns
  `[seq_len, max_seqlen_k]` compressed and uncleaned. Non-MX FP8 uses per-token float scales on
  both architectures, and BF16 weights require BF16 logits.
- **#525 shape**: pass a positive `max_seqlen_k` and no `clean_logits` / `logits_dtype`. The output
  is compressed to `[seq_len, max_seqlen_k]` and uncleaned, and its dtype is fixed by the
  architecture (BF16 on SM100, FP32 on SM90). This is the shape documented in `README.md` and
  `docs/scaling-factor-format.md`. It is implemented as the fork shape with `clean_logits=False`
  and the architecture's dtype, so the two spellings produce bitwise identical logits.
- **`max_seqlen_k=0` is the fork's dense spelling, never a #525 compressed request.** #525 only
  defines compressed output for a positive value, while fork callers have always passed zero for
  dense logits. The shared entry point therefore routes keyword `max_seqlen_k=0` to the fork dense
  default (`clean_logits=True`, FP32). Negative values are rejected.
- **Positional form.** Python `bool` is an `int` subclass, so the 6th positional argument is
  disambiguated by type: `bool` is read as the fork's `clean_logits`, integer `0` as the fork dense
  default, and a positive integer as #525's `max_seqlen_k`. Naming `clean_logits` or `logits_dtype`
  always selects the fork shape; naming only a positive `max_seqlen_k` selects #525.

`fp8_mqa_logits` remains the FP32 wrapper over the fork shape.

## Paged decode: `fp8_fp4_paged_mqa_logits`

The paged API has one signature, not two overloads:

```python
fp8_fp4_paged_mqa_logits(q, kv_cache, weights, context_lens, block_table, schedule_meta,
                         max_context_len, clean_logits=False, logits_dtype=torch.float32,
                         indices=None)
```

- The fork default is FP32 logits with the fixed 2D `context_lens` layout
  (`[batch_size, next_n]`). `clean_logits` must stay `False`; paged logits are never cleaned.
- #525's paged contract is this same call with `logits_dtype=torch.bfloat16` on SM100. SM90's
  #525 dtype is FP32, which is the default. There is no separate entry point or kernel switch.
- #525's varlen `next_n == 1` layout is selected by passing `indices` (SM100 only, one request id
  per query row). Build `schedule_meta` for that layout with the same `indices`:
  `get_paged_mqa_logits_metadata(context_lens, block_kv, num_sms, indices)`. Without `indices`,
  the fixed 2D layout is used. This is an intentional calling difference, not a compatibility
  fallback: the indexed path reads `indices` from both metadata and the kernel.

`fp8_paged_mqa_logits` remains the FP32 wrapper over the same paged signature.

## Metadata and tests

Metadata must match its kernel path. `get_mqa_logits_metadata` and
`get_paged_mqa_logits_metadata` are the fork schedulers, and they serve both dense shapes because
both launch the fork kernels. For paged indexed calls, pass the same `indices` to the metadata
builder and the kernel. There are no `get_legacy_*` entry points: the fork kernels are the default,
so the frozen `*_legacy` copies the first #525 draft carried were dropped. Sparse MQA logits
(`fp8_fp4_sparse_mqa_logits`, `fp8_fp4_paged_sparse_mqa_logits` and their metadata builders)
follow upstream unchanged.

`tests/test_attention.py::test_mqa_logits_entry_point_shapes` covers the fork default, explicit
`max_seqlen_k=0`, the positional `bool` / positive-`int` overloads, the #525 compressed shape,
fixed 2D paged calls, and the indexed SM100 paged layout at both dtypes, including wrapper
equivalence. The rest of that file is the fork's existing matrix. GPU runtime and model
qualification are separate from source compilation.
