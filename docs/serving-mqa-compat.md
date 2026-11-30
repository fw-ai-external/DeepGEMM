# Serving MQA compatibility on #525

The `*_legacy` kernels and JIT launchers retain the `c2e49f5` serving implementations under a separate namespace and JIT cache tags. They preserve FP32 defaults, non-MX FP8 inputs, absolute column addressing and `-inf` cleaning for uncompressed prefill, and the old fixed-request paging scheduler. These are not aliases to #525's compressed logits.

- `fp8_mqa_logits` and `fp8_paged_mqa_logits` select the serving implementations.
- Combined `fp8_fp4_mqa_logits` and `fp8_fp4_paged_mqa_logits` calls with an explicit `clean_logits` bool select the old ABI. As before, `clean_logits=True` is only supported for uncompressed prefill.
- Combined prefill calls without that bool retain #525 semantics. Combined paged calls retain #525 semantics for its supported layouts; on Blackwell, unindexed calls use the serving scheduler and FP32 output. Sparse APIs are unchanged.
- Metadata must match its kernel. For unindexed paging, `get_paged_mqa_logits_metadata` selects the matching scheduler automatically. For **indexed** legacy paging, use `get_legacy_paged_mqa_logits_metadata`; use `get_legacy_mqa_logits_metadata` for scheduled legacy prefill. Do not mix the two versions just because the metadata tensors have the same shape.

`tests/test_attention.py::test_serving_legacy_mqa_logits` covers the legacy entry points alongside the existing #525 tests. GPU runtime and model qualification are separate from source compilation.
