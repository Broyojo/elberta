# npu-llm validation report

All numbers were produced on the EIC server under **host emulation** (every Xnpu
descriptor executed by the functional model `npu/func`, bit-exact for the integer
GEMMs and data movement) unless stated otherwise.  Models: Qwen3.5-0.8B / 2B / 4B /
9B, Gemma-4-E4B-it and Gemma-4-12B-it (QAT q4_0 checkpoint).  Engine:
`sw/npu_llm` (this directory), DeltaNet recurrence mapped onto FP32 GEMMs
(MXU), deferred chunked verify, fused decode softmax.

@@VALIDATION@@
