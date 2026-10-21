# Generated tables (eval/make_report.py)

## Perplexity / KLD

#### chat_gemma4-12b-qat  (49152 scored tokens, 24 x 2048 windows)

| config | description | ppl | Δppl vs fp32 | ±2SE (paired) | KLD vs fp32 (nats/tok) | median per-window KLD | top-1 agree |
|---|---|---:|---:|---:|---:|---:|---:|
| `fp32` | bf16 checkpoint weights, fp32 compute (baseline) | 13.2487 | -- |  | 1.3232 | 1.0646 | 74.30% |
| `w4-qat_a16_kv16_lm4` | QAT ckpt on the Q4_0 grid (all linears + tied embedding/lm_head Q4) | 13.8526 | +4.56% | ±5.56% | 1.3967 | 1.1371 | 73.41% |
| `w4-qat_a8_kv8_lm4` | QAT ckpt Q4 everywhere + A8 KV8 | 13.6946 | +3.37% | ±5.03% | 1.4168 | 1.1743 | 73.05% |

#### chat_gemma4-12b  (49152 scored tokens, 24 x 2048 windows)

| config | description | ppl | Δppl vs fp32 | ±2SE (paired) | KLD vs fp32 (nats/tok) | median per-window KLD | top-1 agree |
|---|---|---:|---:|---:|---:|---:|---:|
| `bf16` | bf16 weights + bf16 compute (HF sdpa) -- reference only | 14.5501 | +0.26% | ±0.97% | 0.0790 | 0.0469 | 95.36% |
| `fp32` | bf16 checkpoint weights, fp32 compute (baseline) | 14.5129 | -- |  | -- | -- | -- |
| `w16_a8_kv8` | A8 + KV8 (bf16 weights) | 14.4783 | -0.24% | ±2.61% | 0.1980 | 0.1528 | 91.08% |
| `w8_a8_kv8` | W8A8 KV8 (Q8_0 upper bound) | 14.7145 | +1.39% | ±2.27% | 0.2090 | 0.1412 | 91.11% |
| `w4-gptq_a8_kv8` | W4 GPTQ A8 KV8 | 14.5987 | +0.59% | ±5.23% | 0.4276 | 0.3065 | 85.85% |

#### chat_qwen3.5-4b  (49128 scored tokens, 24 x 2048 windows)

| config | description | ppl | Δppl vs fp32 | ±2SE (paired) | KLD vs fp32 (nats/tok) | median per-window KLD | top-1 agree |
|---|---|---:|---:|---:|---:|---:|---:|
| `fp32` | bf16 checkpoint weights, fp32 compute (baseline) | 5.2344 | -- |  | -- | -- | -- |
| `w8_a8_kv8` | W8A8 KV8 (Q8_0 upper bound) | 5.2529 | +0.35% | ±0.53% | 0.0515 | 0.0323 | 96.90% |
| `w4-gptq_a8_kv8` | W4 GPTQ A8 KV8 | 5.2713 | +0.71% | ±1.85% | 0.2573 | 0.1911 | 90.47% |
| `w4-gptq-mix_a8_kv8` | MLP W4 GPTQ, attention/DeltaNet projections W8, A8 KV8 | 5.3399 | +2.02% | ±1.25% | 0.1880 | 0.1202 | 91.79% |

#### chat_qwen3.5-9b  (49128 scored tokens, 24 x 2048 windows)

| config | description | ppl | Δppl vs fp32 | ±2SE (paired) | KLD vs fp32 (nats/tok) | median per-window KLD | top-1 agree |
|---|---|---:|---:|---:|---:|---:|---:|
| `bf16` | bf16 weights + bf16 compute (HF sdpa) -- reference only | 4.7117 | -0.12% | ±0.21% | 0.0109 | 0.0028 | 98.52% |
| `fp32` | bf16 checkpoint weights, fp32 compute (baseline) | 4.7174 | -- |  | -- | -- | -- |
| `w16_a8_kv8` | A8 + KV8 (bf16 weights) | 4.7444 | +0.57% | ±0.54% | 0.0455 | 0.0211 | 97.62% |
| `w8_a8_kv8` | W8A8 KV8 (Q8_0 upper bound) | 4.7257 | +0.18% | ±0.72% | 0.0546 | 0.0214 | 97.19% |
| `w4-rtn_a8_kv8` | W4 RTN A8 KV8 | 4.7670 | +1.05% | ±5.76% | 0.4958 | 0.3272 | 87.40% |
| `w4-gptq_a8_kv8` | W4 GPTQ A8 KV8 | 4.9540 | +5.01% | ±3.21% | 0.3116 | 0.1775 | 90.87% |
| `w4-gptq-mix_a8_kv8` | MLP W4 GPTQ, attention/DeltaNet projections W8, A8 KV8 | 4.8264 | +2.31% | ±1.87% | 0.1796 | 0.1103 | 93.16% |

#### gemma4-12b-qat  (81920 scored tokens, 40 x 2048 windows)

| config | description | ppl | Δppl vs fp32 | ±2SE (paired) | KLD vs fp32 (nats/tok) | median per-window KLD | top-1 agree |
|---|---|---:|---:|---:|---:|---:|---:|
| `fp32` | bf16 checkpoint weights, fp32 compute (baseline) | 972.9150 | -- |  | 2.9831 | 2.9752 | 37.92% |
| `w4-qat_a8_kv8_lm4` | QAT ckpt Q4 everywhere + A8 KV8 | 1011.6211 | +3.98% | ±5.62% | 3.0310 | 3.0909 | 37.71% |

#### gemma4-12b  (81920 scored tokens, 40 x 2048 windows)

| config | description | ppl | Δppl vs fp32 | ±2SE (paired) | KLD vs fp32 (nats/tok) | median per-window KLD | top-1 agree |
|---|---|---:|---:|---:|---:|---:|---:|
| `fp32` | bf16 checkpoint weights, fp32 compute (baseline) | 726.6163 | -- |  | -- | -- | -- |
| `w4-gptq_a8_kv8` | W4 GPTQ A8 KV8 | 782.9185 | +7.75% | ±5.37% | 0.6737 | 0.5528 | 69.53% |

#### qwen3.5-0.8b  (147384 scored tokens, 72 x 2048 windows)

| config | description | ppl | Δppl vs fp32 | ±2SE (paired) | KLD vs fp32 (nats/tok) | median per-window KLD | top-1 agree |
|---|---|---:|---:|---:|---:|---:|---:|
| `bf16` | bf16 weights + bf16 compute (HF sdpa) -- reference only | 16.1518 | +0.09% | ±0.02% | 0.0004 | 0.0004 | 98.10% |
| `fp32` | bf16 checkpoint weights, fp32 compute (baseline) | 16.1377 | -- |  | -- | -- | -- |
| `w16_a8_kv16` | A8 only (bf16 weights) | 16.1417 | +0.02% | ±0.05% | 0.0005 | 0.0005 | 98.56% |
| `w16_a16_kv8` | KV8+P8 only | 16.1258 | -0.07% | ±0.02% | 0.0002 | 0.0002 | 99.04% |
| `w16_a8_kv8` | A8 + KV8 (bf16 weights) | 16.1281 | -0.06% | ±0.05% | 0.0007 | 0.0007 | 98.28% |
| `w8_a16_kv16` | W8 (Q8_0) only | 16.1231 | -0.09% | ±0.04% | 0.0004 | 0.0004 | 98.73% |
| `w8_a8_kv8` | W8A8 KV8 (Q8_0 upper bound) | 16.1136 | -0.15% | ±0.06% | 0.0012 | 0.0012 | 97.82% |
| `w4-rtn_a16_kv16` | W4 RTN (Q4_0) only | 18.9288 | +17.30% | ±0.61% | 0.0937 | 0.0933 | 82.50% |
| `w4-rtn_a8_kv8` | W4 RTN A8 KV8 | 18.9320 | +17.32% | ±0.62% | 0.0942 | 0.0942 | 82.46% |
| `w4-search_a16_kv16` | W4 imatrix scale search only | 18.4282 | +14.19% | ±0.57% | 0.0678 | 0.0680 | 84.98% |
| `w4-search_a8_kv8` | W4 imatrix scale search A8 KV8 | 18.4058 | +14.05% | ±0.57% | 0.0682 | 0.0684 | 84.93% |
| `w4-gptq_a16_kv16` | W4 GPTQ only | 16.7933 | +4.06% | ±0.31% | 0.0270 | 0.0269 | 90.64% |
| `w4-gptq_a8_kv16` | W4 GPTQ A8 (KV16) | 16.8068 | +4.15% | ±0.31% | 0.0277 | 0.0276 | 90.55% |
| `w4-gptq_a8_kv8` | W4 GPTQ A8 KV8 | 16.7969 | +4.08% | ±0.31% | 0.0277 | 0.0278 | 90.55% |
| `w4-gptq_a8_kv8_lm4` | W4 GPTQ A8 KV8, lm_head/embedding Q4 (RTN) | 17.1260 | +6.12% | ±0.35% | 0.0432 | 0.0436 | 87.11% |
| `w4-gptq_a8_kv8_lm4g` | W4 GPTQ A8 KV8, lm_head (and tied embedding) Q4 with GPTQ | 16.7780 | +3.97% | ±0.40% | 0.0356 | 0.0357 | 88.96% |
| `w4-gptq_a8_kv8_lm16` | W4 GPTQ A8 KV8, lm_head/embedding bf16 | 16.7894 | +4.04% | ±0.31% | 0.0276 | 0.0275 | 90.56% |

#### qwen3.5-2b  (147384 scored tokens, 72 x 2048 windows)

| config | description | ppl | Δppl vs fp32 | ±2SE (paired) | KLD vs fp32 (nats/tok) | median per-window KLD | top-1 agree |
|---|---|---:|---:|---:|---:|---:|---:|
| `fp32` | bf16 checkpoint weights, fp32 compute (baseline) | 11.2452 | -- |  | -- | -- | -- |
| `w8_a8_kv8` | W8A8 KV8 (Q8_0 upper bound) | 11.2343 | -0.10% | ±0.08% | 0.0010 | 0.0009 | 98.10% |
| `w4-gptq_a8_kv8` | W4 GPTQ A8 KV8 | 11.6053 | +3.20% | ±0.31% | 0.0229 | 0.0224 | 91.63% |

#### qwen3.5-4b  (147384 scored tokens, 72 x 2048 windows)

| config | description | ppl | Δppl vs fp32 | ±2SE (paired) | KLD vs fp32 (nats/tok) | median per-window KLD | top-1 agree |
|---|---|---:|---:|---:|---:|---:|---:|
| `fp32` | bf16 checkpoint weights, fp32 compute (baseline) | 8.9603 | -- |  | -- | -- | -- |
| `w16_a8_kv16` | A8 only (bf16 weights) | 8.9638 | +0.04% | ±0.07% | 0.0018 | 0.0008 | 98.80% |
| `w16_a16_kv8` | KV8+P8 only | 8.9697 | +0.11% | ±0.04% | 0.0005 | 0.0002 | 99.41% |
| `w16_a8_kv8` | A8 + KV8 (bf16 weights) | 8.9713 | +0.12% | ±0.07% | 0.0018 | 0.0008 | 98.67% |
| `w8_a8_kv8` | W8A8 KV8 (Q8_0 upper bound) | 8.9970 | +0.41% | ±0.08% | 0.0026 | 0.0013 | 98.30% |
| `w4-rtn_a8_kv8` | W4 RTN A8 KV8 | 9.1844 | +2.50% | ±0.70% | 0.0631 | 0.0575 | 88.40% |
| `w4-gptq_a16_kv16` | W4 GPTQ only | 9.0803 | +1.34% | ±0.27% | 0.0243 | 0.0220 | 93.11% |
| `w4-gptq_a8_kv8` | W4 GPTQ A8 KV8 | 9.1004 | +1.56% | ±0.29% | 0.0248 | 0.0227 | 93.03% |
| `w4-gptq-mix_a8_kv8` | MLP W4 GPTQ, attention/DeltaNet projections W8, A8 KV8 | 9.0745 | +1.27% | ±0.22% | 0.0171 | 0.0151 | 94.19% |

#### qwen3.5-9b  (81880 scored tokens, 40 x 2048 windows)

| config | description | ppl | Δppl vs fp32 | ±2SE (paired) | KLD vs fp32 (nats/tok) | median per-window KLD | top-1 agree |
|---|---|---:|---:|---:|---:|---:|---:|
| `fp32` | bf16 checkpoint weights, fp32 compute (baseline) | 8.0005 | -- |  | -- | -- | -- |
| `w16_a8_kv8` | A8 + KV8 (bf16 weights) | 8.0264 | +0.32% | ±0.26% | 0.0059 | 0.0024 | 98.54% |
| `w8_a8_kv8` | W8A8 KV8 (Q8_0 upper bound) | 8.0243 | +0.30% | ±0.21% | 0.0068 | 0.0038 | 98.27% |
| `w4-rtn_a8_kv8` | W4 RTN A8 KV8 | 8.6660 | +8.32% | ±1.00% | 0.1029 | 0.0947 | 87.82% |
| `w4-gptq_a16_kv16` | W4 GPTQ only | 8.1904 | +2.37% | ±0.49% | 0.0398 | 0.0293 | 93.11% |
| `w4-gptq_a8_kv8` | W4 GPTQ A8 KV8 | 8.1975 | +2.46% | ±0.51% | 0.0419 | 0.0308 | 93.03% |
| `w4-gptq-mix_a8_kv8` | MLP W4 GPTQ, attention/DeltaNet projections W8, A8 KV8 | 8.1164 | +1.45% | ±0.41% | 0.0271 | 0.0190 | 94.40% |
| `w4-gptq_a8_kv8_lm4` | W4 GPTQ A8 KV8, lm_head/embedding Q4 (RTN) | 8.2481 | +3.09% | ±0.54% | 0.0482 | 0.0375 | 91.08% |
| `w4-gptq_a8_kv8_lm4g` | W4 GPTQ A8 KV8, lm_head (and tied embedding) Q4 with GPTQ | 8.2060 | +2.57% | ±0.52% | 0.0438 | 0.0323 | 92.21% |

## Speculative decoding

#### gemma4-12b-qat_w4-qat_a8_kv8_lm4_gen-fp32-orig  (draft model: gemma_assistant:post)

| domain | seqs | gen tok | verifier consist. | alpha_1 | cond. accept d1..d4 | tok/step k=1 | k=2 | k=3 | k=4 | n-gram tok/step k=2 | k=4 | k=8 | n-gram draft acc (k=4) |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| math | 12 | 2649 | 0.982 | 0.928 | 0.93 / 0.92 / 0.91 / 0.91 | 1.928 | 2.782 | 3.495 | 4.179 | 1.288 | 1.349 | 1.368 | 0.275 |
| glaive | 40 | 1186 | 0.917 | 0.778 | 0.78 / 0.77 / 0.78 / 0.78 | 1.755 | 2.290 | 2.661 | 2.887 | 1.171 | 1.195 | 1.204 | 0.281 |
| sum | 12 | 3072 | 0.936 | 0.790 | 0.79 / 0.77 / 0.76 / 0.76 | 1.783 | 2.374 | 2.789 | 3.096 | 1.176 | 1.201 | 1.215 | 0.222 |
| swe | 16 | 2614 | 0.958 | 0.871 | 0.87 / 0.85 / 0.81 / 0.78 | 1.876 | 2.548 | 3.172 | 3.518 | 1.699 | 1.971 | 2.064 | 0.488 |

#### gemma4-12b_fp32  (draft model: gemma_assistant:post)

Natural-text teacher-forced alpha_1: wiki=0.281 (n=16368), glaive=0.771 (n=3738), swe=0.699 (n=12053)

| domain | seqs | gen tok | verifier consist. | alpha_1 | cond. accept d1..d4 | tok/step k=1 | k=2 | k=3 | k=4 | n-gram tok/step k=2 | k=4 | k=8 | n-gram draft acc (k=4) |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| math | 12 | 2649 | 1.000 | 0.935 | 0.94 / 0.93 / 0.91 / 0.91 | 1.934 | 2.826 | 3.598 | 4.262 | 1.288 | 1.349 | 1.368 | 0.275 |
| glaive | 40 | 1186 | 1.000 | 0.798 | 0.80 / 0.78 / 0.78 / 0.77 | 1.794 | 2.298 | 2.725 | 2.919 | 1.171 | 1.195 | 1.204 | 0.281 |
| sum | 12 | 3072 | 1.000 | 0.806 | 0.81 / 0.78 / 0.77 / 0.78 | 1.798 | 2.389 | 2.829 | 3.168 | 1.176 | 1.201 | 1.215 | 0.222 |
| swe | 16 | 2614 | 1.000 | 0.871 | 0.87 / 0.82 / 0.81 / 0.78 | 1.875 | 2.534 | 3.205 | 3.554 | 1.699 | 1.971 | 2.064 | 0.488 |

#### qwen3.5-0.8b_fp32  (draft model: qwen_mtp)

Natural-text teacher-forced alpha_1: wiki=0.640 (n=16368), glaive=0.877 (n=4378), swe=0.823 (n=4430)

| domain | seqs | gen tok | verifier consist. | alpha_1 | cond. accept d1..d4 | tok/step k=1 | k=2 | k=3 | k=4 | n-gram tok/step k=2 | k=4 | k=8 | n-gram draft acc (k=4) |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| math | 12 | 2494 | 1.000 | 0.911 | 0.91 / 0.85 / 0.81 / 0.80 | 1.902 | 2.645 | 3.224 | 3.569 | 1.322 | 1.399 | 1.426 | 0.320 |
| glaive | 40 | 1410 | 1.000 | 0.867 | 0.87 / 0.83 / 0.82 / 0.81 | 1.860 | 2.515 | 3.037 | 3.414 | 1.311 | 1.382 | 1.414 | 0.351 |
| sum | 12 | 3072 | 1.000 | 0.797 | 0.80 / 0.74 / 0.74 / 0.76 | 1.787 | 2.312 | 2.653 | 2.908 | 1.291 | 1.363 | 1.393 | 0.321 |
| swe | 16 | 1083 | 1.000 | 0.927 | 0.93 / 0.88 / 0.87 / 0.87 | 1.916 | 2.697 | 3.253 | 3.740 | 1.665 | 1.899 | 2.072 | 0.428 |

#### qwen3.5-0.8b_w4-gptq_a8_kv8  (draft model: qwen_mtp)

Natural-text teacher-forced alpha_1: wiki=0.592 (n=16368), glaive=0.856 (n=4378), swe=0.784 (n=4430)

| domain | seqs | gen tok | verifier consist. | alpha_1 | cond. accept d1..d4 | tok/step k=1 | k=2 | k=3 | k=4 | n-gram tok/step k=2 | k=4 | k=8 | n-gram draft acc (k=4) |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| math | 12 | 2487 | 0.995 | 0.875 | 0.87 / 0.80 / 0.75 / 0.71 | 1.861 | 2.513 | 2.945 | 3.248 | 1.310 | 1.377 | 1.399 | 0.317 |
| glaive | 40 | 1590 | 0.991 | 0.837 | 0.84 / 0.75 / 0.70 / 0.67 | 1.827 | 2.365 | 2.724 | 2.942 | 1.279 | 1.337 | 1.367 | 0.348 |
| sum | 12 | 3072 | 0.989 | 0.776 | 0.78 / 0.70 / 0.69 / 0.66 | 1.764 | 2.240 | 2.549 | 2.697 | 1.279 | 1.347 | 1.379 | 0.305 |
| swe | 16 | 931 | 0.992 | 0.884 | 0.88 / 0.84 / 0.79 / 0.73 | 1.861 | 2.558 | 3.039 | 3.347 | 1.720 | 1.964 | 2.210 | 0.444 |

#### qwen3.5-0.8b_w4-gptq_a8_kv8_gen-fp32  (draft model: qwen_mtp)

| domain | seqs | gen tok | verifier consist. | alpha_1 | cond. accept d1..d4 | tok/step k=1 | k=2 | k=3 | k=4 | n-gram tok/step k=2 | k=4 | k=8 | n-gram draft acc (k=4) |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| math | 12 | 2494 | 0.955 | 0.884 | 0.88 / 0.81 / 0.76 / 0.70 | 1.870 | 2.548 | 3.006 | 3.292 | 1.322 | 1.399 | 1.426 | 0.320 |
| glaive | 40 | 1410 | 0.927 | 0.842 | 0.84 / 0.78 / 0.73 / 0.70 | 1.823 | 2.443 | 2.817 | 3.111 | 1.311 | 1.382 | 1.414 | 0.351 |
| sum | 12 | 3072 | 0.928 | 0.760 | 0.76 / 0.69 / 0.69 / 0.68 | 1.741 | 2.205 | 2.486 | 2.651 | 1.291 | 1.363 | 1.393 | 0.321 |
| swe | 16 | 1083 | 0.960 | 0.904 | 0.90 / 0.85 / 0.79 / 0.75 | 1.888 | 2.608 | 3.128 | 3.435 | 1.665 | 1.899 | 2.072 | 0.428 |

#### qwen3.5-2b_fp32  (draft model: qwen_mtp)

Natural-text teacher-forced alpha_1: wiki=0.678 (n=16368), glaive=0.865 (n=4378), swe=0.859 (n=4430)

| domain | seqs | gen tok | verifier consist. | alpha_1 | cond. accept d1..d4 | tok/step k=1 | k=2 | k=3 | k=4 | n-gram tok/step k=2 | k=4 | k=8 | n-gram draft acc (k=4) |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| math | 12 | 2627 | 1.000 | 0.928 | 0.93 / 0.86 / 0.83 / 0.81 | 1.921 | 2.688 | 3.317 | 3.781 | 1.283 | 1.347 | 1.365 | 0.283 |
| glaive | 40 | 1635 | 1.000 | 0.901 | 0.90 / 0.86 / 0.83 / 0.84 | 1.901 | 2.659 | 3.159 | 3.583 | 1.262 | 1.315 | 1.339 | 0.344 |
| sum | 12 | 3072 | 1.000 | 0.846 | 0.85 / 0.79 / 0.76 / 0.76 | 1.830 | 2.463 | 2.892 | 3.220 | 1.293 | 1.360 | 1.392 | 0.312 |
| swe | 16 | 937 | 1.000 | 0.926 | 0.93 / 0.89 / 0.89 / 0.87 | 1.921 | 2.733 | 3.426 | 3.970 | 1.574 | 1.734 | 1.872 | 0.397 |

#### qwen3.5-2b_w4-gptq_a8_kv8_gen-fp32  (draft model: qwen_mtp)

| domain | seqs | gen tok | verifier consist. | alpha_1 | cond. accept d1..d4 | tok/step k=1 | k=2 | k=3 | k=4 | n-gram tok/step k=2 | k=4 | k=8 | n-gram draft acc (k=4) |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| math | 12 | 2627 | 0.958 | 0.904 | 0.90 / 0.85 / 0.82 / 0.78 | 1.903 | 2.619 | 3.208 | 3.631 | 1.283 | 1.347 | 1.365 | 0.283 |
| glaive | 40 | 1635 | 0.951 | 0.885 | 0.89 / 0.84 / 0.79 / 0.78 | 1.887 | 2.608 | 3.060 | 3.413 | 1.262 | 1.315 | 1.339 | 0.344 |
| sum | 12 | 3072 | 0.937 | 0.819 | 0.82 / 0.76 / 0.72 / 0.69 | 1.800 | 2.378 | 2.741 | 2.992 | 1.293 | 1.360 | 1.392 | 0.312 |
| swe | 16 | 937 | 0.956 | 0.912 | 0.91 / 0.86 / 0.86 / 0.83 | 1.909 | 2.660 | 3.254 | 3.732 | 1.574 | 1.734 | 1.872 | 0.397 |

#### qwen3.5-4b_fp32  (draft model: qwen_mtp)

Natural-text teacher-forced alpha_1: wiki=0.697 (n=16368), glaive=0.911 (n=4378), swe=0.890 (n=4430)

| domain | seqs | gen tok | verifier consist. | alpha_1 | cond. accept d1..d4 | tok/step k=1 | k=2 | k=3 | k=4 | n-gram tok/step k=2 | k=4 | k=8 | n-gram draft acc (k=4) |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| math | 12 | 2047 | 1.000 | 0.943 | 0.94 / 0.91 / 0.87 / 0.83 | 1.941 | 2.771 | 3.500 | 4.010 | 1.275 | 1.327 | 1.347 | 0.268 |
| glaive | 40 | 1920 | 1.000 | 0.926 | 0.93 / 0.88 / 0.86 / 0.85 | 1.922 | 2.722 | 3.320 | 3.830 | 1.265 | 1.319 | 1.348 | 0.346 |
| sum | 12 | 3072 | 1.000 | 0.863 | 0.86 / 0.81 / 0.77 / 0.76 | 1.847 | 2.507 | 2.927 | 3.246 | 1.213 | 1.256 | 1.274 | 0.243 |
| swe | 16 | 915 | 1.000 | 0.954 | 0.95 / 0.91 / 0.90 / 0.88 | 1.953 | 2.811 | 3.471 | 4.193 | 1.572 | 1.736 | 1.865 | 0.402 |

#### qwen3.5-4b_w4-gptq_a8_kv8  (draft model: qwen_mtp)

Natural-text teacher-forced alpha_1: wiki=0.678 (n=16368), glaive=0.902 (n=4378), swe=0.877 (n=4430)

| domain | seqs | gen tok | verifier consist. | alpha_1 | cond. accept d1..d4 | tok/step k=1 | k=2 | k=3 | k=4 | n-gram tok/step k=2 | k=4 | k=8 | n-gram draft acc (k=4) |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| math | 12 | 2103 | 0.996 | 0.939 | 0.94 / 0.89 / 0.85 / 0.81 | 1.929 | 2.739 | 3.435 | 3.934 | 1.273 | 1.323 | 1.343 | 0.270 |
| glaive | 40 | 1888 | 0.994 | 0.913 | 0.91 / 0.86 / 0.83 / 0.83 | 1.910 | 2.644 | 3.201 | 3.651 | 1.259 | 1.305 | 1.333 | 0.337 |
| sum | 12 | 3072 | 0.991 | 0.869 | 0.87 / 0.80 / 0.77 / 0.75 | 1.869 | 2.521 | 3.024 | 3.366 | 1.235 | 1.282 | 1.305 | 0.265 |
| swe | 16 | 950 | 0.995 | 0.938 | 0.94 / 0.90 / 0.88 / 0.86 | 1.927 | 2.733 | 3.447 | 4.038 | 1.564 | 1.720 | 1.853 | 0.392 |

#### qwen3.5-9b_fp32  (draft model: qwen_mtp)

Natural-text teacher-forced alpha_1: wiki=0.716 (n=16368), glaive=0.918 (n=4378), swe=0.900 (n=4430)

| domain | seqs | gen tok | verifier consist. | alpha_1 | cond. accept d1..d4 | tok/step k=1 | k=2 | k=3 | k=4 | n-gram tok/step k=2 | k=4 | k=8 | n-gram draft acc (k=4) |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| math | 12 | 2226 | 1.000 | 0.952 | 0.95 / 0.91 / 0.87 / 0.85 | 1.952 | 2.797 | 3.490 | 4.109 | 1.271 | 1.323 | 1.340 | 0.269 |
| glaive | 40 | 1612 | 1.000 | 0.934 | 0.93 / 0.91 / 0.86 / 0.88 | 1.931 | 2.750 | 3.450 | 3.951 | 1.290 | 1.353 | 1.379 | 0.352 |
| sum | 12 | 3072 | 1.000 | 0.881 | 0.88 / 0.83 / 0.79 / 0.80 | 1.871 | 2.570 | 3.090 | 3.461 | 1.201 | 1.235 | 1.253 | 0.240 |
| swe | 16 | 1106 | 1.000 | 0.952 | 0.95 / 0.91 / 0.90 / 0.88 | 1.949 | 2.764 | 3.479 | 4.026 | 1.589 | 1.775 | 1.916 | 0.416 |

#### qwen3.5-9b_w4-gptq_a8_kv8  (draft model: qwen_mtp)

Natural-text teacher-forced alpha_1: wiki=0.705 (n=16368), glaive=0.912 (n=4378), swe=0.890 (n=4430)

| domain | seqs | gen tok | verifier consist. | alpha_1 | cond. accept d1..d4 | tok/step k=1 | k=2 | k=3 | k=4 | n-gram tok/step k=2 | k=4 | k=8 | n-gram draft acc (k=4) |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| math | 12 | 2013 | 0.996 | 0.938 | 0.94 / 0.89 / 0.84 / 0.83 | 1.940 | 2.736 | 3.398 | 3.882 | 1.252 | 1.294 | 1.310 | 0.248 |
| glaive | 40 | 1725 | 0.999 | 0.933 | 0.93 / 0.91 / 0.86 / 0.87 | 1.929 | 2.750 | 3.392 | 3.929 | 1.285 | 1.350 | 1.378 | 0.338 |
| sum | 12 | 3072 | 0.995 | 0.880 | 0.88 / 0.82 / 0.78 / 0.76 | 1.872 | 2.584 | 3.055 | 3.435 | 1.206 | 1.242 | 1.255 | 0.239 |
| swe | 16 | 957 | 0.995 | 0.939 | 0.94 / 0.90 / 0.88 / 0.88 | 1.935 | 2.728 | 3.399 | 3.886 | 1.520 | 1.665 | 1.796 | 0.375 |

## GSM8K

| model | config | accuracy | n |
|---|---|---:|---:|
| qwen3.5-4b | `fp32` | 0.930 | 100 |
| qwen3.5-4b | `w4-gptq_a8_kv8` | 0.930 | 100 |
| qwen3.5-9b | `fp32` | 0.910 | 100 |
| qwen3.5-9b | `w4-gptq_a8_kv8` | 0.940 | 100 |
