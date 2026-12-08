# Phase 4 inference-latency benchmark

- Completed (UTC): 2026-12-07T13:35:49.772386+00:00
- Status: COMPLETED
- GPU: NVIDIA GeForce RTX 2050
- Model: `facebook/nllb-200-distilled-600M` at `f8d333a098d19b4fd9a8b18f94170487ad3f821d`
- Adapter: `Krisnami/southern-bikol-tagalog-nllb-lora` at `a69ada419aec1a4ade98cd8288856d2f847fe6b7`
- Precision / batch / beams / max length: FP16 / 1 / 4 / 128
- Model plus adapter loading time (seconds): 7.17
- Initial pre-benchmark free VRAM (MiB): 3299.7
- Peak allocated VRAM during measured runs (MiB): 1235.01
- Timed generation runs: 54

## Token-length groups

| Tokens | Sentences | Runs | Mean ms | Median ms | Min ms | Max ms | P95 ms | <300 ms | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1-10 | 4 | 12 | 608.89 | 605.35 | 526.5 | 705.49 | 705.49 | 0 (0.0%) | AVAILABLE |
| 11-20 | 5 | 15 | 1062.03 | 1011.64 | 902.11 | 1566.82 | 1566.82 | 0 (0.0%) | AVAILABLE |
| 21-30 | 5 | 15 | 1508.7 | 1446.32 | 1273.03 | 1828.57 | 1828.57 | 0 (0.0%) | AVAILABLE |
| 31-128 | 4 | 12 | 1532.34 | 1441.44 | 1265.4 | 2025.39 | 2025.39 | 0 (0.0%) | AVAILABLE |
| Overall | 18 | 54 | 1189.92 | 1269.21 | 526.5 | 2025.39 | 1828.57 | 0 (0.0%) | AVAILABLE |

## Selected validation sentences

| Sentence ID | Validation data row | Tokens | Group |
|---|---:|---:|---|
| TG-PDN-1108 | 1 | 21 | 21-30 |
| TG-PDN-0378 | 2 | 24 | 21-30 |
| TG-PDN-0706 | 3 | 17 | 11-20 |
| TG-PDN-0742 | 4 | 14 | 11-20 |
| TG-PDN-0501 | 5 | 27 | 21-30 |
| TG-PDN-0325 | 6 | 18 | 11-20 |
| TG-PDN-0726 | 7 | 23 | 21-30 |
| TG-PDN-0275 | 8 | 25 | 21-30 |
| TG-PDN-0116 | 9 | 18 | 11-20 |
| TG-PDN-1225 | 10 | 16 | 11-20 |
| TG-PDN-0733 | 47 | 9 | 1-10 |
| TG-PDN-0262 | 49 | 36 | 31-128 |
| TG-PDN-0720 | 55 | 9 | 1-10 |
| TG-PDN-0995 | 89 | 31 | 31-128 |
| TG-PDN-0272 | 105 | 31 | 31-128 |
| TG-PDN-0307 | 111 | 10 | 1-10 |
| TG-PDN-0576 | 131 | 31 | 31-128 |
| TG-PDN-0615 | 196 | 10 | 1-10 |

## Validation sentence availability

| Tokens | Available distinct sentences | Requested | Shortage |
|---|---:|---:|---:|
| 1-10 | 4 | 5 | 1 |
| 11-20 | 5 | 5 | 0 |
| 21-30 | 5 | 5 | 0 |
| 31-128 | 4 | 5 | 1 |

Every configured group had at least one eligible validation sentence; the 1–10 and 31–128 groups had only four distinct eligible sentences each, so their requested five-sentence samples were short by one.

## Method and interpretation

Only `phase_2_deliverables/dataset/validation.csv` was used; the held-out test split was not read. Token counts are the number of tokenizer `input_ids` after truncation at 128, including special tokens. The source tokenizer uses the deployed `tgl_Latn` language proxy. Sentences were tokenized and transferred to CUDA before timing.

A single initial generation warm-up was not measured. Each selected sentence then received three measured runs. CUDA was synchronized immediately before starting the monotonic timer and immediately after `model.generate()` completed. Timing excludes model loading, tokenization, host-to-device transfer, decoding, HTTP, and database work. Generation used one input at a time, FP16, 4 beams, forced Tagalog BOS, and `max_length=128`.

P95 uses the nearest-rank method. The threshold is strictly below 300 ms. These results describe this hardware/software/model configuration and validation sample; they do not establish translation quality or generalize to other hardware, text distributions, or request-level service latency.

The 300 ms comparison is generation-only and should not be conflated with the API's broader service-latency field or end-to-end HTTP response time.

Raw measurements: `latency_runs.csv`. Exact environment and timing details: `benchmark_metadata.json`.
