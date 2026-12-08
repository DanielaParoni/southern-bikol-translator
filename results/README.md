# Submission results and evidence

This folder contains copies of the completed evaluation evidence. The originals remain in the project’s Phase 4 locations.

## Evaluation

- `phase4_metrics_summary.json`: baseline and fine-tuned scores.
- `phase4_test_predictions.csv`: predictions on the held-out test split.
- `phase4_evaluation_report.md`: comparison and qualitative examples.

## Error analysis

- `phase4_error_analysis/phase4_error_analysis_report.md`
- `phase4_error_analysis/appendix_a_error_analysis.csv` (Appendix A)

## Latency benchmark

- `phase4_latency_analysis/benchmark_report.md`
- `phase4_latency_analysis/latency_summary.csv`
- `phase4_latency_analysis/latency_runs.csv` (raw measurements)
- `phase4_latency_analysis/benchmark_metadata.json`
- `phase4_latency_analysis/selected_validation_sentences.csv`

The benchmark used validation sentences; its metadata records the model/software revisions, hardware, timing boundaries, and measured run count.

## LoRA adapter export

The canonical exported adapter is in `../phase_2_deliverables/adapter/`; its weights are not duplicated here. The export includes `adapter_model.safetensors`, `adapter_config.json`, and tokenizer files. The Phase 2 training script exports the trained model with `save_pretrained(adapter)` and saves the tokenizer to the same directory. The configuration identifies `facebook/nllb-200-distilled-600M` as the base model and records LoRA rank 16, alpha 32, dropout 0.05, and `q_proj`/`v_proj` target modules.

The application loads the configured adapter from Hugging Face by default. The documented model repository is `https://huggingface.co/Krisnami/southern-bikol-tagalog-nllb-lora`; access may require authorization. The local adapter directory is available for inspection or authorized reuse.
