# Southern Catanduanes Bikol-to-Tagalog Translator

A neural machine translation project and web application for **Southern Catanduanes Bikol → Tagalog only**. Tagalog → Southern Bikol translation is not supported.

## Repository contents

- `app/` and `templates/`: FastAPI application and web interface.
- `data/`: submission copies of the cleaned parallel corpus and fixed dataset splits. The canonical Phase 1 files remain in `phase_1_deliverables/`.
- `results/`: submission copies of evaluation, error-analysis, and latency evidence. Original Phase 4 files remain at the repository root and in `phase4_error_analysis/` and `phase4_latency_analysis/`.
- `phase_1_deliverables/`: Phase 1 corpus, fixed splits, and data-preparation reports.
- `phase_2_deliverables/`: Phase 2 training artifacts, dataset, and exported LoRA adapter.
- `Phase1_Dataset_Preparation.ipynb` and `Phase_2_Model_Fine_Tuning_Cleaned.ipynb`: project notebooks.
- `phase4_evaluate.py`: Phase 4 evaluation script. The completed metrics and predictions are included in `results/`; evaluation is not run by the web application.

## Dataset

The finalized corpus contains 1,511 parallel sentence pairs:

| Split | Pairs |
|---|---:|
| Training | 1,058 |
| Validation | 227 |
| Test | 226 |

Use the prepared splits as-is. Submission copies are in `data/`; the original Phase 1 files are in `phase_1_deliverables/`. See [data/README.md](data/README.md) for the file mapping.

## Install and run the web application

The deployment environment was verified with Python 3.10.12. The root `requirements.txt` pins the direct runtime package versions from that environment. PyTorch's release is pinned, but its wheel must match the computer's operating system, architecture, and CUDA support.

For the benchmark's Linux CUDA 12.6 environment:
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

For another operating system or CUDA configuration, use the [official PyTorch installation selector](https://pytorch.org/get-started/locally/) to choose the PyTorch 2.6.0 command for that machine, install that wheel in the environment first, then install `requirements.txt`. The `torch==2.6.0` requirement accepts the platform-specific 2.6.0 build; the CUDA 12.6 command above is only for reproducing the recorded benchmark environment. A CPU build can run the app, but it does not reproduce the benchmark hardware or timings.

The application loads the base model `facebook/nllb-200-distilled-600M` and the LoRA adapter `Krisnami/southern-bikol-tagalog-nllb-lora` from Hugging Face when it starts. The adapter repository may require authorized access. If needed, provide a Hugging Face access token through an untracked `.env` file (`HF_TOKEN=...`) or the `HF_TOKEN` environment variable. Never commit tokens.

The defaults can be overridden with `BASE_MODEL_ID`, `LORA_ADAPTER_ID`, and `LORA_REVISION`. The application currently defaults to the adapter revision pinned in `app/model_service.py`. The exported local adapter and its configuration/tokenizer files are in `phase_2_deliverables/adapter/`; export and evidence details are in [results/README.md](results/README.md).

Optionally set `TRANSLATOR_DB_PATH` to choose a local SQLite database file instead of the default `translator.db` in the repository root. For example:

```bash
export TRANSLATOR_DB_PATH="$HOME/southern-bikol-translator.db"
```

The path must be non-empty, and its parent directory must already exist. Local database files are ignored by Git.

Start the app from the repository root with:

```bash
uvicorn app.main:app --reload
```

The model is loaded during application startup. The web interface is at `http://127.0.0.1:8000/`; the health endpoint is `/api/health`. Only Southern Catanduanes Bikol → Tagalog is supported by the translation API.

## Training

The standalone Phase 2 training script is `phase_2_deliverables/source_code/train.py`. Its setup, CUDA requirement, and invocation are documented in [phase_2_deliverables/source_code/README.md](phase_2_deliverables/source_code/README.md). Its separate `requirements.txt` is for Phase 2 training; the root `requirements.txt` is for running the application. Training is not required to use the exported adapter or review the completed evidence.

The deployment and training dependency sets intentionally differ. Deployment uses Transformers 4.46.3 and PEFT 0.21.3, matching the completed benchmark environment. Phase 2 training uses Transformers 4.49.0, PEFT 0.14.0, Datasets 3.3.2, Accelerate 1.4.0, and bitsandbytes 0.50.2 as specified in its nested requirements file. Keep these environments separate; the benchmark results were not produced with the Phase 2 training package versions.

## Evaluation and submission evidence

Submission copies are organized under `results/`:

- Baseline and fine-tuned metrics, test predictions, and the Phase 4 evaluation report.
- Phase 4 error-analysis report and Appendix A.
- Phase 4 latency benchmark report, summary, raw measurements, selected validation sentences, and benchmark metadata.

The canonical source reports remain in `phase4_evaluation_report.md`, `phase4_metrics_summary.json`, `phase4_test_predictions.csv`, `phase4_error_analysis/`, and `phase4_latency_analysis/`. See [results/README.md](results/README.md) for the submission file map and adapter export details.
