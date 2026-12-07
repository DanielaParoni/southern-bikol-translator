# Southern Catanduanes Bikol <-> Tagalog NMT System

Neural machine translation (NMT) system and web application translating between **Southern Catanduanes Bikol** (San Miguel & mid-south varieties) and **Tagalog**, developed by **Group 1**.

## Repository Structure

- `app/` & `templates/`: Web application backend and UI with real-time latency (ms) and VRAM telemetry.
- `Group1_Phase1.xlsx`: Curated parallel corpus for Southern Catanduanes Bikol and Tagalog.
- `Phase1_Dataset_Preparation.ipynb` & `phase1_deliverables/`: Data cleaning, splits (1,058 / 226 / 226), and SHA-256 dataset fingerprint.
- `Phase_2_Model_Fine_Tuning_Cleaned.ipynb` & `phase2_deliverables/`: LoRA fine-tuning pipeline, best checkpoint (`checkpoint-1072`), smoke tests, and `run_manifest.json`.
- `phase2_benchmark.py`: GPU inference benchmark comparing FP16 vs. INT8 precision.

## Quick Start

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```
