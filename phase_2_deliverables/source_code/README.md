# Phase 2 — Model Fine-Tuning and PEFT Optimization

## Project

Southern Catanduanes Bikol to Tagalog
Neural Machine Translation

## Base Model

facebook/nllb-200-distilled-600M

## Training Configuration

- Method: LoRA
- Rank: 16
- Alpha: 32
- Dropout: 0.05
- Target modules: q_proj and v_proj
- Learning rate: 3e-4
- Configured epochs: 20
- Optimizer: AdamW
- Scheduler: Linear
- Warmup ratio: 0.05
- Batch size: 4
- Gradient accumulation: 4
- Maximum sequence length: 128
- Random seed: 42

## Dataset

- Training: 1,058 sentence pairs
- Validation: 227 sentence pairs
- Testing: 226 sentence pairs
- Total: 1,511 sentence pairs

The finalized Phase 1 dataset splits must be used
without modification or resplitting.

The standalone training script performs basic
integrity checks. Full normalized and near-duplicate
leakage checks are documented in the Phase 1
and Phase 2 notebooks.

## Installation

Install a CUDA-compatible PyTorch version first.

Then install the remaining dependencies:

    pip install -r requirements.txt

## Reproduce Training

    python train.py --dataset-dir ../dataset --output-dir ./new_run

A CUDA-compatible GPU is required.

Use a separate output directory to avoid modifying
the original training results.

## Benchmarking

    python phase2_benchmark.py .. FP16

    python phase2_benchmark.py .. INT8

The benchmark uses five validation sentences
with five timed generations per sentence.

## Visualization

    python visualize_results.py --run-dir ..

The original exported run directory must contain
the training history, combined benchmark report,
configuration, and dataset split summary.

## Model Repository

https://huggingface.co/Krisnami/southern-bikol-tagalog-nllb-lora

The model repository may require authorized access.

## Important Notes

Southern Bikol has no dedicated NLLB language tag.
The Tagalog language tag is used as a source proxy.

The held-out test dataset is reserved for Phase 4
evaluation and is not used during model training.

The standalone scripts were extracted from the
Phase 2 notebook for reproducibility.
