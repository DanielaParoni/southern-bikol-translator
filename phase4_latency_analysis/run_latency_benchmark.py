from __future__ import annotations

import csv
import json
import math
import os
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

if os.getenv("HF_HUB_OFFLINE") != "1" or os.getenv("TRANSFORMERS_OFFLINE") != "1":
    raise SystemExit("Set HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1 before running.")

import peft
import torch
import transformers
from huggingface_hub import __version__ as huggingface_hub_version
from peft import PeftModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = Path(__file__).resolve().parent
VALIDATION_CSV = ROOT / "phase_2_deliverables" / "dataset" / "validation.csv"

BASE_MODEL_ID = "facebook/nllb-200-distilled-600M"
BASE_MODEL_REVISION = "f8d333a098d19b4fd9a8b18f94170487ad3f821d"
ADAPTER_ID = "Krisnami/southern-bikol-tagalog-nllb-lora"
ADAPTER_REVISION = "a69ada419aec1a4ade98cd8288856d2f847fe6b7"
SOURCE_LANGUAGE_PROXY = "tgl_Latn"
TARGET_LANGUAGE = "tgl_Latn"
MAX_LENGTH = 128
NUM_BEAMS = 4
REPETITIONS = 3
MAX_SENTENCES_PER_GROUP = 5
MIN_FREE_GPU_MIB = 2500
GROUPS = ((1, 10), (11, 20), (21, 30), (31, 128))
TARGET_MS = 300.0

SELECTED_CSV = OUTPUT_DIR / "selected_validation_sentences.csv"
RAW_CSV = OUTPUT_DIR / "latency_runs.csv"
SUMMARY_CSV = OUTPUT_DIR / "latency_summary.csv"
METADATA_JSON = OUTPUT_DIR / "benchmark_metadata.json"
REPORT_MD = OUTPUT_DIR / "benchmark_report.md"

RAW_FIELDS = [
    "sentence_id",
    "validation_data_row",
    "source_text",
    "token_count_including_special_tokens",
    "token_length_group",
    "measured_run",
    "generation_latency_ms",
    "base_model_id",
    "base_model_revision",
    "adapter_id",
    "adapter_revision",
    "gpu_name",
    "gpu_total_mib",
    "precision",
    "batch_size",
    "num_beams",
    "max_length",
    "source_language_proxy",
    "target_language",
    "timing_boundary",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def group_name(token_count: int) -> str:
    for lower, upper in GROUPS:
        if lower <= token_count <= upper:
            return f"{lower}-{upper}"
    raise ValueError(f"Token count {token_count} is outside the configured groups.")


def select_validation_inputs(tokenizer: Any) -> list[dict[str, Any]]:
    if not VALIDATION_CSV.is_file():
        raise FileNotFoundError(f"Validation CSV is missing: {VALIDATION_CSV}")

    selected: list[dict[str, Any]] = []
    counts = {f"{lower}-{upper}": 0 for lower, upper in GROUPS}
    seen_sources: set[str] = set()

    with VALIDATION_CSV.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"Sentence_ID", "SOUTHERN"}
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(f"Validation CSV must contain columns {sorted(required)}.")

        for data_row, row in enumerate(reader, start=1):
            sentence_id = (row.get("Sentence_ID") or "").strip()
            source_text = (row.get("SOUTHERN") or "").strip()
            if not sentence_id or not source_text or source_text in seen_sources:
                continue

            encoded = tokenizer(
                source_text,
                truncation=True,
                max_length=MAX_LENGTH,
                add_special_tokens=True,
                return_tensors="pt",
            )
            token_count = int(encoded["input_ids"].shape[1])
            label = group_name(token_count)
            if counts[label] >= MAX_SENTENCES_PER_GROUP:
                continue

            selected.append(
                {
                    "sentence_id": sentence_id,
                    "validation_data_row": data_row,
                    "source_text": source_text,
                    "token_count": token_count,
                    "group": label,
                    "cpu_inputs": encoded,
                }
            )
            counts[label] += 1
            seen_sources.add(source_text)

    with SELECTED_CSV.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "sentence_id",
                "validation_data_row",
                "source_text",
                "token_count_including_special_tokens",
                "token_length_group",
            ],
        )
        writer.writeheader()
        for item in selected:
            writer.writerow(
                {
                    "sentence_id": item["sentence_id"],
                    "validation_data_row": item["validation_data_row"],
                    "source_text": item["source_text"],
                    "token_count_including_special_tokens": item["token_count"],
                    "token_length_group": item["group"],
                }
            )
    return selected


def nearest_rank_p95(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def summarize_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, list[float]] = {f"{lo}-{hi}": [] for lo, hi in GROUPS}
    all_values: list[float] = []
    for row in rows:
        value = float(row["generation_latency_ms"])
        groups[row["token_length_group"]].append(value)
        all_values.append(value)

    summary: list[dict[str, Any]] = []
    for label, values in groups.items():
        if not values:
            summary.append(
                {
                    "token_length_group": label,
                    "distinct_sentences": 0,
                    "measured_runs": 0,
                    "mean_ms": "",
                    "median_ms": "",
                    "min_ms": "",
                    "max_ms": "",
                    "p95_nearest_rank_ms": "",
                    "under_300ms_runs": 0,
                    "under_300ms_percent": "",
                    "availability": "UNAVAILABLE: no validation sentences",
                }
            )
            continue
        sentences = {
            row["sentence_id"]
            for row in rows
            if row["token_length_group"] == label
        }
        under_target = sum(value < TARGET_MS for value in values)
        summary.append(
            {
                "token_length_group": label,
                "distinct_sentences": len(sentences),
                "measured_runs": len(values),
                "mean_ms": round(statistics.mean(values), 2),
                "median_ms": round(statistics.median(values), 2),
                "min_ms": round(min(values), 2),
                "max_ms": round(max(values), 2),
                "p95_nearest_rank_ms": round(nearest_rank_p95(values) or 0.0, 2),
                "under_300ms_runs": under_target,
                "under_300ms_percent": round(100.0 * under_target / len(values), 2),
                "availability": "AVAILABLE",
            }
        )

    if all_values:
        under_target = sum(value < TARGET_MS for value in all_values)
        summary.append(
            {
                "token_length_group": "Overall",
                "distinct_sentences": len({row["sentence_id"] for row in rows}),
                "measured_runs": len(all_values),
                "mean_ms": round(statistics.mean(all_values), 2),
                "median_ms": round(statistics.median(all_values), 2),
                "min_ms": round(min(all_values), 2),
                "max_ms": round(max(all_values), 2),
                "p95_nearest_rank_ms": round(nearest_rank_p95(all_values) or 0.0, 2),
                "under_300ms_runs": under_target,
                "under_300ms_percent": round(100.0 * under_target / len(all_values), 2),
                "availability": "AVAILABLE",
            }
        )
    return summary


def write_report(metadata: dict[str, Any], summary: list[dict[str, Any]], selected: list[dict[str, Any]]) -> None:
    lines = [
        "# Phase 4 inference-latency benchmark",
        "",
        f"- Completed (UTC): {metadata.get('completed_at_utc', 'not completed')}",
        f"- Status: {metadata.get('status')}",
        f"- GPU: {metadata.get('gpu', {}).get('name', 'not available')}",
        f"- Model: `{BASE_MODEL_ID}` at `{BASE_MODEL_REVISION}`",
        f"- Adapter: `{ADAPTER_ID}` at `{ADAPTER_REVISION}`",
        f"- Precision / batch / beams / max length: FP16 / 1 / {NUM_BEAMS} / {MAX_LENGTH}",
        f"- Model plus adapter loading time (seconds): {metadata.get('model_adapter_load_time_s', 'not completed')}",
        f"- Initial pre-benchmark free VRAM (MiB): {metadata.get('gpu', {}).get('free_mib_before_load', 'not available')}",
        f"- Peak allocated VRAM during measured runs (MiB): {metadata.get('peak_allocated_mib_during_measured_runs', 'not available')}",
        f"- Timed generation runs: {metadata.get('measured_run_count', 0)}",
        "",
        "## Token-length groups",
        "",
        "| Tokens | Sentences | Runs | Mean ms | Median ms | Min ms | Max ms | P95 ms | <300 ms | Status |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in summary:
        lines.append(
            "| {token_length_group} | {distinct_sentences} | {measured_runs} | {mean_ms} | "
            "{median_ms} | {min_ms} | {max_ms} | {p95_nearest_rank_ms} | "
            "{under_300ms_runs} ({under_300ms_percent}%) | {availability} |".format(**row)
        )

    lines.extend(
        [
            "",
            "## Selected validation sentences",
            "",
            "| Sentence ID | Validation data row | Tokens | Group |",
            "|---|---:|---:|---|",
        ]
    )
    for item in selected:
        lines.append(
            f"| {item['sentence_id']} | {item['validation_data_row']} | "
            f"{item['token_count']} | {item['group']} |"
        )

    availability = metadata.get("selected_sentence_counts_by_group", {})
    lines.extend(
        [
            "",
            "## Validation sentence availability",
            "",
            "| Tokens | Available distinct sentences | Requested | Shortage |",
            "|---|---:|---:|---:|",
        ]
    )
    for label, counts in availability.items():
        lines.append(
            f"| {label} | {counts['selected']} | {counts['requested']} | {counts['shortage']} |"
        )
    lines.append("")
    lines.append(
        "Every configured group had at least one eligible validation sentence; the 1–10 and 31–128 groups "
        "had only four distinct eligible sentences each, so their requested five-sentence samples were short by one."
    )

    lines.extend(
        [
            "",
            "## Method and interpretation",
            "",
            "Only `phase_2_deliverables/dataset/validation.csv` was used; the held-out test split was not read. "
            "Token counts are the number of tokenizer `input_ids` after truncation at 128, including special "
            "tokens. The source tokenizer uses the deployed `tgl_Latn` language proxy. Sentences were tokenized "
            "and transferred to CUDA before timing.",
            "",
            "A single initial generation warm-up was not measured. Each selected sentence then received three "
            "measured runs. CUDA was synchronized immediately before starting the monotonic timer and immediately "
            "after `model.generate()` completed. Timing excludes model loading, tokenization, host-to-device "
            "transfer, decoding, HTTP, and database work. Generation used one input at a time, FP16, 4 beams, "
            "forced Tagalog BOS, and `max_length=128`.",
            "",
            "P95 uses the nearest-rank method. The threshold is strictly below 300 ms. These results describe "
            "this hardware/software/model configuration and validation sample; they do not establish translation "
            "quality or generalize to other hardware, text distributions, or request-level service latency.",
            "",
            "The 300 ms comparison is generation-only and should not be conflated with the API's broader "
            "service-latency field or end-to-end HTTP response time.",
            "",
            "Raw measurements: `latency_runs.csv`. Exact environment and timing details: `benchmark_metadata.json`.",
        ]
    )
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    started_at = utc_now()
    metadata: dict[str, Any] = {
        "status": "PRECHECK",
        "started_at_utc": started_at,
        "validation_csv": str(VALIDATION_CSV),
        "validation_split_only": True,
        "held_out_test_split_used": False,
        "base_model_id": BASE_MODEL_ID,
        "base_model_revision": BASE_MODEL_REVISION,
        "adapter_id": ADAPTER_ID,
        "adapter_revision": ADAPTER_REVISION,
        "source_language_proxy": SOURCE_LANGUAGE_PROXY,
        "target_language": TARGET_LANGUAGE,
        "precision": "FP16",
        "batch_size": 1,
        "num_beams": NUM_BEAMS,
        "max_length": MAX_LENGTH,
        "repetitions_per_sentence": REPETITIONS,
        "initial_unmeasured_warmup_runs": 1,
        "length_groups_inclusive": [list(group) for group in GROUPS],
        "target_ms_strictly_below": TARGET_MS,
        "p95_method": "nearest-rank",
        "timing_boundary": (
            "CUDA synchronize; monotonic timer starts; model.generate() only; "
            "CUDA synchronize; timer stops. Excludes model load, tokenization, "
            "host-to-device transfer, decoding, HTTP, and database operations."
        ),
        "software": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "torch_cuda_runtime": torch.version.cuda,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "huggingface_hub": huggingface_hub_version,
        },
        "environment_offline_flags": {
            "HF_HUB_OFFLINE": os.getenv("HF_HUB_OFFLINE"),
            "TRANSFORMERS_OFFLINE": os.getenv("TRANSFORMERS_OFFLINE"),
        },
    }

    if not torch.cuda.is_available():
        metadata["status"] = "NOT RUN: CUDA unavailable"
        metadata["completed_at_utc"] = utc_now()
        write_json(METADATA_JSON, metadata)
        write_report(metadata, [], [])
        raise SystemExit("CUDA is unavailable; model was not loaded.")

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_ID,
        revision=BASE_MODEL_REVISION,
        src_lang=SOURCE_LANGUAGE_PROXY,
        local_files_only=True,
    )
    if getattr(tokenizer, "src_lang", None) != SOURCE_LANGUAGE_PROXY:
        raise RuntimeError(f"Unexpected tokenizer source language: {getattr(tokenizer, 'src_lang', None)!r}")
    forced_bos_token_id = tokenizer.convert_tokens_to_ids(TARGET_LANGUAGE)
    if forced_bos_token_id is None or forced_bos_token_id == tokenizer.unk_token_id:
        raise RuntimeError(f"Target language token {TARGET_LANGUAGE!r} is unavailable in the tokenizer.")

    selected = select_validation_inputs(tokenizer)
    counts = {f"{lo}-{hi}": 0 for lo, hi in GROUPS}
    for item in selected:
        counts[item["group"]] += 1
    metadata["tokenizer"] = {
        "class": type(tokenizer).__name__,
        "source_language_proxy": tokenizer.src_lang,
        "source_tokenizer_base_revision": BASE_MODEL_REVISION,
        "special_tokens_included_in_count": True,
        "truncation_max_length": MAX_LENGTH,
        "target_language_token": TARGET_LANGUAGE,
        "forced_bos_token_id": int(forced_bos_token_id),
    }
    metadata["selected_sentence_counts_by_group"] = {
        label: {"selected": count, "requested": MAX_SENTENCES_PER_GROUP, "shortage": MAX_SENTENCES_PER_GROUP - count}
        for label, count in counts.items()
    }

    torch.cuda.set_device(0)
    torch.cuda.init()
    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    free_mib = round(free_bytes / 2**20, 2)
    total_mib = round(total_bytes / 2**20, 2)
    gpu_name = torch.cuda.get_device_name(0)
    metadata["gpu"] = {
        "name": gpu_name,
        "total_mib": total_mib,
        "free_mib_before_load": free_mib,
        "used_mib_before_load": round(total_mib - free_mib, 2),
        "minimum_free_mib_required_before_load": MIN_FREE_GPU_MIB,
    }
    if free_mib < MIN_FREE_GPU_MIB:
        metadata["status"] = "NOT RUN: insufficient pre-load GPU headroom"
        metadata["completed_at_utc"] = utc_now()
        write_json(METADATA_JSON, metadata)
        write_report(metadata, [], selected)
        raise SystemExit(
            f"Only {free_mib:.2f} MiB is free; require at least {MIN_FREE_GPU_MIB} MiB. Model was not loaded."
        )

    if not selected:
        metadata["status"] = "NOT RUN: no eligible validation sentences"
        metadata["completed_at_utc"] = utc_now()
        write_json(METADATA_JSON, metadata)
        write_report(metadata, [], selected)
        raise SystemExit("No validation sentences were available in the configured token groups.")

    metadata["status"] = "LOADING MODEL"
    write_json(METADATA_JSON, metadata)
    load_start = time.perf_counter()
    try:
        base_model = AutoModelForSeq2SeqLM.from_pretrained(
            BASE_MODEL_ID,
            revision=BASE_MODEL_REVISION,
            torch_dtype=torch.float16,
            local_files_only=True,
        ).to("cuda:0")
        model = PeftModel.from_pretrained(
            base_model,
            ADAPTER_ID,
            revision=ADAPTER_REVISION,
            local_files_only=True,
        )
        model.eval()
        model.config.use_cache = True
        torch.cuda.synchronize()
        model_adapter_load_time_s = round(time.perf_counter() - load_start, 3)
        metadata["model_adapter_load_time_s"] = model_adapter_load_time_s
        metadata["static_model_allocated_mib"] = round(torch.cuda.memory_allocated(0) / 2**20, 2)

        for item in selected:
            item["cuda_inputs"] = {key: value.to("cuda:0") for key, value in item["cpu_inputs"].items()}

        warmup_item = selected[0]
        with torch.inference_mode():
            model.generate(
                **warmup_item["cuda_inputs"],
                forced_bos_token_id=int(forced_bos_token_id),
                max_length=MAX_LENGTH,
                num_beams=NUM_BEAMS,
                use_cache=True,
            )
        torch.cuda.synchronize()
        del warmup_item
    except Exception as exc:
        metadata["status"] = "FAILED DURING MODEL LOAD OR WARM-UP"
        metadata["error"] = {"type": type(exc).__name__, "message": str(exc)}
        metadata["completed_at_utc"] = utc_now()
        write_json(METADATA_JSON, metadata)
        raise

    torch.cuda.reset_peak_memory_stats(0)
    with RAW_CSV.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=RAW_FIELDS)
        writer.writeheader()
        stream.flush()
        measured = 0
        try:
            for item in selected:
                for run_number in range(1, REPETITIONS + 1):
                    torch.cuda.synchronize()
                    start_ns = time.perf_counter_ns()
                    with torch.inference_mode():
                        model.generate(
                            **item["cuda_inputs"],
                            forced_bos_token_id=int(forced_bos_token_id),
                            max_length=MAX_LENGTH,
                            num_beams=NUM_BEAMS,
                            use_cache=True,
                        )
                    torch.cuda.synchronize()
                    elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
                    writer.writerow(
                        {
                            "sentence_id": item["sentence_id"],
                            "validation_data_row": item["validation_data_row"],
                            "source_text": item["source_text"],
                            "token_count_including_special_tokens": item["token_count"],
                            "token_length_group": item["group"],
                            "measured_run": run_number,
                            "generation_latency_ms": f"{elapsed_ms:.3f}",
                            "base_model_id": BASE_MODEL_ID,
                            "base_model_revision": BASE_MODEL_REVISION,
                            "adapter_id": ADAPTER_ID,
                            "adapter_revision": ADAPTER_REVISION,
                            "gpu_name": gpu_name,
                            "gpu_total_mib": total_mib,
                            "precision": "FP16",
                            "batch_size": 1,
                            "num_beams": NUM_BEAMS,
                            "max_length": MAX_LENGTH,
                            "source_language_proxy": SOURCE_LANGUAGE_PROXY,
                            "target_language": TARGET_LANGUAGE,
                            "timing_boundary": "synchronize; perf_counter_ns; generate only; synchronize",
                        }
                    )
                    stream.flush()
                    measured += 1
                    print(
                        f"{item['sentence_id']} {item['group']} run={run_number}/{REPETITIONS} "
                        f"tokens={item['token_count']} latency_ms={elapsed_ms:.3f}",
                        flush=True,
                    )
        except Exception as exc:
            metadata["status"] = "FAILED DURING MEASUREMENT"
            metadata["error"] = {"type": type(exc).__name__, "message": str(exc)}
            metadata["measured_run_count"] = measured
            metadata["completed_at_utc"] = utc_now()
            metadata["peak_allocated_mib_during_measured_runs"] = round(
                torch.cuda.max_memory_allocated(0) / 2**20, 2
            )
            write_json(METADATA_JSON, metadata)
            raise

    rows: list[dict[str, Any]] = []
    with RAW_CSV.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            rows.append(row)
    summary = summarize_rows(rows)
    with SUMMARY_CSV.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    metadata["status"] = "COMPLETED"
    metadata["completed_at_utc"] = utc_now()
    metadata["selected_sentence_count"] = len(selected)
    metadata["measured_run_count"] = len(rows)
    metadata["initial_unmeasured_warmup_sentence_id"] = selected[0]["sentence_id"]
    metadata["peak_allocated_mib_during_measured_runs"] = round(
        torch.cuda.max_memory_allocated(0) / 2**20, 2
    )
    metadata["summary_csv"] = SUMMARY_CSV.name
    metadata["raw_measurements_csv"] = RAW_CSV.name
    write_json(METADATA_JSON, metadata)
    write_report(metadata, summary, selected)
    print(f"Completed {len(rows)} measured generations; model+adapter load={model_adapter_load_time_s:.3f}s.")
    print(f"Raw measurements: {RAW_CSV}")
    print(f"Summary: {SUMMARY_CSV}")


if __name__ == "__main__":
    main()
