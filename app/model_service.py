import math
import os
import threading
import time
from typing import Any, Dict

import torch
from dotenv import load_dotenv
from peft import PeftModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

load_dotenv()


def _to_mb(bytes_val: int) -> float:
    return round(bytes_val / (1024 ** 2), 2)


class TranslatorService:
    def __init__(self) -> None:
        self.hf_token = os.getenv("HF_TOKEN")
        self.base_model_id = os.getenv("BASE_MODEL_ID", "facebook/nllb-200-distilled-600M")
        self.lora_adapter_id = os.getenv("LORA_ADAPTER_ID", "Krisnami/southern-bikol-tagalog-nllb-lora")
        self.lora_revision = os.getenv("LORA_REVISION", "a69ada419aec1a4ade98cd8288856d2f847fe6b7")
        self.src_lang_proxy = "tgl_Latn"
        self.tgt_lang = "tgl_Latn"
        self.max_length = 128

        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self._lock = threading.Lock()

        self.tokenizer = None
        self.model = None
        self.forced_bos_id = None
        self.load_time_s = 0.0
        self.static_vram_mb = 0.0
        self.gpu_name = "CPU"

    def load(self) -> None:
        if self.model is not None:
            return

        if self.device.type == "cuda":
            torch.cuda.set_device(0)
            torch.zeros(1, device="cuda:0")
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(0)
            self.gpu_name = torch.cuda.get_device_name(0)

        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.base_model_id,
            src_lang=self.src_lang_proxy,
            token=self.hf_token,
        )
        base_model = AutoModelForSeq2SeqLM.from_pretrained(
            self.base_model_id,
            torch_dtype=self.dtype,
            token=self.hf_token,
        ).to(self.device)

        self.model = PeftModel.from_pretrained(
            base_model,
            self.lora_adapter_id,
            revision=self.lora_revision,
            token=self.hf_token,
        )
        self.model.eval()
        self.forced_bos_id = self.tokenizer.convert_tokens_to_ids(self.tgt_lang)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
            self.static_vram_mb = _to_mb(torch.cuda.memory_allocated(0))

        self.load_time_s = round(time.perf_counter() - t0, 2)

        # Warm-up pass so first user request avoids CUDA kernel initialization overhead
        self.translate("Marhay na aga.", num_beams=1)

    def _compute_confidence(self, outputs: Any) -> float:
        """Return uncalibrated token confidence, not translation accuracy; invalid scores yield 0.0."""
        if not getattr(outputs, "scores", None):
            return 0.0
        beam_indices = getattr(outputs, "beam_indices", None)
        transition_scores = self.model.compute_transition_scores(
            outputs.sequences,
            outputs.scores,
            beam_indices=beam_indices,
            normalize_logits=True,
        )
        seq_tokens = outputs.sequences[0, -transition_scores.shape[1]:]
        special_ids = set(self.tokenizer.all_special_ids)
        if self.forced_bos_id is not None:
            special_ids.add(int(self.forced_bos_id))

        valid_log_probs = []
        for tok_id, log_prob in zip(seq_tokens.tolist(), transition_scores[0].tolist()):
            if int(tok_id) in special_ids:
                continue
            if not math.isfinite(log_prob):
                return 0.0
            valid_log_probs.append(log_prob)

        if not valid_log_probs:
            return 0.0
        mean_log_prob = sum(valid_log_probs) / len(valid_log_probs)
        confidence = math.exp(mean_log_prob)
        return round(max(0.0, min(1.0, confidence)), 4)

    def translate(self, text: str, num_beams: int = 4) -> Dict[str, Any]:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Translation model is not loaded.")

        clean_text = text.strip()
        with self._lock:
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(0)
                torch.cuda.synchronize()

            start = time.perf_counter()
            with torch.inference_mode():
                inputs = self.tokenizer(
                    clean_text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=self.max_length,
                ).to(self.device)

                outputs = self.model.generate(
                    **inputs,
                    forced_bos_token_id=self.forced_bos_id,
                    max_length=self.max_length,
                    num_beams=num_beams,
                    return_dict_in_generate=True,
                    output_scores=True,
                )

                translated_text = self.tokenizer.batch_decode(
                    outputs.sequences, skip_special_tokens=True
                )[0].strip()
                confidence_score = self._compute_confidence(outputs)

                if self.device.type == "cuda":
                    torch.cuda.synchronize()

            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

            peak_vram_mb = (
                _to_mb(torch.cuda.max_memory_allocated(0))
                if self.device.type == "cuda"
                else 0.0
            )

        return {
            "source_text": clean_text,
            "translated_text": translated_text,
            "confidence_score": confidence_score,
            "num_beams": num_beams,
            "latency_ms": latency_ms,
            "peak_vram_mb": peak_vram_mb,
        }

    def health_info(self) -> Dict[str, Any]:
        total_vram_mb = (
            _to_mb(torch.cuda.get_device_properties(0).total_memory)
            if self.device.type == "cuda"
            else 0.0
        )
        return {
            "status": "ready" if self.model is not None else "loading",
            "device": self.gpu_name,
            "precision": "FP16" if self.dtype == torch.float16 else "FP32",
            "base_model": self.base_model_id,
            "lora_adapter": self.lora_adapter_id,
            "lora_revision": self.lora_revision,
            "load_time_s": self.load_time_s,
            "static_vram_mb": self.static_vram_mb,
            "total_vram_mb": total_vram_mb,
        }


translator_service = TranslatorService()
