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
                )

                if self.device.type == "cuda":
                    torch.cuda.synchronize()

            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            translated_text = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)[0].strip()

            peak_vram_mb = (
                _to_mb(torch.cuda.max_memory_allocated(0))
                if self.device.type == "cuda"
                else 0.0
            )

        return {
            "source_text": clean_text,
            "translated_text": translated_text,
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
            "load_time_s": self.load_time_s,
            "static_vram_mb": self.static_vram_mb,
            "total_vram_mb": total_vram_mb,
        }


translator_service = TranslatorService()