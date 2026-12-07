import os
import time
import torch
from dotenv import load_dotenv
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from peft import PeftModel

load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")
BASE_MODEL_ID = os.getenv("BASE_MODEL_ID", "facebook/nllb-200-distilled-600M")
LORA_ADAPTER_ID = os.getenv("LORA_ADAPTER_ID", "Krisnami/southern-bikol-tagalog-nllb-lora")
SRC_LANG_PROXY = "tgl_Latn"
TGT_LANG = "tgl_Latn"
MAX_LENGTH = 128
NUM_BEAMS = 4

def to_mb(bytes_val: int) -> float:
    return round(bytes_val / (1024 ** 2), 2)

def main():
    assert torch.cuda.is_available(), "CUDA is not available!"
    torch.cuda.set_device(0)
    torch.zeros(1, device="cuda:0")  # Initialize CUDA context first
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)

    print(f"Device: {torch.cuda.get_device_name(0)}")
    print(f"Total Dedicated VRAM: {to_mb(torch.cuda.get_device_properties(0).total_memory)} MB")
    print("-" * 60)

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_ID,
        src_lang=SRC_LANG_PROXY,
        token=HF_TOKEN
    )
    base_model = AutoModelForSeq2SeqLM.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.float16,
        token=HF_TOKEN
    ).to("cuda:0")

    model = PeftModel.from_pretrained(
        base_model,
        LORA_ADAPTER_ID,
        token=HF_TOKEN
    )
    model.eval()
    torch.cuda.synchronize()
    load_time_s = round(time.perf_counter() - t0, 2)

    static_vram_mb = to_mb(torch.cuda.memory_allocated(0))
    print(f"Model + LoRA Load Time: {load_time_s} s")
    print(f"Static Model VRAM (FP16): {static_vram_mb} MB")
    print("-" * 60)

    samples = [
        "Marhay na aga sa inyo gabos.",
        "Nagbakal ako nin bagas sa saod kasubago.",
        "Hain na an mga aki ta mauran na?",
        "Salamatunon sa tabang mo sa samo ngunyan na aldaw.",
        "Dai ka maghalat sa luwas ta malipot an duros."
    ]

    forced_bos_id = tokenizer.convert_tokens_to_ids(TGT_LANG)

    # Warm-up run (excluded from latency metrics)
    with torch.inference_mode():
        warm_inputs = tokenizer(samples[0], return_tensors="pt", truncation=True, max_length=MAX_LENGTH).to("cuda:0")
        _ = model.generate(
            **warm_inputs,
            forced_bos_token_id=forced_bos_id,
            max_length=MAX_LENGTH,
            num_beams=NUM_BEAMS,
        )
        torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats(0)
    latencies = []

    print("Inference Verification (FP16, num_beams=4, max_length=128):")
    with torch.inference_mode():
        for text in samples:
            torch.cuda.synchronize()
            start = time.perf_counter()
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_LENGTH).to("cuda:0")
            outputs = model.generate(
                **inputs,
                forced_bos_token_id=forced_bos_id,
                max_length=MAX_LENGTH,
                num_beams=NUM_BEAMS,
            )
            torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            latencies.append(elapsed_ms)
            translation = tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]
            print(f"  [{elapsed_ms:6.2f} ms] BCL: {text}  -->  TGL: {translation}")

    peak_vram_mb = to_mb(torch.cuda.max_memory_allocated(0))
    reserved_vram_mb = to_mb(torch.cuda.max_memory_reserved(0))
    avg_latency = round(sum(latencies) / len(latencies), 2)

    print("-" * 60)
    print(f"Average Latency (5 runs): {avg_latency} ms")
    print(f"Peak Allocated VRAM:      {peak_vram_mb} MB / 4096.00 MB ({round(peak_vram_mb / 4096.0 * 100, 1)}%)")
    print(f"Peak Reserved VRAM:       {reserved_vram_mb} MB")

if __name__ == "__main__":
    main()