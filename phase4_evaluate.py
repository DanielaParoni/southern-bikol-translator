import json, time
import pandas as pd
import sacrebleu
import torch
from peft import PeftModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

TEST_CSV = "phase_1_deliverables/test.csv"
BASE_MODEL = "facebook/nllb-200-distilled-600M"
LOCAL_ADAPTER = "phase_2_deliverables/adapter"
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE.startswith("cuda") else torch.float32

df = pd.read_csv(TEST_CSV)
sources = df["SOUTHERN"].astype(str).tolist()
references = df["TAGALOG"].astype(str).tolist()

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, src_lang="tgl_Latn")
forced_bos_id = tokenizer.convert_tokens_to_ids("tgl_Latn")

def generate_all(model, texts, batch_size=16):
    model.eval()
    preds = []
    t0 = time.perf_counter()
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=128).to(DEVICE)
            outputs = model.generate(**inputs, forced_bos_token_id=forced_bos_id, max_length=128, num_beams=4)
            preds.extend([p.strip() for p in tokenizer.batch_decode(outputs, skip_special_tokens=True)])
    return preds, round(time.perf_counter() - t0, 2)

print(f"Evaluating {len(df)} unseen test pairs on {DEVICE} ({DTYPE})...")
base_model = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL, torch_dtype=DTYPE).to(DEVICE)
base_preds, base_time = generate_all(base_model, sources)

ft_model = PeftModel.from_pretrained(base_model, LOCAL_ADAPTER).to(DEVICE)
ft_preds, ft_time = generate_all(ft_model, sources)

def metrics(preds, refs):
    return {
        "BLEU": round(sacrebleu.corpus_bleu(preds, [refs]).score, 2),
        "chrF++": round(sacrebleu.corpus_chrf(preds, [refs], word_order=2).score, 2),
        "TER": round(sacrebleu.corpus_ter(preds, [refs]).score, 2),
    }

res = {
    "test_samples": len(df),
    "base_model": {**metrics(base_preds, references), "eval_time_s": base_time},
    "finetuned_lora": {**metrics(ft_preds, references), "eval_time_s": ft_time},
}
print(json.dumps(res, indent=2))

with open("phase4_metrics_summary.json", "w") as f:
    json.dump(res, f, indent=2)

df["base_pred"] = base_preds
df["finetuned_pred"] = ft_preds
df["base_chrf"] = [round(sacrebleu.sentence_chrf(p, [r], word_order=2).score, 2) for p, r in zip(base_preds, references)]
df["ft_chrf"] = [round(sacrebleu.sentence_chrf(p, [r], word_order=2).score, 2) for p, r in zip(ft_preds, references)]
df["chrf_gain"] = (df["ft_chrf"] - df["base_chrf"]).round(2)
df.to_csv("phase4_test_predictions.csv", index=False)
print("Saved phase4_metrics_summary.json and phase4_test_predictions.csv!")
