
import os
import json
import hashlib
import math
import gc
import time
import sys
import argparse

from pathlib import Path

import pandas as pd
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq,
    set_seed
)

from peft import (
    LoraConfig,
    TaskType,
    get_peft_model
)

from datasets import Dataset

import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()

parser.add_argument(
    "--dataset-dir",
    required=True,
    type=Path
)

parser.add_argument(
    "--output-dir",
    required=True,
    type=Path
)

cli = parser.parse_args()

assert torch.cuda.is_available(), (
    "CUDA GPU is required."
)

run = cli.output_dir.resolve()
run.mkdir(parents=True, exist_ok=True)

OUT = run / "dataset"
OUT.mkdir(exist_ok=True)

MODEL = "facebook/nllb-200-distilled-600M"

# Tagalog is used as the Southern Bikol source proxy
SOURCE = TARGET = "tgl_Latn"

MAX_LENGTH = 128
SEED = 42

set_seed(SEED)

# Load the finalized Phase 1 splits
splits = {}
raw_bytes = {}

for name in ["train", "validation", "test"]:

    path = cli.dataset_dir / f"{name}.csv"

    assert path.is_file(), f"Missing dataset: {path}"

    raw_bytes[name] = path.read_bytes()

    splits[name] = pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False
    )

    assert list(splits[name].columns) == [
        "Sentence_ID",
        "SOUTHERN",
        "TAGALOG"
    ]

    (OUT / f"{name}.csv").write_bytes(
        raw_bytes[name]
    )

# Verify split sizes
assert len(splits["train"]) == 1058
assert len(splits["validation"]) == 227
assert len(splits["test"]) == 226

# Verify exact duplicates and empty records
combined = pd.concat(
    splits.values(),
    ignore_index=True
)

assert len(combined) == 1511

for column in ["Sentence_ID", "SOUTHERN", "TAGALOG"]:

    assert combined[column].str.strip().ne("").all()

    assert combined[column].is_unique, (
        f"Duplicate values detected: {column}"
    )

# Generate dataset fingerprint
fingerprint = hashlib.sha256(
    b"".join(
        raw_bytes[name]
        for name in ["train", "validation", "test"]
    )
).hexdigest()

(OUT / "dataset_fingerprint.txt").write_text(
    fingerprint
)

print("Dataset fingerprint:", fingerprint)
print("Dataset loading: PASSED")



tokenizer = AutoTokenizer.from_pretrained(MODEL, src_lang=SOURCE, tgt_lang=TARGET)
TARGET_ID = tokenizer.convert_tokens_to_ids(TARGET)
assert TARGET_ID != tokenizer.unk_token_id
# Inspect only train and validation lengths; do not tune on test.
for name in ['train','validation']:
    part = splits[name]
    a = tokenizer(part.SOUTHERN.tolist(), truncation=False)['input_ids']
    b = tokenizer(text_target=part.TAGALOG.tolist(), truncation=False)['input_ids']
    print(name, 'max source/target:',max(map(len,a)),max(map(len,b)))
    assert max(map(len,a)) <= MAX_LENGTH and max(map(len,b)) <= MAX_LENGTH, 'Increase MAX_LENGTH before training.'
encoded = {}
for name in ['train','validation']:
    ds = Dataset.from_pandas(splits[name], preserve_index=False)
    def encode(batch):
        return tokenizer(batch['SOUTHERN'], text_target=batch['TAGALOG'], max_length=MAX_LENGTH, truncation=True)
    encoded[name] = ds.map(encode, batched=True, remove_columns=ds.column_names)
base = AutoModelForSeq2SeqLM.from_pretrained(MODEL)
print('Base model:',MODEL)

config = LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, r=16, lora_alpha=32,
                    lora_dropout=0.05, target_modules=['q_proj','v_proj'], bias='none')
model = get_peft_model(base,config)
model.print_trainable_parameters()
trainable = [(name,p.numel()) for name,p in model.named_parameters() if p.requires_grad]
assert trainable and all('lora_' in name and any('.'+m+'.' in name for m in ['q_proj','v_proj']) for name,_ in trainable)
model.config.use_cache = False

from transformers.trainer_utils import get_last_checkpoint
settings = dict(base_model=MODEL,source_proxy=SOURCE,target_lang=TARGET,max_length=MAX_LENGTH,
    dataset_sha256=fingerprint,epochs=20,rank=16,alpha=32,dropout=0.05,learning_rate=3e-4,
    optimizer='adamw_torch',scheduler='linear',warmup_ratio=0.05,seed=SEED,batch_size=4,gradient_accumulation=4)
manifest = run/'run_manifest.json'
if manifest.exists():
    assert json.loads(manifest.read_text()) == settings, 'Run configuration differs; use a new RUN_NAME.'
else:
    assert not (run/'checkpoints').exists(), 'Unverified checkpoint directory.'
    manifest.write_text(json.dumps(settings,indent=2))
args = Seq2SeqTrainingArguments(output_dir=str(run/'checkpoints'),num_train_epochs=20,
    per_device_train_batch_size=4,per_device_eval_batch_size=4,gradient_accumulation_steps=4,
    learning_rate=3e-4,optim='adamw_torch',lr_scheduler_type='linear',warmup_ratio=.05,
    eval_strategy='epoch',save_strategy='epoch',logging_strategy='epoch',load_best_model_at_end=True,
    metric_for_best_model='eval_loss',greater_is_better=False,save_total_limit=2,fp16=True,
    gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False},
    seed=SEED,data_seed=SEED,report_to='none',predict_with_generate=False,label_names=['labels'])
trainer = Seq2SeqTrainer(model=model,args=args,train_dataset=encoded['train'],eval_dataset=encoded['validation'],
    data_collator=DataCollatorForSeq2Seq(tokenizer,model=model,pad_to_multiple_of=8),processing_class=tokenizer)
resume = get_last_checkpoint(args.output_dir) if Path(args.output_dir).exists() else None
trainer.train(resume_from_checkpoint=resume)
assert trainer.state.global_step == trainer.state.max_steps
assert trainer.state.best_model_checkpoint is not None
history = pd.DataFrame(trainer.state.log_history)
history.to_csv(run/'training_history.csv',index=False)
print('Best checkpoint:',trainer.state.best_model_checkpoint,'Best validation loss:',trainer.state.best_metric)

import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(9,5))
for key,label in [('loss','Training loss'),('eval_loss','Validation loss')]:
    rows=history.dropna(subset=[key]); ax.plot(rows.epoch,rows[key],marker='o',label=label)
ax.set(xlabel='Recorded epoch',ylabel='Loss',title='Training and validation loss'); ax.legend(); ax.grid(alpha=.25)
fig.savefig(run/'loss_curve.png',dpi=200,bbox_inches='tight'); plt.show()

adapter = run/'adapter'
trainer.model.save_pretrained(adapter)
tokenizer.save_pretrained(adapter)
metadata = {**settings,'best_checkpoint':trainer.state.best_model_checkpoint,
    'best_validation_loss':trainer.state.best_metric,'recorded_epoch':trainer.state.epoch,
    'completed_steps':trainer.state.global_step,'max_steps':trainer.state.max_steps,
    'warmup_steps':args.get_warmup_steps(trainer.state.max_steps),
    'trainable_parameters':sum(v for _,v in trainable),
    'adapter_weight_MB':sum(p.stat().st_size for p in adapter.glob('adapter_model.*'))/1e6}
(run/'configuration.json').write_text(json.dumps(metadata,indent=2))
print(json.dumps(metadata,indent=2))
del trainer,model,base
gc.collect();torch.cuda.empty_cache()