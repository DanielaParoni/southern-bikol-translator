
import sys,json,time
from pathlib import Path
import pandas as pd
import torch
from transformers import AutoTokenizer,AutoModelForSeq2SeqLM,BitsAndBytesConfig
from peft import PeftModel
run=Path(sys.argv[1]); mode=sys.argv[2]
cfg=json.loads((run/'configuration.json').read_text())
tok=AutoTokenizer.from_pretrained(run/'adapter',src_lang=cfg['source_proxy'],tgt_lang=cfg['target_lang'])
kwargs={'torch_dtype':torch.float16,'device_map':{'':0}}
if mode=='INT8': kwargs['quantization_config']=BitsAndBytesConfig(load_in_8bit=True)
base=AutoModelForSeq2SeqLM.from_pretrained(cfg['base_model'],**kwargs)
model=PeftModel.from_pretrained(base,run/'adapter').eval()
model.config.use_cache=True
sample=pd.read_csv(run/'dataset/validation.csv').head(5)
rows=[]
for _,r in sample.iterrows():
    inputs=tok(r.SOUTHERN,return_tensors='pt',truncation=True,max_length=cfg['max_length']).to('cuda')
    def generate():
        with torch.inference_mode():
            return model.generate(**inputs,forced_bos_token_id=tok.convert_tokens_to_ids(cfg['target_lang']),num_beams=4,max_new_tokens=cfg['max_length'],use_cache=True)
    generate(); torch.cuda.synchronize()
    times=[]
    for i in range(5):
        start=time.perf_counter(); out=generate();torch.cuda.synchronize();times.append((time.perf_counter()-start)*1000)
    rows.append(dict(Mode=mode,Sentence_ID=r.Sentence_ID,Source=r.SOUTHERN,Reference=r.TAGALOG,Translation=tok.decode(out[0],skip_special_tokens=True),Latency_ms=sum(times)/len(times),Model_memory_MB=model.get_memory_footprint()/1e6))
pd.DataFrame(rows).to_csv(run/f'benchmark_{mode}.csv',index=False)
