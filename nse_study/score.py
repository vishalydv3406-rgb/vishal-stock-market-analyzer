"""Build a private issuer/headline table. Never publish text or weights."""
from fetch import CACHE, FILES, get
import html
import os
import pandas as pd

ALIASES = {
    'TCS': r'tata consultancy services|tcs',
    'INFY': r'infosys|infy',
    'RELIANCE': r'reliance industries|ril|reliance shares|reliance stock|reliance jio',
    'ICICIBANK': r'icici bank|icicibank',
    'HDFCBANK': r'hdfc bank|hdfcbank',
    'ITC': r'itc(?! hotels?)',
}


def news():
    frames = []
    for publisher in ['businessstandard','economictimes','financialexpress','moneycontrol']:
        d = pd.read_csv(CACHE / (publisher+'_raw.csv'), usecols=['title','date','url'])
        frames.append(d.assign(publisher=publisher,timed=False))
    d = pd.read_parquet(CACHE / 'train-00000-of-00001.parquet',
                        columns=['title','article datetime','Article url'])
    d = d.rename(columns={'article datetime':'date','Article url':'url'})
    frames.append(d.assign(publisher='moneycontrol',timed=True))
    d = pd.concat(frames, ignore_index=True).dropna(subset=['title','date','url'])
    d['stamp'] = pd.to_datetime(d.date, format='mixed', errors='coerce')
    d = d[d.stamp.between('2020-01-01','2026-03-30')].copy()
    d['title'] = d.title.map(html.unescape).str.replace(r'\s+', ' ', regex=True).str.strip()
    d['key'] = d.title.str.lower().str.replace(r'[^a-z0-9]+',' ',regex=True).str.strip()
    d['link'] = d.url.str.split('?').str[0].str.rstrip('/')
    d = d[d.link.str.startswith(('https://','http://'))].copy()
    d['available'] = d.stamp.where(d.timed, d.stamp.dt.normalize()+pd.Timedelta(days=1))
    d = d.sort_values(['timed','available','key'], ascending=[False,True,True])
    d = d.drop_duplicates('link').drop_duplicates('key')
    hits = []
    for ticker, pattern in ALIASES.items():
        mask = d.key.str.contains(r'\b(?:'+pattern+r')\b')
        if ticker == 'ITC':
            mask &= ~d.key.str.contains('input tax credit|gst credit')
        if ticker == 'TCS':
            mask &= ~d.key.str.contains('tax collected at source|tax collection at source|tds|remittance|foreign travel|tax on')
        hits.append(d.loc[mask].assign(ticker=ticker))
    return pd.concat(hits,ignore_index=True)


def infer(d):
    import torch
    from transformers import BertForSequenceClassification, BertTokenizerFast
    torch.set_num_threads(min(6,os.cpu_count() or 1))
    tokenizer = BertTokenizerFast.from_pretrained(str(CACHE),local_files_only=True)
    model = BertForSequenceClassification.from_pretrained(
        str(CACHE), use_safetensors=True,local_files_only=True).eval()
    titles = d.drop_duplicates('key').sort_values('title',key=lambda x:x.str.len())
    scores = CACHE/'checkpoint.csv'
    labels = [model.config.id2label[i].lower() for i in range(3)]
    import hashlib
    titles = titles.assign(uid=titles.key.map(lambda s:hashlib.sha256(s.encode()).hexdigest()))
    if scores.exists():
        titles = titles[~titles.uid.isin(pd.read_csv(scores).uid)]
    with torch.inference_mode():
        for i in range(0,len(titles),32):
            batch = titles.iloc[i:i+32]
            encoded = tokenizer(batch.title.tolist(),return_tensors='pt',padding=True,truncation=True,max_length=96)
            probs = model(**encoded).logits.softmax(-1).numpy()
            out = pd.DataFrame(probs,columns=labels,index=batch.uid)
            out.to_csv(scores,header=not scores.exists(),mode='a')
            if i % 512 == 0:
                print(i,len(titles),flush=True)
    d['uid'] = d.key.map(lambda s:hashlib.sha256(s.encode()).hexdigest())
    return d.join(pd.read_csv(scores).set_index('uid'),on='uid',validate='m:1')


if __name__ == '__main__':
    for key in FILES:
        get(key)
    data = news()
    print(data.groupby('ticker').timed.agg(['sum','size']),flush=True)
    infer(data).to_parquet(CACHE/'scores.parquet',index=False)
