from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from universe import NAMES,US
from rag import tokens
from rank_bm25 import BM25Okapi

@lru_cache(maxsize=1)
def embedder():
    import torch
    from transformers import AutoTokenizer,AutoModel
    torch.set_num_threads(2)
    tok=AutoTokenizer.from_pretrained('data/minilm',local_files_only=True)
    model=AutoModel.from_pretrained('data/minilm',local_files_only=True,use_safetensors=True).eval()
    return tok,model

def encode(strings):
    import torch
    tok,model=embedder()
    with torch.inference_mode():
        out=[]
        for i in range(0,len(strings),32):
            inputs=tok(strings[i:i+32],padding=True,truncation=True,max_length=192,return_tensors='pt')
            mask=inputs.attention_mask.unsqueeze(-1)
            v=(model(**inputs).last_hidden_state*mask).sum(1)/mask.sum(1)
            out.append(torch.nn.functional.normalize(v).numpy())
    return np.vstack(out)

def build():
    from sklearn.cluster import KMeans
    parts=[pd.read_parquet(f'data/{s}/articles.parquet') for s in NAMES]
    if Path('data/documents.parquet').exists(): parts.append(pd.read_parquet('data/documents.parquet'))
    if Path('data/annual.parquet').exists(): parts.append(pd.read_parquet('data/annual.parquet'))
    corpus=pd.concat(parts,ignore_index=True)
    embeddings=encode(corpus.title.tolist())
    corpus['embedding']=list(embeddings)
    # Offline topic exploration only. Never pass full-corpus clusters into forecasting.
    corpus['topic']=KMeans(n_clusters=12,n_init=3,random_state=42).fit_predict(embeddings)
    corpus.to_parquet('data/index.parquet',index=False)
    print(corpus.groupby(['symbol','type']).size())

def search(corpus,s,when,query,kind='All',event='All',limit=3):
    import faiss
    candidates=corpus.loc[corpus.symbol.isin([s,'US'] if s in US else [s]) & (corpus.available<=pd.Timestamp(when))]
    if kind!='All': candidates=candidates[candidates.type==kind]
    if event!='All': candidates=candidates[candidates.event==event]
    words=tokens(query[:400])
    if not words or candidates.empty: return []
    index=faiss.IndexFlatIP(384)
    index.add(np.stack(candidates.embedding).astype('float32'))
    score,order=index.search(encode([query[:400]]),len(candidates))
    sim=np.empty(len(candidates))
    sim[order[0]]=score[0]
    lex=BM25Okapi(candidates.title.map(tokens).tolist()).get_scores(words)
    rank=.65*sim+.35*lex/(abs(lex).max()+1e-6)
    rows=candidates.assign(similarity=sim,rank=rank)
    return rows[rows.similarity>=.30].nlargest(limit,'rank').drop(columns=['embedding']).to_dict('records')

if __name__=='__main__': build()
