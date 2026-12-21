"""Small author-selected lookup checks. Each query has one target headline."""
from indexer import search
import pandas as pd
import numpy as np
cases=[
 ('What changed with BioTek Cytation C10?', 'Enhances BioTek Cytation C10'),
 ('When was the Q3 23 earnings conference call?', 'Q3 23 Earnings Conference Call'),
 ('Which ex-dividend reminder mentioned Upbound?', 'Ex-Dividend Reminder: Upbound'),
 ('Did Q4 revenues beat estimates?', 'Q4 Earnings & Revenues Beat Estimates')]
if __name__=='__main__':
    news=pd.read_parquet('data/A/articles.parquet')
    rows=[]
    for question,phrase in cases:
        target=news[news.title.str.contains(phrase,regex=False)]
        assert len(target)==1
        hits=search(pd.read_parquet('data/index.parquet'),'A',news.available.max(),question)
        rank=next((i for i,hit in enumerate(hits,1) if hit['url']==target.url.iloc[0]),0)
        rows.append([question,rank,int(rank>0),1/rank if rank else 0,1/np.log2(1+rank) if rank else 0])
    scores=pd.DataFrame(rows,columns=['Question','Rank','Recall@3','RR','nDCG@3'])
    scores.to_csv('retrieval.csv',index=False)
    print(scores.to_string(index=False))
    print(scores.mean(numeric_only=True))
