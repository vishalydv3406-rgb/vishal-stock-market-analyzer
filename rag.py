import re
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

def tokens(text):
    return re.findall(r'[a-z0-9]+',text.lower())

def retrieve(news,query,asof,event=None):
    pool=news.loc[news.available<=pd.Timestamp(asof)]
    if event:
        pool=pool[pool.event==event]
    terms=set(tokens(query[:400]))-set('what about did how was agilent the of a for is in to and on its report'.split())
    if pool.empty or not terms:
        return []
    docs=pool.title.map(tokens).tolist()
    scores=BM25Okapi(docs).get_scores(sorted(terms))
    vec=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5))
    matrix=vec.fit_transform(pool.title)
    cosine=(matrix@vec.transform([' '.join(sorted(terms))]).T).toarray().ravel()
    rank=scores/(np.abs(scores).max()+1e-6)+cosine
    hits=[i for i in np.argsort(-rank) if terms.intersection(docs[i])]
    return pool.iloc[hits[:3]].to_dict('records')
