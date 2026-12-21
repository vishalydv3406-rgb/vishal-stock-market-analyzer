import hashlib,json,re,sys
from pathlib import Path
import pandas as pd
import numpy as np

def prices(name):
    obj=json.loads(Path(f'data/{name}.json').read_text())['chart']['result'][0]
    assert obj['meta']['symbol']==name.replace('%5E','^')
    dates=pd.to_datetime(obj['timestamp'],unit='s',utc=True).tz_convert(obj['meta']['exchangeTimezoneName']).tz_localize(None).normalize()
    df=pd.DataFrame(obj['indicators']['quote'][0],index=dates)
    assert dates.is_monotonic_increasing
    df=df.loc[~dates.duplicated(keep='first')]
    return df

def headlines(path,symbol='A'):
    name={'A':'agilent','AA':'alcoa'}[symbol]
    raw=pd.read_csv(path,engine='python',on_bad_lines='skip')
    rows=raw.loc[raw.Stock_symbol.eq(symbol),['Date','Article_title','Url']].dropna()
    rows.columns=['published','title','url']
    rows['published']=pd.to_datetime(rows.published,utc=True,errors='coerce')
    rows=rows.dropna().sort_values('published')
    rows=rows[rows.title.str.contains(rf'\b{name}\b',case=False)&rows.url.str.startswith('https://www.nasdaq.com/')]
    return rows.drop_duplicates('url').drop_duplicates('title').reset_index(drop=True),len(raw)

def sentiment(rows):
    rows=rows.copy()
    import torch
    from transformers import BertTokenizer,BertForSequenceClassification
    torch.set_num_threads(3)
    tokenizer=BertTokenizer(vocab_file='finbert/vocab.txt')
    from download import DIGEST
    weights=Path('finbert/assembled.bin')
    if hashlib.file_digest(weights.open('rb'),'sha256').hexdigest()!=DIGEST:
        raise ValueError('FinBERT checksum mismatch')
    from transformers import BertConfig
    model=BertForSequenceClassification(BertConfig.from_json_file('finbert/config.json'))
    import legacy
    state=torch.load(weights,map_location='cpu',pickle_module=legacy,weights_only=False)
    state.pop('bert.embeddings.position_ids',None)
    model.load_state_dict(state)
    model.eval()
    probs=[]
    with torch.inference_mode():
        for i in range(0,len(rows),16):
            batch=tokenizer(rows.title.iloc[i:i+16].tolist(),padding=True,truncation=True,max_length=96,return_tensors='pt')
            probs.extend(model(**batch).logits.softmax(-1).tolist())
    rows[['positive','negative','neutral']]=probs
    rows['sentiment']=rows.positive-rows.negative
    return rows

def shock(s):
    history=s.shift().rolling(60,min_periods=20)
    return ((s-history.mean())/history.std().clip(lower=.1)).clip(-10,10)

def features(p,macro,news):
    # Assign only to a strictly later NY session, even for pre-open headlines.
    day=news.published.dt.tz_localize(None).dt.normalize()
    ix=p.index.searchsorted(day,side='right')
    news=news[ix<len(p)].copy()
    news['available']=p.index[ix[ix<len(p)]]
    news['event']=news.title.str.extract(r'(?i)\b(earnings|dividend|acquisition|profit|sales|revenue|results|merger)\b',expand=False).str.lower()
    c=p.close
    r=c.pct_change(fill_method=None)*100
    x=pd.DataFrame(dict(ret=r,gap=(p.open/c.shift()-1)*100,spread=(p.high-p.low)/c*100,
        volume=np.log1p(p.volume),trend=c.pct_change(20)*100,vol=r.rolling(20).std(),
        macd=(c.ewm(span=12).mean()-c.ewm(span=26).mean())/c*100,
        rsi=100*r.clip(lower=0).rolling(14).sum()/r.abs().rolling(14).sum(),
        drawdown=c/c.rolling(60).max()-1))
    grouped=news.groupby('available')
    daily=grouped.agg(tone=('sentiment','mean'),count=('title','size'),events=('event','count'),disagreement=('sentiment','std'))
    x=x.join(daily).fillna({k:0 for k in daily})
    x['has_news']=(x['count']>0).astype(int)
    x['tone5']=x.tone.rolling(5).sum()
    x['shock']=shock(x.tone)*x.has_news
    x['burst']=shock(x['count'])
    x['joint']=x.shock*r.abs()/x.vol
    x['yield10']=macro.close.dropna().reindex(p.index,method='ffill',tolerance=pd.Timedelta(days=6)).shift()
    x['yield_change']=x.yield10.diff(5)
    return x,news

if __name__=='__main__':
    symbol=sys.argv[1] if len(sys.argv)>1 else 'A'
    path=Path('data/study.csv')
    out=Path('data')/symbol
    out.mkdir(exist_ok=True)
    rows,total=headlines(path,symbol)
    rows=rows[rows.published>='2018-01-01'].copy()
    print(total,len(rows),rows.published.agg(['min','max']),flush=True)
    p,m=prices(symbol),prices('%5ETNX')
    x,news=features(p,m,sentiment(rows))
    dates=x.loc[news.available.min():news.available.max()].index
    assert len(dates)>200 and x.loc[dates].notna().all().all()
    frame=p.loc[dates].rename(columns={"volume":"shares"}).join(x.loc[dates])
    frame.to_parquet(out/'frame.parquet')
    news.to_parquet(out/'articles.parquet')
    audit=dict(symbol=symbol,source='FNSPID Nasdaq prefix 18 MB',version='bf9189c41527198897d1af3e17b1a0095279fc45',price_source='Yahoo Finance chart 10y',market='US / NYSE',license='Check provider terms before reuse',downloaded=str(pd.Timestamp(path.stat().st_mtime,unit='s',tz='UTC')),parsed=total,retained=len(news),sessions=len(frame),news_sessions=int(frame.has_news.sum()),
               start=str(dates.min()),end=str(dates.max()),missing=frame.isna().sum().to_dict(),
               sha256={str(f):hashlib.file_digest(f.open('rb'),'sha256').hexdigest() for f in
                       [path,Path(f'data/{symbol}.json'),Path('data/%5ETNX.json'),Path('finbert/assembled.bin')]})
    (out/'audit.json').write_text(json.dumps(audit,indent=2))
    print(audit)


