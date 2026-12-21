import io,json,hashlib,sys
import polars as pl
import numpy as np
import pandas as pd
from pathlib import Path
from prepare import prices,features,sentiment,shock
from universe import US,IN,NAMES,SECTOR,market
from sources import IND,NEWS

def checksum(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def load():
    chunks=[Path(f'data/{i*1000000}.chunk') for i in range(0,130,2)]
    blob=b''.join(f.read_bytes() for f in chunks)
    if len(blob)!=130000000: raise ValueError('Incomplete FNSPID prefix')
    df=pd.read_csv(io.BytesIO(blob),engine='python',on_bad_lines='skip',usecols=['Date','Article_title','Stock_symbol','Url'])
    df.columns=['published','title','symbol','url']
    df['published']=pd.to_datetime(df.published,errors='coerce',utc=True)
    df=df.sort_values('published')
    docs=[]
    bars={}
    audits={}
    indian=pl.scan_parquet('data/nse_*.parquet').filter(pl.col('symbol').is_in(list(IN)) & (pl.col('series')=='EQ')).collect().to_pandas()
    actions=pd.concat([pd.read_parquet(f) for f in sorted(Path('data').glob('actionsnse_*.parquet'))])
    for s in NAMES:
        if s in US:
            p=prices(s).copy()
            p['spot']=p.close
            raw=df[df.symbol==s]
            name=s+'|'+US[s].split(' Technologies')[0] if s not in ('A','AA') else US[s].split()[0]
            eligible=raw.dropna().query('published >= "2020-01-01 00:00:00+00:00"').copy()
            eligible=eligible[eligible.title.str.contains(r'\b(?:'+name+r')\b',case=False)&eligible.url.str.startswith('https://www.nasdaq.com/')]
            n=eligible.drop_duplicates('title').drop_duplicates('url')
            duplicates=len(eligible)-len(n)
            n=n.groupby(n.published.dt.date).head(2).copy()
            n['type']='News'
            n['event_date']=pd.NaT
            src=NEWS
        else:
            z=indian[indian.symbol==s].sort_values('date').copy()
            z.index=pd.to_datetime(z.date)
            assert z.index.is_unique and (z.adj_close>0).all()
            # Normalize each day by the first observed adjustment factor.
            p=z[['open','high','low','close','volume']].copy()
            p['spot']=z.close
            factor=z.adj_close/z.close
            p[['open','high','low','close']]=p[['open','high','low','close']].mul(factor/factor.iloc[0],axis=0)
            raw=actions[actions.symbol==s]
            n=raw.dropna(subset=['raw_subject','ex_date']).drop_duplicates(['ex_date','raw_subject']).copy()
            duplicates=int(raw.duplicated(['ex_date','raw_subject']).sum())
            n['title']=n.company+' — '+n.raw_subject
            n['event_date']=pd.to_datetime(n.ex_date)
            n['published']=pd.to_datetime(n.ex_date,utc=True)
            n['type']='Corporate action'
            n['url']=n.published.dt.year.map(lambda y:IND+f'actions/nse_{y}.parquet')
            src=IND
        n=n[['symbol','title','type','published','url','event_date']].sort_values('published')
        assert p.index.is_unique and len(n) and (p.close>0).all()
        bars[s]=p
        docs.append(n)
        audits[s]=dict(symbol=s,company=NAMES[s],sector=SECTOR[s],exchange=market(s),currency='INR' if s in IN else 'USD',
            timezone='Asia/Kolkata' if s in IN else 'America/New_York',source=src,
            version=src.split('/resolve/')[1].split('/')[0],raw=len(raw),missing_raw=raw.isna().sum().to_dict(),
            duplicates=duplicates,retained=len(n),midnight_utc=int((n.published.dt.hour==0).sum()),
            timing='Ex-date proxy, no publication time' if s in IN else 'UTC date, next observed session',
            price_basis='Adjusted return index rebased to initial close' if s in IN else 'Provider close excluding dividends',
            license='Local research only pending source rights review',downloaded=str(pd.Timestamp((Path('data/nse_2025.parquet') if s in IN else chunks[-1]).stat().st_mtime,unit='s',tz='UTC')))
    return pd.concat(docs,ignore_index=True),bars,audits,hashlib.sha256(blob).hexdigest()

def enrich(p,s,news,macro):
    x,n=features(p,macro['%5ETNX'],news)
    ix=p.index
    for key,name in [('fx','INR=X'),('oil','CL=F'),('vix','%5EVIX'),('index_level','%5ENSEI' if s in IN else '%5EGSPC')]:
        x[key]=macro[name].close.dropna().reindex(ix,method='ffill',tolerance=pd.Timedelta('7D')).shift()
    x['market']=x.index_level.pct_change(fill_method=None)*100
    x['relative']=x.ret-x.market
    x['tone_vol']=x.tone.rolling(20).std()
    x['event_z']=shock(x.events)
    x['conflict_z']=shock(x.disagreement)
    x['sma']=p.close.rolling(20).mean()
    x['ema']=p.close.ewm(span=20,adjust=False).mean()
    x['bb_width']=p.close.rolling(20).std()*4/x.sma
    x['atr']=pd.concat([p.high-p.low,(p.high-p.close.shift()).abs(),(p.low-p.close.shift()).abs()],axis=1).max(1).rolling(14).mean()/p.close
    x['obv']=(np.sign(x.ret)*p.volume).cumsum()
    x['vol_z']=shock(x.volume)
    x['price_z']=shock(x.ret)
    x['sma_gap']=p.close/x.sma-1
    x['ema_gap']=p.close/x.ema-1
    x['freshness']=pd.Series(np.arange(len(x)),index=ix).where(x.has_news==1).ffill()
    x['freshness']=(np.arange(len(x))-x.freshness).fillna(365).clip(upper=365)
    start=pd.Timestamp('2022-05-01') if s in IN else n.available.min()
    end=p.index[-1] if s in IN else n.available.max()
    frame=p.rename(columns={'volume':'shares'}).join(x).loc[start:end]
    if not np.isfinite(frame.values).all() or len(frame)<210:
        raise ValueError((s,len(frame),frame.isna().sum().loc[lambda z:z>0]))
    return frame,n

if __name__=='__main__':
    docs,bars,audits,digest=load()
    print(docs.groupby('symbol').published.agg(['size','min','max']),flush=True)
    macro={k:prices(k) for k in ['%5ETNX','%5EVIX','INR=X','CL=F','%5EGSPC','%5ENSEI']}
    cache=Path('data')/('scored-'+hashlib.sha256(docs.title.str.cat(sep='\n').encode()).hexdigest()+'.parquet')
    if not cache.exists():
        scored=sentiment(docs)
        scored[['positive','negative','neutral','sentiment']].to_parquet(cache)
    docs=docs.join(pd.read_parquet(cache))
    inputs=[Path(f'data/{k}.json') for k in list(macro)+list(US)]+list(Path('data').glob('*nse_*.parquet'))
    manifest={p.name:checksum(p) for p in inputs}
    manifest['FNSPID first 130000000 bytes']=digest
    Path('results/inputs.json').write_text(json.dumps(manifest,indent=2))
    for s,p in bars.items():
        frame,n=enrich(p,s,docs[docs.symbol==s].copy(),macro)
        dest=Path('data')/s
        dest.mkdir(exist_ok=True)
        frame.to_parquet(dest/'frame.parquet')
        n.to_parquet(dest/'articles.parquet',index=False)
        audit=audits[s]
        audit.update(start=str(frame.index.min().date()),end=str(frame.index.max().date()),sessions=len(frame),
            news_sessions=int(frame.has_news.sum()),shocks=int((frame.shock.abs()>=2).sum()),missing=frame.isna().sum().to_dict(),
            hashes={f.name:checksum(f) for f in dest.glob('*.parquet')})
        (dest/'audit.json').write_text(json.dumps(audit,indent=2))
        print(s,len(frame),flush=True)
