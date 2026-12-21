import numpy as np
import pandas as pd
import json,hashlib
from pathlib import Path
from sklearn.ensemble import IsolationForest

def mature(rows,origin,h):
    return rows[rows.date<=origin].iloc[:-h].copy()

def event_study(frame,news,width=5):
    # All outcomes must be known at the selected replay date.
    records=[]
    for r in news.dropna(subset=['event']).itertuples():
        if r.available not in frame.index: continue
        i=frame.index.get_loc(r.available)
        if i<width+1 or i+width>=len(frame): continue
        pre=frame.close.iloc[i-1]/frame.close.iloc[i-width-1]-1
        post=frame.close.iloc[i+width]/frame.close.iloc[i]-1
        period=frame.iloc[i:i+width]
        # Each stored market return lags by one session.
        market=frame.market.iloc[i+1:i+width+1].to_numpy()
        abnormal=period.ret.to_numpy()-market
        records.append(dict(date=r.available,event=r.event,pre=pre*100,post=post*100,
                            abnormal=abnormal[0],CAR=abnormal.sum(),volatility=period.ret.std(),title=r.title))
    return pd.DataFrame(records)

def anomalies(frame,cut):
    cols=['price_z','vol_z','shock','burst','event_z','conflict_z']
    model=IsolationForest(contamination=.04,n_estimators=80,random_state=42,n_jobs=1)
    model.fit(frame.loc[frame.index<cut,cols])
    out=frame[cols].copy()
    out['score']=-model.decision_function(out)
    out['largest_z']=out[cols].abs().idxmax(axis=1)
    return out.loc[(out.score>0)|(out[cols].abs().max(1)>=3)].sort_index(ascending=False)

def psi(a,b):
    edges=np.unique(np.quantile(a,np.arange(.1,1,.1)))
    edges=np.r_[-np.inf,edges,np.inf]
    def prop(values):
        counts=np.histogram(values,edges)[0]+.5
        return counts/counts.sum()
    p,q=prop(a),prop(b)
    return float(((p-q)*np.log(p/q)).sum())

def drift(frame,cut):
    recent=frame.tail(60)
    base=frame.loc[frame.index<cut]
    return pd.Series({k:psi(base[k],recent[k]) for k in ['ret','vol','tone','count','shock','market','yield10','fx','vix','oil']}).sort_values(ascending=False)

def verify(folder):
    manifest=json.loads((folder/'manifest.json').read_text())
    return all(hashlib.sha256((folder/f).read_bytes()).hexdigest()==expected for f,expected in manifest['files'].items())

def simulate(folder,cfg,h,row,changes):
    from xgboost import XGBRegressor
    if not verify(folder): raise ValueError('Artifact integrity check failed')
    mu=pd.Series(cfg['mean'])
    scale=pd.Series(cfg['scale'])
    z=(row[mu.index].astype(float)-mu)/scale
    model=XGBRegressor(n_jobs=1)
    model.load_model(folder/f'tree{h}.json')
    changed=z.copy()
    for k,v in changes.items(): changed[k]=(v-mu[k])/scale[k]
    pred=model.predict(pd.DataFrame([z,changed]).clip(-8,8))
    return pred,[k for k in changes if abs(changed[k])>3]

def peer_panel(names,origin):
    return pd.concat({s:pd.read_parquet(f'data/{s}/frame.parquet',columns=['ret']).loc[:origin].ret for s in names},axis=1).sort_index().tail(60)
