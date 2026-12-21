from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score,balanced_accuracy_score
from sklearn.mixture import GaussianMixture
from scipy.special import softmax
import xgboost as xgb
import torch
from research import comparisons,contextual
from models import TFT,Recurrent,fit

H=[1,3,5]
A=['ret','gap','spread','volume']
B=A+['trend','vol','macd','rsi','drawdown','sma_gap','ema_gap','atr','vol_z','bb_width']
C=B+['tone','tone5','count','has_news','disagreement','tone_vol','freshness']
D=C+['events']
E=D+['yield10','yield_change','fx','oil','market','relative','vix']
FULL=E+['shock','burst','joint','conflict_z','event_z']

def filtered(z,end):
    g=GaussianMixture(3,covariance_type='diag',random_state=42,n_init=4).fit(z[:end])
    labels=g.predict(z[:end])
    trans=np.ones((3,3))
    np.add.at(trans,(labels[:-1],labels[1:]),1)
    trans/=trans.sum(1,keepdims=True)
    # HMM transition EM with fixed Gaussian emissions. Smooth training rows only.
    likelihood=g.predict_proba(z[:end])/g.weights_
    for _ in range(6):
        alpha=[]
        prior=g.weights_
        for emission in likelihood:
            post=prior*emission
            post/=post.sum()
            alpha.append(post)
            prior=post@trans
        counts=np.ones((3,3))
        beta=np.ones(3)
        for t in range(end-2,-1,-1):
            joint=alpha[t][:,None]*trans*(likelihood[t+1]*beta)
            counts+=joint/joint.sum()
            beta=trans@(likelihood[t+1]*beta)
            beta/=beta.sum()
        trans=counts/counts.sum(1,keepdims=True)
    prior=g.weights_
    states=[]
    for emission in g.predict_proba(z)/g.weights_:
        post=prior*emission
        post/=post.sum()
        states.append(post)
        prior=post@trans
    return np.array(states),g.means_

def weights(pred,y,state,val):
    # Compute only matured validation losses. Shrink thin regimes toward pooled MAE.
    errors=np.abs(pred[val]-y[val,:,None])
    global_loss=errors.mean(0)
    local=(np.einsum('nk,nhm->khm',state[val],errors)+10*global_loss)/(state[val].sum(0)[:,None,None]+10)
    scale=global_loss.mean(-1,keepdims=True).clip(.01)
    static=softmax(-6*global_loss/scale,-1)
    adaptive=softmax(-6*np.einsum('nk,khm->nhm',state,local)/scale,-1)
    return static,adaptive

def radius(errors):
    return np.sort(errors,axis=0)[int(np.ceil((len(errors)+1)*.9))-1]

def bootstrap(diff):
    rng=np.random.default_rng(42)
    starts=rng.integers(0,len(diff),(2000,(len(diff)+9)//10))
    idx=((starts[:,:,None]+np.arange(10))%len(diff)).reshape(2000,-1)[:,:len(diff)]
    return np.quantile(diff[idx].mean(1),[.025,.975])

def run(window,symbol='A'):
    torch.set_num_threads(3)
    np.random.seed(42)
    out=Path('artifacts')/symbol/str(window)
    out.mkdir(parents=True,exist_ok=True)
    df=pd.read_parquet(f'data/{symbol}/frame.parquet')
    target=pd.concat([100*(df.close.shift(-h)/df.close-1) for h in H],axis=1)
    d=df.iloc[window-1:-5]
    y=target.loc[d.index].values
    n=len(d)
    a,b,c=[int(n*q) for q in (.55,.7,.85)]
    train,val,cal,test=slice(0,a-5),slice(a,b-5),slice(b,c-5),slice(c,None)
    raw=df[FULL]
    base=raw.iloc[:a-5+window-1]
    mu,sd=base.mean(),base.std().clip(lower=.001)
    z=((raw-mu)/sd).clip(-8,8)
    last=z.loc[d.index]
    states,means=filtered(last[['vol','trend','drawdown']].values,a-5)
    names=np.empty(3,dtype=object)
    names[means[:,0].argsort()]=['Quiet','Moderate','Volatile']
    regime=names[states.argmax(1)]
    meta=dict(mean=mu.to_dict(),scale=sd.to_dict(),boundaries=[str(d.index[i].date()) for i in (0,a,b,c,n-1)],window=window)
    (out/'config.json').write_text(json.dumps(meta,indent=2))
    forecasts={'Persistence':np.zeros_like(y),'Historical mean':np.broadcast_to(y[train].mean(0),y.shape)}
    forecasts.update(comparisons(symbol,d,last,y,train,a,b,c,out))
    full_states,full_means=filtered(last[['vol','trend','drawdown','market','tone_vol']].values,a-5)
    names[full_means[:,0].argsort()]=['Quiet','Moderate','Volatile']
    regime=names[full_states.argmax(1)]
    for label,cols in zip(['A Price','B Technical','C Sentiment','D Events','E Macro','XGBoost'],[A,B,C,D,E,FULL]):
        preds=[]
        attrs=[]
        for j,h in enumerate(H):
            tree=xgb.XGBRegressor(n_estimators=50,max_depth=3,learning_rate=.04,n_jobs=2,random_state=42)
            tree.fit(last[cols].iloc[train],y[train,j])
            preds.append(tree.predict(last[cols]))
            if cols==FULL:
                tree.save_model(out/f'tree{h}.json')
                attrs.append(tree.get_booster().predict(xgb.DMatrix(last[cols].iloc[test]),pred_contribs=True))
        forecasts[label]=np.stack(preds,1)
    np.save(out/'shap.npy',np.stack(attrs,1))
    for label,cols in [('price',B),('full',FULL)]:
        torch.manual_seed(42)
        x=torch.tensor(z[cols].values,dtype=torch.float32).unfold(0,window,1)[:-5].transpose(1,2)
        t=torch.tensor(y[train],dtype=torch.float32)
        def neural(cls):
            net=fit(cls(len(cols)),x[train],t)
            torch.save(net.state_dict(),out/f'{label}_{cls.__name__}.pt')
            with torch.no_grad():
                return torch.cat([net(xx) for xx in x.split(64)]).numpy()
        l=neural(Recurrent)
        q=neural(TFT)
        p=np.stack([forecasts['B Technical' if label=='price' else 'XGBoost'],l,q[:,:,1]],-1)
        static,w=weights(p,y,states,val)
        ctx=last[['vol','trend']].values if label=='price' else last[['vol','trend','has_news','tone','tone_vol','market']].values
        w=contextual(p,y,states if label=='price' else full_states,val,q,ctx)
        adaptive=(w*p).sum(-1)
        if label=='price':
            forecasts['G Adaptive numerical']=adaptive
    forecasts.update({'LSTM':l,'TFT':q[:,:,1],'Equal':p.mean(-1),'F Static':(static*p).sum(-1),'H Adaptive multimodal':adaptive})
    # Separate auxiliary tasks. Neither feeds back into the return model.
    prob=[]
    realized=[]
    risk=[]
    for j,h in enumerate(H):
        direction=LogisticRegression(C=.1).fit(last.iloc[train],y[train,j]>0)
        prob.append(direction.predict_proba(last.iloc[test])[:,1])
        rv=np.sqrt(sum(df.ret.shift(-k)**2 for k in range(1,h+1))).loc[d.index].values
        model=xgb.XGBRegressor(n_estimators=40,max_depth=2,learning_rate=.05,n_jobs=2,random_state=42)
        model.fit(last.iloc[train],rv[train])
        realized.append(rv[test])
        risk.append(model.predict(last.iloc[test]))
    band=radius(abs(y[cal]-adaptive[cal]))
    stats=[]
    test_df=[]
    for j,h in enumerate(H):
        actual=y[test,j]
        est=adaptive[test,j]
        err=abs(actual-est)
        rows=pd.DataFrame(dict(date=d.index[test],close=d.close.iloc[test].values,h=h,regime=regime[test],
            actual=actual,pred=est,lower=est-band[j],upper=est+band[j],shock=d.shock.iloc[test].values,
            tree=w[test,j,0],lstm=w[test,j,1],tft=w[test,j,2],q05=q[test,j,0],q95=q[test,j,2]))
        for name,all_pred in forecasts.items():
            pred=all_pred[test,j]
            loss=abs(pred-actual)
            lo,hi=bootstrap(err-loss)
            stats.append(dict(h=h,model=name,MAE=loss.mean(),RMSE=np.sqrt((loss**2).mean()),
                balanced=balanced_accuracy_score(actual>0,pred>0) if name!='Persistence' else np.nan,
                macro_f1=f1_score(actual>0,pred>0,average='macro') if name!='Persistence' else np.nan,
                MASE=loss.mean()/np.abs(np.diff(y[train,j])).mean(),
                direction=np.mean(np.sign(pred)==np.sign(actual)) if name!='Persistence' else np.nan,
                delta_low=lo,delta_high=hi))
            rows[name]=pred
        for k,name in enumerate(names): rows[name]=full_states[test,k]
        rows['prob_up_logistic']=prob[j]
        rows['risk_estimate']=risk[j]
        rows['realized_vol']=realized[j]
        rows['covered']=err<=band[j]
        test_df.append(rows)
    result=pd.concat(test_df)
    aux=[]
    for j,h in enumerate(H):
        residual=y[test,j,None]-q[test,j]
        tau=np.array([.05,.5,.95])
        aux.append(dict(h=h,tft_pinball=np.maximum(tau*residual,(tau-1)*residual).mean(),
            logistic_brier=np.mean((prob[j]-(y[test,j]>0))**2),vol_mae=np.abs(risk[j]-realized[j]).mean(),
            radius=band[j],static_weights=static[j].tolist()))
    (out/'calibration.json').write_text(json.dumps(aux,indent=2))
    # Permutation effects are held-out diagnostics, never used to select features.
    importance={}
    rng=np.random.default_rng(42)
    for j,h in enumerate(H):
        tree=xgb.XGBRegressor(n_jobs=2)
        tree.load_model(out/f'tree{h}.json')
        base_error=abs(forecasts['XGBoost'][test,j]-y[test,j]).mean()
        for k in FULL:
            altered=last.iloc[test].copy()
            altered[k]=rng.permutation(altered[k])
            importance.setdefault(k,[]).append(float(abs(tree.predict(altered)-y[test,j]).mean()-base_error))
    (out/'permutation.json').write_text(json.dumps(importance))
    result.to_parquet(out/'test.parquet')
    scores=pd.DataFrame(stats)
    scores.to_csv(out/'scores.csv',index=False)
    print(meta['boundaries'],scores.pivot(index='model',columns='h',values='MAE'),result.groupby('h').covered.mean(),band)

if __name__=='__main__':
    run(int(sys.argv[1]) if len(sys.argv)>1 else 20,sys.argv[2] if len(sys.argv)>2 else 'A')
