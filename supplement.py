"""Additional matched experiments. Original ensemble forecasts remain frozen."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
import torch
from torch import nn
from models import Recurrent,TFT,fit
from train import H,FULL
from research import diffusion
from universe import NAMES,IN
from analysis_tools import verify

class GRU(Recurrent):
    def __init__(self,n):
        super().__init__(n)
        self.rnn=nn.GRU(n,24,batch_first=True)

def integrated(log_price,stop):
    # ARIMA(1,1,0) with drift on log prices. Conditional least squares.
    change=log_price.diff()
    train=change.iloc[1:stop]
    phi,intercept=np.polyfit(train.values[:-1],train.values[1:],1)
    current=change.fillna(0).values
    cumulative=np.zeros(len(current))
    pred=[]
    for h in range(1,6):
        current=intercept+phi*current
        cumulative+=current
        if h in H: pred.append(100*np.expm1(cumulative))
    return np.stack(pred,axis=1)

def extra(s,w):
    folder=Path('artifacts')/s/str(w)
    assert verify(folder)
    cfg=json.loads((folder/'config.json').read_text())
    frame=pd.read_parquet(f'data/{s}/frame.parquet')
    d=frame.iloc[w-1:-5]
    a=d.index.get_loc(pd.Timestamp(cfg['boundaries'][1]))-5
    c=d.index.get_loc(pd.Timestamp(cfg['boundaries'][3]))
    target=np.stack([(100*(frame.close.shift(-h)/frame.close-1)).loc[d.index] for h in H],axis=1)
    z=(frame[FULL]-pd.Series(cfg['mean']))/pd.Series(cfg['scale'])
    z=z[FULL].clip(-8,8)
    adj,history,j=diffusion(s,frame.index)
    peer=(adj@history)[:,j,:]
    peer=(peer-peer[:a+w-1].mean(0))/peer[:a+w-1].std(0).clamp(min=.001)
    inputs=torch.Tensor(z.values)
    outputs={'ARIMA(1,1,0)':integrated(np.log(frame.close),a+w-1)[w-1:-5][c:]}
    for label,values in [('GRU',inputs),('Graph GRU',torch.cat([inputs,peer],1))]:
        torch.manual_seed(42)
        seq=values.unfold(0,w,1)[:-5].transpose(1,2)
        net=fit(GRU(values.shape[1]),seq[:a],torch.Tensor(target[:a]))
        with torch.no_grad(): outputs[label]=net(seq[c:]).numpy()
        torch.save(net.state_dict(),folder.parent/f'{label.replace(" ","_")}_{w}.pt')
    # Local gradient times standardized input, relative to training mean.
    net=TFT(len(FULL))
    net.load_state_dict(torch.load(folder/'full_TFT.pt',weights_only=True,map_location='cpu'))
    net.eval()
    obs=inputs.unfold(0,w,1)[:-5].transpose(1,2)[c:].contiguous().requires_grad_()
    med=net(obs)[:,:,1]
    attrib=[]
    for h in range(3):
        grad=torch.autograd.grad(med[:,h].sum(),obs,retain_graph=h!=2)[0]
        attrib.append((grad*obs.detach()).abs().sum(-1).numpy())
    np.save(folder.parent/f'sensitivity_{w}.npy',np.stack(attrib,1))
    test=pd.read_parquet(folder/'test.parquet')
    for k,h in enumerate(H):
        truth=target[c:,k]
        matched=test[test.h==h]
        np.testing.assert_allclose(matched.actual,truth)
        np.testing.assert_allclose(med.detach().numpy()[:,k],matched.TFT,atol=1e-5)
        for model,pred in outputs.items():
            err=pred[:,k]-truth
            yield dict(stock=s,country='India' if s in IN else 'US',window=w,h=h,model=model,n=len(err),
                       MAE=np.abs(err).mean(),RMSE=np.sqrt(np.mean(err**2)),direction=np.mean(np.sign(pred[:,k])==np.sign(truth)))

if __name__=='__main__':
    torch.set_num_threads(3)
    rows=[]
    for w in [20,30,60]:
        for s in NAMES:
            rows.extend(extra(s,w))
            print(w,s,flush=True)
    pd.DataFrame(rows).to_csv('results/supplement.csv',index=False)
