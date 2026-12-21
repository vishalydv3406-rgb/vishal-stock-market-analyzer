import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.ensemble import RandomForestRegressor
from pathlib import Path
from universe import US,IN

def diffusion(s,dates):
    # Build a separate stock graph at each origin using the last 60 sessions.
    names=list(IN if s in IN else US)
    panel=pd.concat({k:pd.read_parquet(f'data/{k}/frame.parquet').ret for k in names},axis=1).sort_index()
    cor=panel.rolling(60,min_periods=30).corr().loc[dates].fillna(0).to_numpy().reshape(len(dates),len(names),len(names))
    adj=np.maximum(cor,0)+np.eye(len(names))
    adj=adj/adj.sum(-1,keepdims=True)
    inputs=np.stack([panel.shift(k).reindex(dates).fillna(0).values for k in range(5)],axis=-1)
    return torch.Tensor(adj),torch.Tensor(inputs),names.index(s)

class GraphModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.first=nn.Linear(5,12)
        self.second=nn.Linear(12,3)
    def forward(self,a,x,j):
        return self.second(a@torch.relu(self.first(a@x)))[:,j]

def comparisons(s,d,z,y,train,a,b,c,out):
    import xgboost as xgb
    torch.manual_seed(42)
    adj,x,j=diffusion(s,d.index)
    net=GraphModel()
    opt=torch.optim.Adam(net.parameters(),lr=.01)
    for _ in range(45):
        loss=(net(adj[train],x[train],j)-torch.Tensor(y[train])).abs().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.save(net.state_dict(),out/'graph.pt')
    graph=net(adj,x,j).detach().numpy()
    forest=RandomForestRegressor(n_estimators=80,max_depth=5,min_samples_leaf=8,random_state=42,n_jobs=2)
    rf=forest.fit(z.iloc[train],y[train]).predict(z)
    ar=z[['ret']].copy()
    for k in range(1,6): ar[str(k)]=ar.ret.shift(k).fillna(0)
    from sklearn.linear_model import LinearRegression
    auto=LinearRegression().fit(ar.iloc[train],y[train]).predict(ar)
    walk=np.zeros_like(y)
    folds=[]
    for start,stop in zip([a,b,c], [b-5,c-5,len(y)]):
        learner=xgb.XGBRegressor(max_depth=3,n_estimators=50,learning_rate=.04,n_jobs=2,random_state=42)
        learner.fit(z.iloc[:start-5],y[:start-5])
        walk[start:stop]=learner.predict(z.iloc[start:stop])
        folds.append(dict(train_end=str(d.index[start-6]),start=str(d.index[start]),end=str(d.index[stop-1]),
                          mae=abs(walk[start:stop]-y[start:stop]).mean(0).tolist()))
    import json
    (out/'folds.json').write_text(json.dumps(folds,indent=2))
    return {'I Graph convolution':graph,'Random forest':rf,'Autoregression':auto,'Expanding XGBoost':walk}

def contextual(p,y,state,val,q,context):
    # Fit a local validation error surface using information available at each origin.
    err=abs(p[val]-y[val,:,None])
    recent=np.exp(np.linspace(-1,0,len(err)))
    design=np.column_stack([context,np.log1p(q[:,:,2]-q[:,:,0])])
    dist=((design[:,None]-design[None,val])**2).mean(-1)
    kernel=np.exp(-dist/2)*recent*(state@state[val].T)
    global_mae=err.mean(0)
    local=(np.einsum('nv,vhm->nhm',kernel,err)+4*global_mae)/(kernel.sum(1)[:,None,None]+4)
    from scipy.special import softmax
    return softmax(-6*local/global_mae.mean(-1,keepdims=True).clip(.01),axis=-1)
