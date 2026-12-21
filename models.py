import torch
from torch import nn

class GatedResidual(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(d,d),nn.ELU(),nn.Dropout(.1),nn.Linear(d,2*d),nn.GLU())
        self.norm=nn.LayerNorm(d)

    def forward(self,x):
        return self.norm(x+self.net(x))

class TFT(nn.Module):
    """Single series TFT. Horizon positions are the only known decoder inputs."""
    def __init__(self,n,d=16):
        super().__init__()
        self.select=nn.Sequential(nn.Linear(n,d),GatedResidual(d),nn.Linear(d,n),nn.Softmax(-1))
        self.scale=nn.Parameter(torch.randn(n,d))
        self.bias=nn.Parameter(torch.zeros(n,d))
        self.transform=GatedResidual(d)
        self.encoder=nn.LSTM(d,d,batch_first=True)
        self.decoder=nn.LSTM(d,d,batch_first=True)
        self.future=nn.Parameter(torch.randn(1,5,d))
        self.local=nn.Sequential(nn.Linear(d,2*d),nn.GLU())
        self.enrich=nn.Sequential(nn.LayerNorm(d),GatedResidual(d))
        self.attn=nn.MultiheadAttention(d,1,batch_first=True)
        self.gate=nn.Sequential(nn.Linear(d,2*d),nn.GLU())
        self.head=nn.Sequential(nn.LayerNorm(d),GatedResidual(d),nn.Linear(d,3))

    def forward(self,x):
        f=self.transform(x.unsqueeze(-1)*self.scale+self.bias)
        past=(self.select(x).unsqueeze(-1)*f).sum(2)
        enc,state=self.encoder(past)
        future=self.future.expand(len(x),-1,-1)
        dec,_=self.decoder(future,state)
        seq=self.enrich(torch.cat([past,future],1)+self.local(torch.cat([enc,dec],1)))
        mask=torch.ones(5,seq.size(1),device=x.device,dtype=torch.bool).triu(x.size(1)+1)
        q=seq[:,[-5,-3,-1]]
        a,_=self.attn(q,seq,seq,attn_mask=mask[[0,2,4]],need_weights=False)
        return self.head(q+self.gate(a)).sort(-1).values

class Recurrent(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.rnn=nn.LSTM(n,24,batch_first=True)
        self.head=nn.Linear(24,3)

    def forward(self,x):
        return self.head(self.rnn(x)[0][:,-1])

def fit(model,x,y,epochs=8):
    opt=torch.optim.Adam(model.parameters(),lr=.003)
    for _ in range(epochs):
        for i in torch.randperm(len(y)).split(64):
            pred=model(x[i])
            if pred.ndim==3:
                e=y[i,:,None]-pred
                tau=torch.tensor([.05,.5,.95])
                loss=torch.maximum(tau*e,(tau-1)*e).mean()
            else:
                loss=(pred-y[i]).abs().mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1)
            opt.step()
    return model.eval()
