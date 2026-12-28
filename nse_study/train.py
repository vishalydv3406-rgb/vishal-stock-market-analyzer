"""Matched after-close, next-session NSE experiments. All times use assumed IST."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.ensemble import RandomForestRegressor
from score import ALIASES
from fetch import CACHE

OUT = Path(__file__).resolve().parents[1]/'cloud'/'nse'
SEEDS = [17, 43, 79]
WINDOW = 20
TRAIN_END, TEST_START = '2024-01-01', '2024-09-01'
PROBS = ['positive','neutral','negative']


def align(index, news):
    cutoffs = index + pd.Timedelta(hours=15, minutes=30)
    # First observed close strictly after availability. Weekend news rolls forward.
    loc = cutoffs.searchsorted(news.available,side='right')
    mask = loc < len(index)
    used = news.loc[mask].copy()
    used['session'] = index[loc[mask]]
    assert (used.available.to_numpy() < cutoffs[loc[mask]].to_numpy()).all()
    assert np.allclose(used[PROBS].sum(axis=1),1,atol=1e-5)
    grouped = used.groupby('session')
    daily = grouped[PROBS].mean().reindex(index)
    daily['count'] = grouped.size().reindex(index,fill_value=0)
    daily['timed'] = grouped.timed.sum().reindex(index,fill_value=0)
    daily['tone'] = daily.positive - daily.negative
    return daily, used


def features(p, news):
    c = p.Close
    change = c.diff()
    up = change.clip(lower=0).rolling(14).mean()
    total = change.abs().rolling(14).mean()
    x = pd.DataFrame({
        'ret':c.pct_change(), 'gap':p.Open/c.shift()-1,
        'range':(p.High-p.Low)/c, 'volume':np.log1p(p.Volume).diff(),
        'ma5':c/c.rolling(5).mean()-1, 'ma20':c/c.rolling(20).mean()-1,
        'rsi':100*up/total, 'vol':c.pct_change().rolling(20).std(),
        'macd':(c.ewm(span=12,adjust=False).mean()-c.ewm(span=26,adjust=False).mean())/c,
        'activity':np.log1p(news['count']), 'tone':news.tone.fillna(0)
    },index=p.index).iloc[26:]
    assert np.isfinite(x).all().all()
    return x


class Network(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.rnn = nn.LSTM(width,16,batch_first=True)
        self.head = nn.Linear(16,1)

    def forward(self,x):
        return self.head(self.rnn(x)[0][:,-1]).flatten()


def fit(x,y,train,seed):
    torch.manual_seed(seed)
    model = Network(x.shape[-1])
    opt = torch.optim.Adam(model.parameters(),lr=.002)
    for epoch in range(12):
        for ids in torch.randperm(train).split(64):
            opt.zero_grad()
            loss = nn.functional.smooth_l1_loss(model(x[ids]), y[ids])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
    with torch.inference_mode():
        return model(x[train:]).numpy()


def study(p,daily):
    x = features(p,daily)
    dates = x.index[WINDOW:]
    origin = x.index[WINDOW-1:-1]
    train, test = dates.searchsorted(pd.to_datetime([TRAIN_END,TEST_START]))
    assert 0 < train < test < len(dates)
    base = x.loc[:origin[train-1]]
    scaled = ((x-base.mean())/base.std().replace(0,1)).clip(-6,6)
    blocks = np.stack([scaled.values[i:i+WINDOW] for i in range(len(dates))])
    y = p.Close.pct_change().loc[dates].values*100
    out = daily.loc[origin[train:]].copy()
    out.index.name = 'origin'
    out['target'] = dates[train:]
    out['actual'] = y[train:]
    out['close'] = p.Close.loc[dates[train:]].values
    out['prior'] = p.Close.loc[out.index].values
    out['zero'] = 0.
    forest = RandomForestRegressor(n_estimators=150,min_samples_leaf=8,max_depth=7,random_state=17)
    forest.fit(blocks[:train,-1,:-2],y[:train])
    out['forest'] = forest.predict(blocks[train:,-1,:-2])
    validation, seeds = {}, {}
    for name, masked in [('price',2),('activity',1),('sentiment',0)]:
        seq = torch.tensor(blocks,dtype=torch.float32)
        if masked:
            seq[:,:,-masked:] = 0.
        preds = np.stack([fit(seq,torch.tensor(y,dtype=torch.float32),train,s) for s in SEEDS])
        out[name] = preds.mean(axis=0)
        seeds[name] = abs(preds[:,test-train:]-y[test:]).mean(1).round(5).tolist()
    for name in ['price','activity','sentiment','forest','zero']:
        validation[name] = round(float(abs(out[name]-out.actual).iloc[:test-train].mean()),5)
    return out.iloc[test-train:], dict(train=int(train), validation=int(test-train),
        test=len(dates)-int(test), validation_mae=validation, seed_test_mae=seeds)


def interval(frame):
    diff = ((frame.sentiment-frame.actual).abs()-(frame.price-frame.actual).abs()).values
    rng = np.random.default_rng(42)
    starts = rng.integers(len(diff),size=(2000,(len(diff)+9)//10))
    idx = ((starts[:,:,None]+np.arange(10))%len(diff)).reshape(2000,-1)[:,:len(diff)]
    return np.quantile(diff[idx].mean(axis=1),[.025,.975]).round(5).tolist()


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(exist_ok=True)
    prices = pd.read_csv(CACHE/'nifty50_ticker.csv')
    prices['day'] = pd.to_datetime(prices.Date.str[:10])
    scored = pd.read_parquet(CACHE/'scores.parquet')
    meta, keys = {}, set()
    for ticker in ALIASES:
        p = prices[prices.Symbol==ticker+'.NS'].set_index('day').sort_index()
        assert p.index.is_unique and p.Close.gt(0).all()
        daily,used = align(p.index,scored[scored.ticker==ticker])
        keys.update(used.key)
        frame, report = study(p,daily)
        report.update(rows=len(p), news=len(used), timed=int(used.timed.sum()),
                      publishers=used.publisher.value_counts().to_dict(),
                      days=int((daily['count']>0).sum()), ci=interval(frame))
        meta[ticker] = report
        frame.to_csv(OUT/(ticker+'.csv'),float_format='%.6f')
        print(ticker,report,flush=True)
    (OUT/'audit.json').write_text(json.dumps(dict(issuers=meta,unique=len(keys)),indent=2))


if __name__=='__main__':
    main()
