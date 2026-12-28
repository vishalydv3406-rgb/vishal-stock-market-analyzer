"""Offline audit of availability and chronological feature construction."""
from train import align,features,PROBS,study,CACHE
import numpy as np
import pandas as pd
import torch

torch.set_num_threads(1)
idx = pd.to_datetime(['2024-09-06','2024-09-09','2024-09-10'])
test = pd.DataFrame({'available':pd.to_datetime(['2024-09-06 15:29','2024-09-06 15:30','2024-09-07 00:00','2024-09-10 15:30']),
                     'timed':[True,True,False,True], 'positive':0.3, 'negative':0.5,'neutral':0.2})
daily, used = align(idx,test)
assert daily['count'].tolist()==[1,2,0]
assert daily.timed.tolist()==[1,1,0]
assert np.isnan(daily.tone.iloc[-1])
print('Friday, weekend, exact cutoff, missing news and final date tests passed.')
p = pd.read_csv(CACHE/'nifty50_ticker.csv')
p = p[p.Symbol=='TCS.NS'].copy()
p.index = pd.to_datetime(p.Date.str[:10])
p = p.sort_index()
daily = pd.DataFrame({'count':0,'timed':0,'tone':np.nan},index=p.index)
p2 = p.copy()
p2.iloc[-1,p.columns.get_loc('Close')] *= 1.25
assert features(p,daily).iloc[:-1].equals(features(p2,daily).iloc[:-1])
frame, stats = study(p,daily)
assert np.array_equal(frame.price,frame.sentiment)
assert np.array_equal(frame.price,frame.activity)
assert (frame.target>frame.index).all()
assert np.allclose(frame.prior*(1+frame.actual/100),frame.close)
print('Feature prefix, alignment, implied closes and identical-input parity passed.',stats['test'])
