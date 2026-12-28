from pathlib import Path
import json
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

root = Path(__file__).resolve().parent/'nse'
meta = json.loads((root/'audit.json').read_text())
assert len(meta['issuers']) == 6
for company,study in meta['issuers'].items():
    d = pd.read_csv(root/(company+'.csv'))
    assert len(d)==study['test'] and d.target.is_unique
    assert (d.origin<d.target).all() and d.target.min()>='2024-09-01'
    assert (d.timed<=d['count']).all()
    assert d.timed.sum() == study['timed']
    assert np.allclose(d.prior*(1+d.actual/100),d.close,atol=.0001)
    assert np.isfinite(d[['price','sentiment','forest','activity']]).all().all()
    assert d.loc[d['count']==0,'tone'].isna().all()
    assert np.allclose(d.loc[d['count']>0,['positive','neutral','negative']].sum(axis=1),1,atol=.00001)
app = AppTest.from_file('cloud/streamlit_app.py',default_timeout=90).run()
app.radio[0].set_value('NSE sentiment').run()
assert not app.exception and len(app.metric)==8
for ticker in meta['issuers']:
    app.selectbox[0].set_value(ticker).run()
    assert not app.exception and len(app.metric)==8
for subset in app.selectbox[1].options:
    app.selectbox[1].set_value(subset).run()
    assert not app.exception
print('All NSE files, company selections and filters passed')
