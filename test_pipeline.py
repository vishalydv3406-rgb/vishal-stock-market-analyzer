from train import *
from prepare import features,shock
from rag import retrieve

def test_shock():
    series=pd.Series([0.]*60+[.9,-1])
    assert shock(series)[60]==9
    assert shock(series)[60]==shock(series[:-1])[60]

def test_news_and_yield_lag():
    idx=pd.bdate_range('2022-01-03',periods=85)
    prices=pd.DataFrame({k:np.arange(85)+10 for k in ['open','close','low','high','volume']},index=idx)
    news=pd.DataFrame(dict(published=[pd.Timestamp(idx[69],tz='UTC')],sentiment=[.5],title=['Earnings rise']))
    x,n=features(prices,prices,news)
    assert n.available[0]==idx[70] and not x.has_news.iloc[69]
    assert x.yield10.iloc[70]==prices.close.iloc[69]

def test_filter_is_causal():
    z=np.random.default_rng(2).normal(size=(180,3))
    p,_=filtered(z,100)
    z[140:]=99
    q,_=filtered(z,100)
    np.testing.assert_allclose(p[:140],q[:140])

def test_weights():
    rng=np.random.default_rng(3)
    p=rng.normal(size=(120,3,3))
    y=rng.normal(size=(120,3))
    regimes=np.eye(3)[np.arange(120)%3]
    s,w=weights(p,y,regimes,slice(50,80))
    y[80:]+=12345
    assert (w>=0).all()
    np.testing.assert_allclose(w.sum(-1),1)
    np.testing.assert_allclose(w,weights(p,y,regimes,slice(50,80))[1])
    assert not np.allclose(w[0],w[1])

def test_interval():
    assert radius(np.arange(19))==17

def test_tft():
    torch.set_num_threads(2)
    m=TFT(5).eval()
    pred=m(torch.randn(4,20,5))
    assert pred.shape==(4,3,3)
    assert (pred.diff(dim=-1)>=0).all()

def test_temporal_retrieval():
    news=pd.DataFrame(dict(title=['Earnings jump','Earnings plunge'],available=pd.to_datetime(['2020-02-01','2020-02-03'])))
    assert [i['title'] for i in retrieve(news,'earnings','2020-02-02')]==['Earnings jump']
    assert not retrieve(news,'unknown','2020-02-02')

def test_actual_outputs():
    for folder in Path('artifacts').glob('*/*'):
        if not folder.is_dir(): continue
        df=pd.read_parquet(folder/'test.parquet')
        cfg=json.loads((folder/'config.json').read_text())
        frame=pd.read_parquet(f'data/{folder.parent.name}/frame.parquet')
        dates=frame.index.get_indexer(pd.to_datetime(cfg['boundaries']))
        assert (np.diff(dates)>5).all()
        shap=np.load(folder/'shap.npy')
        for j,h in enumerate(H):
            rows=df[df.h==h]
            np.testing.assert_allclose(rows.XGBoost,shap[:,j].sum(1),atol=1e-5)
            np.testing.assert_allclose(rows.actual,100*(frame.close.shift(-h)/frame.close-1).loc[rows.date])
            np.testing.assert_allclose(rows.pred,rows.tree*rows.XGBoost+rows.lstm*rows.LSTM+rows.tft*rows.TFT)

def test_dashboard():
    from streamlit.testing.v1 import AppTest
    a=AppTest.from_file('app.py').run(timeout=60)
    assert not a.exception
    if Path('artifacts/AA/60/scores.csv').exists():
        def choose(label,value):
            next(k for k in a.selectbox if k.label==label).set_value(value).run(timeout=60)
        choose('Company','AA')
        choose('Lookback · sessions',60)
        choose('Horizon · sessions',5)
        assert not a.exception and len(a.metric)==4
        for region in ['US','India']:
            a.radio[0].set_value(region).run(timeout=60)
            for page in a.radio[1].options:
                a.radio[1].set_value(page).run(timeout=60)
                assert not a.exception, (region,page)
                assert not a.error,(region,page)

def test_real_data_boundaries():
    from analysis_tools import verify,simulate,mature
    from universe import NAMES
    for s in NAMES:
        if not Path(f'data/{s}/frame.parquet').exists(): continue
        news=pd.read_parquet(f'data/{s}/articles.parquet')
        assert (news.available>news.published.dt.tz_localize(None).dt.normalize()).all()
        np.testing.assert_allclose(news[['positive','negative','neutral']].sum(axis=1),1,atol=1e-5)
        folder=Path(f'artifacts/{s}/20')
        assert verify(folder)
        cfg=json.loads((folder/'config.json').read_text())
        test=pd.read_parquet(folder/'test.parquet').query('h==3')
        np.testing.assert_allclose(test[['Quiet','Moderate','Volatile']].sum(axis=1),1)
        assert len(mature(test,test.date.iloc[7],3))==5
        frame=pd.read_parquet(f'data/{s}/frame.parquet')
        p,_=simulate(folder,cfg,3,frame.loc[test.date.iloc[-1]],{})
        np.testing.assert_allclose(p,test.XGBoost.iloc[-1],atol=1e-5)

def test_dense_time_and_market():
    path=Path('data/index.parquet')
    if not path.exists():
        import pytest
        pytest.skip('Full text index required')
    from indexer import search
    corpus=pd.read_parquet(path)
    query='Apple revenue from services in the fourth quarter'
    assert not search(corpus,'AAPL','2022-10-27',query,'Annual report')
    assert not search(corpus,'TCS','2025-10-01',query,'Annual report')
    hits=search(corpus,'AAPL','2023-12-01',query,'Quarterly results')
    assert hits and all(r['url'].startswith('https://www.apple.com/') for r in hits)
    assert all(r['available']<=pd.Timestamp('2023-12-01') for r in hits)
    hits=search(corpus,'AAPL','2023-12-01','iPhone net sales','Annual report')
    assert hits and '#page=' in hits[0]['url']

def test_public_aggregates():
    public=json.loads(Path('docs/results.json').read_text())
    assert len(public)==99
    assert all(len(row['models'])==21 for row in public)
    assert all(not {'title','url','close','text','actual','article'}.intersection(row) for row in public)

def test_issuer_evidence():
    from language import entities,mentions
    assert entities('Apple announces a dividend')==['AAPL']
    assert not entities('A company announces Q4 earnings')
    assert mentions('Apple announces a dividend')['dividend']=='dividend'

def test_arima_causality():
    from supplement import integrated
    series=pd.Series(np.random.default_rng(4).normal(size=100).cumsum()/100)
    baseline=integrated(series,50)
    series.iloc[70:]+=1
    np.testing.assert_allclose(integrated(series,50)[:70],baseline[:70])

def test_supplement():
    primary=pd.read_csv('results/summary.csv')
    extra=pd.read_csv('results/supplement.csv')
    for key,group in extra.groupby(['stock','window','h']):
        s,w,h=key
        row=primary[(primary.stock==s)&(primary.window==w)&(primary.h==h)].iloc[0]
        assert len(group)==3 and (group.n==row.n).all()
        local=Path(f'artifacts/{s}/sensitivity_{w}.npy')
        if local.exists():
            v=np.load(local)
            assert v.shape==(row.n,3,w) and np.isfinite(v).all()

def test_model_compatibility():
    if not Path('finbert/assembled.bin').exists() or not Path('data/index.parquet').exists():
        import pytest
        pytest.skip('Private model checks require prepared inputs')
    from prepare import sentiment
    from indexer import encode
    sample=pd.read_parquet('data/AAPL/articles.parquet').iloc[:12]
    recomputed=sentiment(sample)
    np.testing.assert_allclose(recomputed.sentiment,sample.sentiment,atol=1e-5)
    records=pd.read_parquet('data/index.parquet').iloc[:4]
    np.testing.assert_allclose(encode(records.title.tolist()),np.stack(records.embedding),atol=1e-5)
