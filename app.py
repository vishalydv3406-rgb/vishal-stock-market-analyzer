import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from universe import US,IN,NAMES,SECTOR,market
from analysis_tools import mature,drift,verify,anomalies,event_study,simulate,peer_panel
from rag import retrieve
from language import classify

st.set_page_config(page_title='Vishal Stock Market Analyzer',layout='wide')
st.markdown("""<style>
.block-container{padding-top:3.2rem;max-width:1540px}
h1,h2,h3{letter-spacing:-.04em}
[data-testid="stMetricValue"]{font-size:1.65rem;font-variant-numeric:tabular-nums}
[data-testid="stSidebar"] .block-container{padding-top:1rem}
[data-testid="stSidebar"] [role="radiogroup"]{gap:.28rem}
[data-testid="stSidebar"] label p{font-size:.91rem}
</style>""",unsafe_allow_html=True)
blue='#4977db'
green='#079a84'
red='#d06448'
pages=['Market overview','Sentiment intelligence','Technical analysis','AI forecasting','Market regimes','Financial events','Explainable AI','Research assistant','Scenario simulator','Anomalies','Stock relationships','Historical replay','Model comparison','Ablation results','Model monitoring','Project information']
def plot(fig,height=380):
    fig.update_layout(height=height,margin=dict(l=5,r=10,t=20,b=5),hovermode='x unified',
        legend=dict(orientation='h',y=-.14),xaxis_rangeslider_visible=False,colorway=[blue,green,red])
    st.plotly_chart(fig,width='stretch',config={'displayModeBar':False})
def lines(df):
    fig=go.Figure()
    for k in df: fig.add_scatter(x=df.index,y=df[k],name=k)
    plot(fig)
def show(df):
    st.dataframe(df,width='stretch',hide_index=True,column_config={'url':st.column_config.LinkColumn('Source',display_text='Open ↗')})
def metrics(items):
    for col,(label,value) in zip(st.columns(len(items)),items):
        col.metric(label,value)

@st.cache_data(show_spinner=False)
def read(path,stamp):
    return pd.read_parquet(path)
def parquet(path):
    return read(str(path),Path(path).stat().st_mtime_ns)
def js(path): return json.loads(Path(path).read_text())
def available(s,w): return Path(f'artifacts/{s}/{w}/manifest.json').exists()

with st.sidebar:
    st.markdown('### VISHAL\n**STOCK MARKET ANALYZER**')
    region=st.radio('Market',['US','India'],horizontal=True)
    universe=US if region=='US' else IN
    companies=[k for k in universe if available(k,20)]
    if not companies:
        st.info('No completed studies for this market. See the setup guide.')
        st.stop()
    s=st.selectbox('Company',companies,index=companies.index('AAPL') if 'AAPL' in companies else 0,format_func=lambda k:f'{k} · {NAMES[k]}')
    page=st.radio('Workspace',pages,index=3,label_visibility='collapsed')
    st.caption('Historical research · No live trading')
folder=Path('data')/s
currency='₹' if s in IN else '$'
st.caption(f'VISHAL STOCK MARKET ANALYZER   /   {market(s)} · {s}   /   {SECTOR[s].upper()}')
st.title(NAMES[s])
a,b,c=st.columns([1,1,2])
w=a.selectbox('Lookback · sessions',[v for v in (20,30,60) if available(s,v)])
h=b.selectbox('Horizon · sessions',[1,3,5])
out=Path('artifacts')/s/str(w)
try:
    cfg=js(out/'config.json')
    all_rows=parquet(out/'test.parquet')
    rows=all_rows[all_rows.h==h].reset_index(drop=True)
    scores=pd.read_csv(out/'scores.csv').query('h==@h')
    frame=parquet(folder/'frame.parquet')
    news=parquet(folder/'articles.parquet')
except (OSError,ValueError,KeyError) as e:
    st.error(f'Unable to read this experiment. Rebuild from the local snapshot. {e}')
    st.stop()
dates=rows.date.dt.strftime('%Y-%m-%d').tolist()
i=dates.index(c.select_slider('Replay date',dates,value=dates[-1],key=f'{s}-{w}'))
r=rows.iloc[i]
hist=frame.loc[:r.date]
x=hist.iloc[-1]
past=rows.iloc[:i+1]
done=mature(rows,r.date,h)
seen=news[news.available<=r.date].sort_values('available',ascending=False)
cut=pd.Timestamp(cfg['boundaries'][1])
st.caption(f"{page.upper()}   /   Cached through {frame.index[-1].date()}   /   {len(seen)} text records by replay date   /   "+('INR · adjusted returns · ex-date text only' if s in IN else 'USD · returns exclude dividends · Nasdaq headlines'))
if s in IN and page in [pages[1],pages[3],pages[7]]:
    st.warning('Sparse text coverage. NSE corporate actions enter one session after the ex-date. Original publication times are unavailable.')
if page==pages[0]:
    st.subheader(f'{region} market snapshot')
    summary=[]
    for k in companies:
        data=parquet(f'data/{k}/frame.parquet').loc[:r.date]
        if data.empty: continue
        v=data.iloc[-1]
        summary.append(dict(Ticker=k,Company=NAMES[k],Sector=SECTOR[k],Date=data.index[-1].date(),Close=v.spot,Daily=v.ret,Monthly=v.trend,Volatility=v.vol,Tone=v.tone))
    show(pd.DataFrame(summary).round(3))
    st.caption('Returns use the latest observation available by the selected date. Check each date before comparing.')
    peers=peer_panel(companies,r.date)
    st.subheader('Cumulative returns · last 60 sessions')
    lines(((1+peers/100).cumprod()-1)*100)
elif page==pages[1]:
    st.subheader('Abnormal sentiment')
    metrics([('Text sessions',f'{hist.has_news.mean():.1%}'),('Positive shocks',int((hist.shock>=2).sum())),('Negative shocks',int((hist.shock<=-2).sum())),('High volume',int((hist.burst>=2).sum()))])
    chart=go.Figure(go.Bar(x=hist.index,y=hist.shock,marker_color=np.where(hist.shock>=0,green,red)))
    for t in [-2,2]: chart.add_hline(y=t,line_dash='dot')
    plot(chart)
    st.caption('FinBERT positive minus negative probability, standardized against the previous 60 sessions. Sessions without text enter the baseline at zero.')
    lines(hist[['tone5','tone_vol','disagreement']].tail(120))
    if not seen.empty:
        with st.expander('Issuer links, financial aspects and evidence'):
            linked=classify(seen)
            st.caption('Rule-based mentions from the selected company universe. Each aspect inherits the headline tone. A provider tag alone does not establish relevance.')
            show(linked)
            aspect=linked.assign(aspect=linked.aspects.str.split(', ')).explode('aspect')
            st.dataframe(aspect[aspect.aspect!=''].groupby('aspect').tone.agg(['size','mean']))
            if Path('data/index.parquet').exists():
                indexed=parquet('data/index.parquet')
                indexed=indexed[(indexed.symbol==s)&(indexed.available<=r.date)&indexed.type.isin(['News','Corporate action'])]
                st.caption('Offline MiniLM clusters use the entire archive. They are descriptive and excluded from all forecasts.')
                show(indexed.groupby('topic').agg(records=('title','size'),example=('title','first')).reset_index())
    data=seen.join(hist[['shock','burst','conflict_z','event_z']],on='available')
    if st.checkbox('Only absolute sentiment shocks of two or more'): data=data[data.shock.abs()>=2]
    show(data[['available','title','positive','negative','neutral','sentiment','shock','burst','conflict_z','event_z','url']])
elif page==pages[2]:
    st.subheader('Price history')
    bars=hist.tail(st.select_slider('Trading sessions',[30,60,120,250],value=120))
    fig=go.Figure(go.Candlestick(x=bars.index,open=bars.open,high=bars.high,low=bars.low,close=bars.close,name='OHLC'))
    for key in ['sma','ema']: fig.add_scatter(x=bars.index,y=bars[key],name=key.upper())
    plot(fig)
    st.caption('Indian OHLC charts use a continuous adjusted index rebased to the first close. The overview shows unadjusted spot prices.')
    indicators=st.multiselect('Indicators',['rsi','macd','bb_width','atr','obv','vol_z','trend','relative','shares'],default=['rsi'])
    if indicators: lines(bars[indicators])
elif page==pages[3]:
    metrics([('Close',f'{currency}{x.spot:,.2f}'),('Adaptive return',f'{r.pred:+.2f}%'),('90% target band',f'{r.lower:+.2f} to {r.upper:+.2f}%'),('Regime',r.regime)])
    if r.lower<=0<=r.upper: st.info('Direction withheld. The calibrated range includes both gains and losses.')
    st.caption(f'Implied value {currency}{x.spot*(1+r.pred/100):,.2f}  ·  Logistic probability of a gain {r.prob_up_logistic:.1%}  ·  Estimated realized volatility {r.risk_estimate:.2f}%')
    st.subheader('Forecast and realized returns')
    fig=go.Figure()
    for key,name in [('upper','Upper'),('lower','Calibration band'),('pred','Adaptive'),('actual','Realized')]:
        df=done if key=='actual' else past
        fig.add_scatter(x=df.date,y=df[key],name=name,fill='tonexty' if key=='lower' else None,
            fillcolor='rgba(73,119,219,.16)',showlegend=key!='upper',line=dict(color=green if key=='actual' else blue,width=.6 if key in ['upper','lower'] else 2))
    fig.update_yaxes(ticksuffix='%')
    plot(fig)
    st.subheader('All horizons at this origin')
    show(all_rows.loc[all_rows.date==r.date,['h','pred','lower','upper','q05','TFT','q95','prob_up_logistic','risk_estimate']])
    st.caption('q05, TFT and q95 are the transformer quantiles. The adaptive interval uses separate calibration errors.')
elif page==pages[4]:
    st.subheader('Filtered regime probabilities')
    lines(past.set_index('date')[['Quiet','Moderate','Volatile']])
    st.subheader('Model weights')
    fig=go.Figure()
    for k in ['tree','lstm','tft']: fig.add_scatter(x=past.date,y=past[k],name=k.upper(),stackgroup='one')
    plot(fig,285)
    st.caption('The HMM uses volatility, trend, drawdown, market return and sentiment volatility. Validation errors determine weights using regime probabilities, context and TFT uncertainty.')
elif page==pages[5]:
    st.subheader('Event study')
    selected=st.selectbox('Mention',['All']+sorted(seen.event.dropna().unique()))
    sub=seen if selected=='All' else seen[seen.event==selected]
    width=st.slider('Sessions on each side',2,15,5)
    study=event_study(hist,sub,width)
    if len(study):
        plot(go.Figure(go.Histogram(x=study.CAR,nbinsx=18,marker_color=blue)))
        st.caption('Cumulative abnormal return in percentage points from availability through day +k−1. Market proxy uses the S&P 500 or Nifty 50. Excludes incomplete windows.')
        show(study)
    else: st.info('No mature events for this selection.')
    show(sub[['available','title','event','url']])
    st.caption('Keyword mentions identify candidates. Timing alone cannot establish causation.')
elif page==pages[6]:
    st.subheader('Ensemble contributions')
    table=pd.DataFrame({'Model':['XGBoost','LSTM','TFT'],'Weight':[r.tree,r.lstm,r.tft],'Return (%)':[r.XGBoost,r.LSTM,r.TFT]})
    table['Contribution (pp)']=table.Weight*table['Return (%)']
    show(table)
    st.caption(f"Context weighting shifted the result by {r.pred-r['F Static']:+.3f} pp compared with static validation weights.")
    st.subheader('TreeSHAP · XGBoost component')
    attrs=np.load(out/'shap.npy')[i,[1,3,5].index(h)]
    values=pd.Series(attrs[:-1],index=list(cfg['mean'])).sort_values(key=abs).tail(12)
    plot(go.Figure(go.Bar(y=values.index,x=values,orientation='h',marker_color=np.where(values>=0,green,red))))
    st.caption(f'Tree baseline {attrs[-1]:+.3f}%. These associations explain the tree component only.')
    st.caption(f'The two largest absolute tree attributions were {values.index[-1]} ({values.iloc[-1]:+.3f} pp) and {values.index[-2]} ({values.iloc[-2]:+.3f} pp).')
    sensitivity=out.parent/f'sensitivity_{w}.npy'
    if sensitivity.exists():
        salience=np.load(sensitivity)[i,[1,3,5].index(h)]
        st.subheader('TFT sensitivity by input session')
        plot(go.Figure(go.Bar(x=hist.tail(w).index,y=salience,marker_color=blue)),260)
        st.caption('Absolute gradient times standardized input, summed across features. This measures local sensitivity of the median forecast and does not imply causation.')
    if not x.has_news: st.caption('No text was available on this session.')
    show(seen[['available','title','url']].head(3))
elif page==pages[7]:
    st.subheader('Ask the archive')
    st.caption('Extractive answers use only evidence available by the replay date. Open each citation to check the original context.')
    dense=Path('data/index.parquet').exists() and Path('data/minilm/model.safetensors').exists()
    if dense:
        corpus=parquet('data/index.parquet')
        pool=corpus[corpus.symbol.isin([s,'US'] if s in US else [s]) & (corpus.available<=r.date)]
    else: pool=seen
    kind=st.selectbox('Document type',['All']+sorted(pool.type.unique()))
    event=st.selectbox('Event',['All']+sorted(pool.event.dropna().unique()))
    query=st.text_input('Question','What dividend was announced?' if s in IN else 'What did the company report about earnings?',max_chars=400)
    hits=[]
    if query.lower().strip() in ('forecast','explain forecast','model performance','historical mae'):
        if query.lower().strip() in ('forecast','explain forecast'):
            st.write(f'The {h}-session ensemble estimate was {r.pred:+.3f}%, with an interval of {r.lower:+.3f}% to {r.upper:+.3f}%.')
            st.caption(f'[1] Local experiment {s}, {w} sessions, {r.date.date()} · AI forecasting and Explainable AI')
            show(past.tail(1)[['date','pred','lower','upper','tree','lstm','tft']])
        elif len(done):
            st.write(f'Adaptive mean absolute error was {(done.pred-done.actual).abs().mean():.3f} percentage points on {len(done)} mature forecasts.')
            st.caption(f'[1] Historical replay · {s}, {w} sessions, horizon {h}, through {r.date.date()}')
            show(done[['date','pred','actual']])
        else: st.info('No mature forecasts at this date.')
        st.stop()
    st.caption('For local evidence, enter “explain forecast” or “model performance”.')
    if dense:
        try:
            from indexer import search
            with st.spinner('Ranking dated evidence…'): hits=search(pool,s,r.date,query,kind,event)
        except (ImportError,OSError,RuntimeError):
            dense=False
    if not dense:
        st.caption('Lightweight lexical search')
        hits=retrieve(pool if kind=='All' else pool[pool.type==kind],query,r.date,None if event=='All' else event)
    if not hits: st.info('Insufficient matching evidence in this archive.')
    for j,hit in enumerate(hits,1):
        st.text(hit['title'])
        st.link_button(f"[{j}] {hit['type']} · {hit['published'].date()}",hit['url'])
elif page==pages[8]:
    st.subheader('Hypothetical XGBoost sensitivity')
    st.caption('Only selected standardized inputs change. Other indicators and the remaining ensemble models stay fixed. These are model sensitivities, not causal predictions.')
    changes={}
    for col,k in zip(st.columns(3)*2,['tone','count','vol','yield10','fx','market']):
        changes[k]=col.number_input(k,value=float(x[k]),format='%.4f',key=f'{k}-{s}-{i}-{w}')
    if abs(changes['tone'])>1 or min(changes['vol'],changes['count'],changes['fx'])<0: st.error('Use valid sentiment, volume, volatility and FX values.')
    else:
        try:
            pred,flags=simulate(out,cfg,h,x,changes)
            metrics([('Original tree',f'{pred[0]:+.3f}%'),('Scenario tree',f'{pred[1]:+.3f}%'),('Change',f'{pred[1]-pred[0]:+.3f} pp')])
            if flags: st.warning('Beyond three training standard deviations · '+', '.join(flags))
        except (ImportError,ValueError,OSError) as exc: st.warning(f'Scenario unavailable · {exc}')
elif page==pages[9]:
    st.subheader('Isolation Forest and trailing deviations')
    events=anomalies(hist,cut)
    st.caption('Positive scores exceed the fitted isolation threshold. The table also includes individual deviations of at least three. These observations do not establish misconduct.')
    show(events.join(seen.groupby('available').title.first()).rename_axis('date').reset_index())
elif page==pages[10]:
    st.subheader('Rolling stock relationships')
    corr=peer_panel(companies,r.date).corr(min_periods=30).dropna(how='all').dropna(axis=1,how='all')
    threshold=st.slider('Minimum absolute correlation',0.,1.,.2,.05)
    theta=np.arange(len(corr))*2*np.pi/max(len(corr),1)
    xy=np.array([np.cos(theta),np.sin(theta)])
    fig=go.Figure()
    for j in range(len(corr)):
        for k in range(j):
            rho=corr.iloc[j,k]
            if abs(rho)>=threshold:
                fig.add_scatter(x=xy[0,[j,k]],y=xy[1,[j,k]],mode='lines',line=dict(width=1+5*abs(rho),color=green if rho>0 else red),hovertemplate=f'{rho:.2f}<extra></extra>')
    fig.add_scatter(x=xy[0],y=xy[1],mode='markers+text',text=corr.index.tolist(),textposition='top center',marker=dict(size=20,color=blue))
    fig.update_layout(showlegend=False,xaxis_visible=False,yaxis_visible=False,hovermode='closest')
    fig.update_yaxes(range=[-1.3,1.3])
    plot(fig)
    st.dataframe(corr.round(3))
    st.caption('60-session return correlations with at least 30 observations. Graph convolution uses positive edges and self-loops. Correlation does not prove contagion.')
elif page==pages[11]:
    st.subheader('Matured forecasts')
    if done.empty: st.info('Move the replay date forward to see outcomes.')
    else:
        metrics([('Mature origins',len(done)),('MAE',f'{(done.actual-done.pred).abs().mean():.3f} pp'),('Coverage',f'{done.covered.mean():.1%}')])
        show(done[['date','actual','pred','lower','upper','covered','regime']].iloc[::-1])
    with st.expander('Full experiment · expanding-window XGBoost'):
        show(pd.DataFrame(js(out/'folds.json')))
elif page==pages[12]:
    st.subheader('Full chronological holdout')
    st.caption('Includes observations after the selected date. Negative delta bounds favor the adaptive model. Bounds use a paired 95% block bootstrap.')
    metrics([('Origins',len(rows)),('Coverage',f'{rows.covered.mean():.1%}'),('Width',f'{(rows.upper-rows.lower).mean():.2f} pp')])
    table=scores
    if Path('results/supplement.csv').exists():
        extra=pd.read_csv('results/supplement.csv')
        table=pd.concat([scores,extra[(extra.stock==s)&(extra.window==w)&(extra.h==h)][['h','model','MAE','RMSE','direction']]])
        st.caption('Supplementary ARIMA, GRU and Graph GRU rows include MAE, RMSE and direction only.')
    show(table.sort_values('MAE'))
    st.dataframe(rows.groupby('regime').covered.agg(['size','mean']))
    show(pd.DataFrame(js(out/'calibration.json')))
elif page==pages[13]:
    st.subheader('Matched ablations · full test period')
    labels=['A Price','B Technical','C Sentiment','D Events','E Macro','XGBoost','F Static','G Adaptive numerical','H Adaptive multimodal','I Graph convolution']
    values=scores.set_index('model').loc[labels].MAE
    plot(go.Figure(go.Bar(x=values,y=values.index,orientation='h',marker_color=blue)))
    st.caption('A–E add modalities to a tree. XGBoost adds shocks. F–H compare ensembles. I is a standalone GCN.')
    st.subheader('Permutation importance · change in tree MAE')
    imp=pd.DataFrame(js(out/'permutation.json'),index=[1,3,5]).loc[h].sort_values().tail(12)
    plot(go.Figure(go.Bar(x=imp,y=imp.index,orientation='h',marker_color=green)))
elif page==pages[14]:
    st.subheader('Model monitoring')
    shift=drift(hist,cut)
    metrics([('Snapshot age',f'{(pd.Timestamp.today().normalize()-frame.index[-1]).days} days'),('Max PSI',f'{shift.max():.3f}'),('Artifacts','Verified' if verify(out) else 'Mismatch')])
    st.caption('Latest 60 sessions against the pre-validation distribution. Review high shifts before retraining. This historical snapshot is unsuitable for live forecasts.')
    if shift.max()>.25: st.warning('Drift review recommended. At least one PSI exceeds the 0.25 heuristic.')
    st.dataframe(shift.rename('PSI'))
    if len(done)>=10:
        err=done.set_index('date')
        rolling=err[['pred','Persistence','F Static']].sub(err.actual,axis=0).abs().rolling(10).mean().dropna()
        lines(rolling)
        if rolling.pred.iloc[-1]>rolling.Persistence.iloc[-1]: st.warning('Recent 10-origin adaptive MAE exceeds persistence. Review before promotion.')
    st.json(js(out/'manifest.json'),expanded=False)
else:
    st.subheader('BCSE306L · Artificial Intelligence')
    st.write('VIT Chennai · Multimodal forecasting with explainable AI and uncertainty quantification')
    st.write('Historical replay uses separate US and Indian studies. The model suite compares prices, text, events, macro inputs, shocks and graph structure. Use the evaluation pages for measured results.')
    st.json(js(folder/'audit.json'))
    st.json(cfg['boundaries'])
