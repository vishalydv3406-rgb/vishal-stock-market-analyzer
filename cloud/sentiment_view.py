"""Serve computed test predictions without loading headline text or weights."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent / 'nse'
NAMES = {'price':'LSTM · market only','activity':'LSTM · market + count',
         'sentiment':'LSTM · count + tone + market','forest':'Random forest','zero':'Last close'}


def load(ticker):
    return pd.read_csv(ROOT / (ticker+'.csv'),parse_dates=['origin','target'])


def metrics(d):
    rows = {}
    for name, label in NAMES.items():
        delta = d[name]-d.actual
        valid = d.actual.ne(0)
        direction = (np.sign(d.loc[valid,name])==np.sign(d.loc[valid,'actual'])).mean()
        rows[label] = [delta.abs().mean(), (delta.pow(2).mean())**.5,
                       (d.prior*(1+d[name]/100)-d.close).abs().mean(),
                       np.nan if name=='zero' else direction*100]
    return pd.DataFrame.from_dict(rows,orient='index',
        columns=['MAE (pp)','RMSE (pp)','Close MAE (₹)','Direction (%)'])


def paired_interval(d, reference):
    """Resample paired errors in consecutive ten-origin blocks."""
    error = (d.sentiment-d.actual).abs() - (d[reference]-d.actual).abs()
    size = len(d)
    rng = np.random.default_rng(42)
    starts = rng.integers(size,size=(2000,(size+9)//10))
    idx = ((starts[:,:,None]+np.arange(10))%size).reshape(2000,-1)[:,:size]
    return np.quantile(error.to_numpy()[idx].mean(axis=1),[.025,.975])


def inspect_day(frame):
    st.subheader('Replay one forecast')
    day = st.selectbox('Target session',frame.target.dt.date.tolist()[::-1])
    r = frame.loc[frame.target.dt.date==day].iloc[0]
    st.caption(f"Origin {r.origin.date()} · 15:30 IST convention · {int(r['count'])} headlines, {int(r.timed)} with clock times")
    cols = st.columns(4)
    for col,name,value in zip(cols,['Previous close','Market LSTM','News LSTM','Observed close'],
                               [r.prior,r.prior*(1+r.price/100),r.prior*(1+r.sentiment/100),r.close]):
        col.metric(name,f'₹{value:,.2f}')
    if r['count']:
        st.write(f"Origin sentiment • Positive {r.positive:.1%} · Neutral {r.neutral:.1%} · Negative {r.negative:.1%} · Tone {r.tone:+.3f}")
    else:
        st.caption('No origin headlines. Older news may still appear in the 20-session window.')
    st.caption(f"Next-session return • Forecast {r.sentiment:+.3f}% · Observed {r.actual:+.3f}% · Absolute error {abs(r.sentiment-r.actual):.3f} pp")


def show():
    audit = json.loads((ROOT/'audit.json').read_text())
    issuers = audit['issuers']
    st.title('Does news improve next-day forecasts?')
    st.caption('NSE · Historical holdout · 20 sessions of inputs → next observed close')
    company,scope = st.columns([2,3])
    ticker = company.selectbox('NSE company',list(issuers))
    subset = scope.selectbox('Test origins',['All sessions','Any headline','Timed headline present','No headlines'])
    d = load(ticker)
    stats = issuers[ticker]
    st.caption(f"Full study • {audit['unique']:,} distinct headlines across six stocks. "
               f"{ticker} • {stats['news']:,} matched headlines, {stats['timed']:,} with clock times. "
               "All other headlines enter on a later trading date.")
    mask = {'All sessions':d['count']>=0,'Any headline':d['count']>0,
            'Timed headline present':d.timed>0,'No headlines':d['count']==0}[subset]
    chosen = d[mask].copy()
    if chosen.empty:
        st.info('No test sessions meet this filter.')
        return
    m = metrics(chosen)
    price,activity,tone = m.iloc[:3,0]
    cols = st.columns(4)
    cols[0].metric('Test sessions',len(chosen))
    cols[1].metric('Market LSTM MAE',f'{price:.3f} pp')
    cols[2].metric('With news MAE',f'{tone:.3f} pp')
    cols[3].metric('Tone vs count',f'{tone-activity:+.3f} pp')
    st.write(f"Adding count and tone {'reduced' if tone < price else 'increased' if tone > price else 'did not change'} "
             f"mean absolute error by {abs(tone-price):.4f} percentage points vs market alone. "
             "The count-only model helps isolate the contribution of tone.")
    if subset=='All sessions':
        low,high = paired_interval(d,'activity')
        st.caption(f"Tone vs count alone • 95% paired interval [{low:.4f}, {high:.4f}] pp. " +
                   ('Includes zero.' if low<=0<=high else 'Excludes zero in this sample.'))
        lo,hi = stats['ci']
        st.caption(f"95% paired block bootstrap interval for news minus market MAE [{lo:.4f}, {hi:.4f}] pp. "
                   + ('Includes zero. The direction of the difference is uncertain.' if lo<=0<=hi else
                      'Exploratory interval. It does not adjust for comparing six companies.'))
    else:
        st.caption('Descriptive subset only. A 20-session input can contain earlier news even on a quiet day.')
    forecast, signal, comparison, audit_tab = st.tabs(['Closing price','FinBERT signals','All companies','Study design'])
    with forecast:
        span = st.select_slider('Most recent matching observations',options=['20','60','120','All'],value='60')
        tail = chosen if span=='All' else chosen.tail(int(span))
        chart = tail.set_index('target')
        values = pd.DataFrame({'Actual close':chart.close,
            'Market LSTM':chart.prior*(1+chart.price/100),
            'News LSTM':chart.prior*(1+chart.sentiment/100)})
        st.line_chart(values,y_label='Close (₹)',color=['#17a398','#dd8643','#7770d8'])
        st.caption('Price chart uses target dates and the source close series. Metrics use all matching test rows. Each estimate uses the preceding observed close.')
        st.dataframe(m.round(4),width='stretch')
        st.caption('Return errors in percentage points. Direction excludes flat outcomes. The unchanged-price baseline makes no directional call.')
        export = chosen.set_index('target')
        for k in NAMES:
            export[k+'_close'] = export.prior*(1+export[k]/100)
        st.download_button('Download aligned test results',export.to_csv(),ticker+'-study.csv','text/csv')
        inspect_day(chosen)
    with signal:
        st.caption('Displayed by forecast origin. Tone is mean positive minus negative probability. Missing news is distinct from neutral sentiment.')
        signals = chosen.set_index('origin')
        st.bar_chart(signals[['count','timed']].assign(date_only=signals['count']-signals.timed)[['date_only','timed']],stack=True)
        active = signals[signals['count']>0]
        if not active.empty:
            st.line_chart(active[['positive','neutral','negative']])
            st.bar_chart(active.tone)
            st.dataframe(active[['target','count','timed','positive','neutral','negative','tone']].sort_index(ascending=False))
        else:
            st.info('No headline scores for these origins.')
    with comparison:
        rows = []
        for symbol,info in issuers.items():
            a,b,c,rf,z = metrics(load(symbol)).iloc[:,0]
            rows.append([symbol,info['news'],info['timed'],a,b,c,rf,z,c-a,c-b])
        table = pd.DataFrame(rows,columns=['Ticker','News','Timed','Market','Count','News LSTM','Forest','Last close','Δ vs market','Δ vs count']).set_index('Ticker')
        st.write(f"News LSTM had lower MAE than market alone for {int((table['Δ vs market']<0).sum())} of 6 issuers, and lower MAE than count alone for {int((table['Δ vs count']<0).sum())} of 6.")
        st.dataframe(table.round(4))
        st.caption('Full holdout regardless of filters. Negative differences mean lower error. News counts cover all years. Multi-company headlines can count for multiple issuers.')
        st.bar_chart(table[['Δ vs market','Δ vs count']],stack=False)
    with audit_tab:
        st.write('The same network, data windows, three seeds and training schedule are used in each LSTM arm. Masked input channels keep the parameter counts identical. Scores are computed from the mean forecast across seeds.')
        st.write('Training targets precede January 2024. Validation covers January through August 2024. Test targets begin September 2024. No hyperparameters are selected on test results.')
        st.write('Clock times are assumed to be Indian local time. Headlines at or after 15:30 roll forward. Date-only items are delayed until the next observed trading date. Publication and archive ingestion times may differ. The cutoff is a convention, including on special sessions.')
        st.write('FinBERT is a pretrained English model. Ticker matching is rule-based. A headline can discuss several firms with different implications. Historical prices may reflect subsequent corporate-action adjustments.')
        st.write('Source composition · full study')
        st.bar_chart(pd.Series(stats['publishers'],name='Headlines'))
        st.write('Test MAE across individual seeds (pp)')
        st.dataframe(pd.DataFrame(stats['seed_test_mae'],index=['Seed 17','Seed 43','Seed 79']))
        st.json(stats)
        st.markdown('[Reproduction instructions and data sources](https://github.com/vishalydv3406-rgb/vishal-stock-market-analyzer/tree/main/nse_study)')
