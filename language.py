"""Evidence spans and issuer linking for exploratory analysis only."""
import re
import pandas as pd
from universe import NAMES
PATTERNS={
    'regulatory':r'antitrust|regulat\w*|FDA approval|patent dispute|ban on|lawsuit',
    'earnings':r'earnings|quarterly results|EPS',
    'profit':r'profits?|net income|margins?',
    'revenue':r'revenues?|sales',
    'dividend':r'dividends?',
    'merger':r'mergers?|merging',
    'acquisition':r'acquisition|acquire\w*|takeover',
    'management':r'CEO|CFO|chairman|steps down|resigns?',
    'credit':r'credit rating|rating downgrade|rating upgrade',
    'rates':r'rate cuts?|interest rates?|federal funds',
    'supply chain':r'supply chain|shortage|disruption|production halt',
    'partnership':r'partnership|collaboration',
    'product':r'launch\w*|new product|unveil\w*'
}
def mentions(text):
    return {k:m.group(0) for k,pattern in PATTERNS.items() if (m:=re.search(r'\b(?:'+pattern+r')\b',text,re.I))}
def entities(text):
    return [symbol for symbol,name in NAMES.items() if re.search(r'\b'+re.escape(name.replace(' Technologies',''))+r'\b',text,re.I)
            or re.search(r'\('+re.escape(symbol)+r'\)',text)
            or (len(symbol)>2 and re.search(r'\b'+re.escape(symbol)+r'\b',text))]
def classify(df):
    rows=[]
    for row in df.itertuples():
        labels=mentions(row.title)
        names=entities(row.title)
        rows.append(dict(available=row.available,title=row.title,url=row.url,issuers=', '.join(names),
            relevance='Multi-company' if len(names)>1 else ('Direct' if row.symbol in names else 'Provider tag'),
            aspects=', '.join(labels),evidence=' / '.join(labels.values()),tone=row.sentiment))
    return pd.DataFrame(rows)

if __name__=='__main__':
    # Development checks selected from late headlines without reading model probabilities.
    cases=[
        ('A','is Now Oversold','negative',None),
        ('A','Reminder: Upbound','neutral','dividend'),
        ('A','Boosts Genomic Profiling','positive','partnership'),
        ('A','Dips While Market Gains','negative',None),
        ('A','FDA Approval For PD','positive','regulatory'),
        ('A','Q4 23 Earnings Conference','neutral','earnings'),
        ('A','Q4 Profit Increases','positive','profit'),
        ('A','Outperform Recommendation','positive',None),
        ('AAPL','EU antitrust order in fight','negative','regulatory'),
        ('AAPL','Apple scales record high','positive',None),
        ('AAPL','clarify app store risk','neutral','regulatory'),
        ('AAPL','halt US sales of Series','negative','regulatory')]
    rows=[]
    for s,phrase,label,event in cases:
        news=pd.read_parquet(f'data/{s}/articles.parquet')
        r=news[news.title.str.contains(phrase,regex=False)].iloc[-1]
        pred=r[['positive','neutral','negative']].astype(float).idxmax()
        found=mentions(r.title)
        rows.append(dict(symbol=s,date=r.available.date(),tone=label,predicted=pred,expected_event=event,
                         detected=', '.join(found),event_match=event in found if event else not found))
    out=pd.DataFrame(rows)
    out.to_csv('results/nlp_checks.csv',index=False)
    print('Agreement',sum(out.tone==out.predicted),sum(out.event_match),len(out))
