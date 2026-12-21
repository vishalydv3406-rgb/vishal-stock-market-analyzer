from pathlib import Path
import pandas as pd
import json,duckdb
from universe import NAMES,IN,SECTOR
from analysis_tools import verify
reports=Path('results')
reports.mkdir(exist_ok=True)
tables=[]
details=[]
for stock in NAMES:
    group=dict(country='India' if stock in IN else 'US',sector=SECTOR[stock])
    audit=json.loads(Path(f'data/{stock}/audit.json').read_text())
    news=pd.read_parquet(f'data/{stock}/articles.parquet')
    frame=pd.read_parquet(f'data/{stock}/frame.parquet')
    audit.update(midnight_utc=int((news.published.dt.hour==0).sum()),shocks=int((frame.shock.abs()>=2).sum()))
    (reports/f'{stock}.json').write_text(json.dumps(audit,indent=2))
    for window in [20,30,60]:
        folder=Path(f'artifacts/{stock}/{window}')
        assert verify(folder)
        scores=pd.read_csv(folder/'scores.csv')
        test=pd.read_parquet(folder/'test.parquet')
        tables.append(scores.assign(stock=stock,window=window,**group))
        for h,rows in test.groupby('h'):
            details.append(dict(**group,stock=stock,window=window,h=h,start=rows.date.min().date(),end=rows.date.max().date(),
                n=len(rows),coverage=rows.covered.mean(),width=(rows.upper-rows.lower).mean(),
                **scores[scores.h==h].set_index('model').MAE.to_dict()))
scores=pd.concat(tables)
scores.to_csv(reports/'comparisons.csv',index=False)
summary=pd.DataFrame(details)
summary.to_csv(reports/'summary.csv',index=False)
print(duckdb.sql("""select country,count(*) as settings, sum(("H Adaptive multimodal"<Persistence)::int) as wins,
sum(("H Adaptive multimodal"<"F Static")::int) as beats_static,
sum(("H Adaptive multimodal"<"G Adaptive numerical")::int) as beats_numeric,
sum(("H Adaptive multimodal"<"TFT")::int) as beats_tft,
sum(("C Sentiment"<"B Technical")::int) as text_gain,sum(("XGBoost"<"E Macro")::int) as shock_gain,
avg(coverage),min(coverage),max(coverage),avg(width) from summary group by country""").df().to_string(index=False))
print(duckdb.sql("""select country,model,sum((delta_high<0)::int) as better,sum((delta_low>0)::int) as worse from scores
where model in ('Persistence','F Static','G Adaptive numerical','TFT') group by country,model""").df().to_string(index=False))
for model in ['Persistence','F Static','G Adaptive numerical','TFT']:
    comp=scores[scores.model==model]
    print(model,'wins',sum(summary['H Adaptive multimodal']<summary[model]),'CI wins',sum(comp.delta_high<0),'CI losses',sum(comp.delta_low>0))
