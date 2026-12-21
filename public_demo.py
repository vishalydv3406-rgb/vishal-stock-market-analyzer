"""Export derived aggregate metrics only. No raw bars, documents or model weights."""
import pandas as pd
import json
from pathlib import Path
from universe import NAMES
rows=pd.read_csv('results/summary.csv')
scores=pd.read_csv('results/comparisons.csv')
scores=pd.concat([scores,pd.read_csv('results/supplement.csv')],ignore_index=True)
demo=[]
for r in rows.to_dict('records'):
    subset=scores[(scores.stock==r['stock']) & (scores.window==r['window']) & (scores.h==r['h'])]
    r['company']=NAMES[r['stock']]
    r['models']=subset[['model','MAE','RMSE','direction','delta_low','delta_high']].to_dict('records')
    demo.append(r)
Path('docs').mkdir(exist_ok=True)
Path('docs/results.json').write_text(pd.DataFrame(demo).to_json(orient='records',double_precision=6))
