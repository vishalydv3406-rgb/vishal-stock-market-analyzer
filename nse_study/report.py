"""Write the review table from the published, rounded prediction rows."""
from pathlib import Path
import json
import pandas as pd

root = Path(__file__).resolve().parents[1]/'cloud'/'nse'
a = json.loads((root/'audit.json').read_text())
summary = []
for name, info in a['issuers'].items():
    df = pd.read_csv(root/(name+'.csv'))
    mae = df[['price','activity','sentiment','forest','zero']].sub(df.actual,axis=0).abs().mean()
    summary.append([name,info['news'],info['timed'],len(df),*mae,
                    mae.sentiment-mae.price,mae.sentiment-mae.activity])
table = pd.DataFrame(summary,columns=['Stock','News','Timed','Test','Market','Count','Full','Forest','Zero','Full - market','Full - count'])
print(table.round(5).to_string(index=False))
print('Distinct headlines',a['unique'])
print('Average MAE across stocks',table.iloc[:,4:].mean().round(5))
print('Timed matches',table.Timed.sum())
print('Issuer matches',table.News.sum())
