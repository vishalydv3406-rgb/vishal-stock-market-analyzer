from download import get,NEWS,ThreadPoolExecutor,Path
import sys
IND='https://huggingface.co/datasets/tejhq/indian-markets/resolve/f4d61617ff7d8ac36e0b857dbc7ed933f1c2d4b1/'
def fetch(key):
    path=Path('data')/key
    if path.exists() and path.stat().st_size: return
    if key.endswith('.json'):
        get('https://query1.finance.yahoo.com/v8/finance/chart/'+key[:-5]+'?range=10y&interval=1d',path)
    elif key.endswith('.chunk'):
        start=int(key[:-6])
        get(NEWS,path,(start,start+1999999))
    else:
        get(IND+('actions/' if key.startswith('actions') else 'prices_adjusted/')+key.removeprefix('actions'),path)
def job(key):
    try: fetch(key)
    except Exception as e: print(key,str(e)[:150],flush=True)
if __name__=='__main__':
    keys=['AAPL.json','AAP.json','AAL.json','%5EGSPC.json','%5ENSEI.json','INR=X.json','%5EVIX.json','CL=F.json']
    keys+=[f'{prefix}nse_{year}.parquet' for year in range(2022,2026) for prefix in ('actions','')]
    keys+=[f'{i*1000000}.chunk' for i in range(0,130,2)]
    with ThreadPoolExecutor(6) as pool: list(pool.map(job,keys))
