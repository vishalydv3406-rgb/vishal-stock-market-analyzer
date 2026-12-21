from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib,requests,sys,time

MODEL='https://huggingface.co/ProsusAI/finbert/resolve/0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031/'
NEWS='https://huggingface.co/datasets/Zihan1004/FNSPID/resolve/bf9189c41527198897d1af3e17b1a0095279fc45/Stock_news/nasdaq_exteral_data.csv'
DIGEST='e15a7b5738df7f17553399b6d94c6e2ff69c89245d066e8e5d183f5803a554e3'

def get(url,path,span=None):
    for attempt in range(3):
        try:
            with requests.get(url,headers={'User-Agent':'Mozilla/5.0',**({'Range':'bytes=%d-%d'%span} if span else {})},stream=True,timeout=90) as r:
                r.raise_for_status()
                if span and (r.status_code!=206 or not r.headers['Content-Range'].startswith('bytes %d-%d/'%span)):
                    raise ValueError('Expected byte range')
                Path(path).write_bytes(r.content)
                return
        except requests.RequestException:
            if attempt==2: raise
            time.sleep(3)

def part(i):
    end=min(i+4000000,437992753)
    dest=Path(f'finbert/{i}.part')
    if not dest.exists() or dest.stat().st_size!=end-i:
        get(MODEL+'pytorch_model.bin',dest,(i,end-1))
    return dest

if __name__=='__main__':
    for folder in ('data','finbert'):
        Path(folder).mkdir(exist_ok=True)
    if '--model-only' not in sys.argv:
        for s in ('A','AA','%5ETNX'):
            get(f'https://query1.finance.yahoo.com/v8/finance/chart/{s}?range=10y&interval=1d',f'data/{s}.json')
        with ThreadPoolExecutor(5) as pool:
            starts=range(0,18000000,2000000)
            list(pool.map(lambda i:get(NEWS,f'data/{i}.chunk',(i,i+1999999)),starts))
            Path('data/study.csv').write_bytes(b''.join(Path(f'data/{i}.chunk').read_bytes() for i in starts))
        for name in ('vocab.txt','config.json'):
            get(MODEL+name,'finbert/'+name)
    with ThreadPoolExecutor(10) as pool:
        with open('finbert/assembled.bin','wb') as out:
            for dest in pool.map(part,range(0,437992753,4000000)):
                out.write(dest.read_bytes())
    assert hashlib.file_digest(open('finbert/assembled.bin','rb'),'sha256').hexdigest()==DIGEST

