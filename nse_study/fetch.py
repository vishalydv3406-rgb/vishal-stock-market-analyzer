import hashlib, os, concurrent.futures, time
from pathlib import Path
import requests

CACHE = Path(__file__).resolve().parent/'cache'
DATA = 'datasets/mveen3/Six_Year_Indian_Stock_Market_Dataset-News_and_Ticker/resolve/7a03a7bd3cfe89da7788692a68045dd41a0a3236/dataset/'
MODEL = 'ProsusAI/finbert/resolve/0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031/'
FILES = {
    MODEL+'model.safetensors':'e5897858ff819aad7629b96ce521ae5477952d03634ef5dd30ed2d76357a9f00',
    DATA+'raw_dataset/financialexpress_raw.csv':'6c26a5811295820cf17b5cbbc51d935d5cdacaacdcbe5f1c05fa8be1c1a68878',
    DATA+'raw_dataset/economictimes_raw.csv':'80cbd1543a4ac7b92ec4750921eee128fe95569e6716eb67218ce97aff189428',
    DATA+'raw_dataset/businessstandard_raw.csv':'caee69664a4ac3e4f7f1b2f72786bb87e4d5c3d8c220ba893083561504777db8',
    DATA+'raw_dataset/moneycontrol_raw.csv':'a4771a2ef72add2bab698a34e207a4441276aa81f639a62803e2c9183b4b46fe',
    DATA+'stock_dataset/nifty50_ticker.csv':'b38ab3a7e699c154f275c0fcee25f25dc3998c78f51677995c6f3974c82bd45c',
    'datasets/LogeshChandran/money_control_news/resolve/033afe61ca4b3ebb8879ac9097461f36f99348e1/data/train-00000-of-00001.parquet':'a8fcc6e4c2dbc0b411da2ba8ef53d1a1e0bef1594637c8b7fd033794f2eb3a3c',
    **{MODEL+f:None for f in ['config.json','vocab.txt','tokenizer_config.json','special_tokens_map.json']}
}

def get(key):
    target = CACHE / Path(key).name
    tmp = target.with_suffix('.part')
    for i in range(3):
        try:
            if not target.exists():
                with requests.get('https://huggingface.co/'+key,stream=True,timeout=180) as r:
                    r.raise_for_status()
                    with tmp.open('wb') as f:
                        for chunk in r.iter_content(1024*1024):
                            f.write(chunk)
            path = target if target.exists() else tmp
            with path.open('rb') as f:
                digest = hashlib.file_digest(f,'sha256').hexdigest()
            if FILES[key] and digest != FILES[key]:
                raise ValueError(path)
            path.replace(target)
            print(target.name,digest,flush=True)
            return
        except (requests.RequestException,ValueError):
            if i==2: raise
            time.sleep(5)

if __name__=='__main__':
    CACHE.mkdir(exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        list(pool.map(get,FILES))
