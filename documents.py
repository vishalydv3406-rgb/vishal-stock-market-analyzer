from pathlib import Path
import requests,time,json
from html.parser import HTMLParser
import pandas as pd
sources=[
('AAPL','2023-11-02','Quarterly results','https://www.apple.com/newsroom/2023/11/apple-reports-fourth-quarter-results/'),
('AAPL','2023-08-03','Quarterly results','https://www.apple.com/newsroom/2023/08/apple-reports-third-quarter-results/'),
('AAPL','2023-11-03','Annual report','https://www.sec.gov/Archives/edgar/data/320193/000032019323000106/aapl-20230930.htm'),
('US','2023-09-20','Monetary policy','https://www.federalreserve.gov/newsevents/pressreleases/monetary20230920a.htm'),
('US','2023-11-01','Monetary policy','https://www.federalreserve.gov/newsevents/pressreleases/monetary20231101a.htm')]
class Paragraphs(HTMLParser):
    def __init__(self):
        super().__init__()
        self.items=[]
        self.current=None
    def handle_starttag(self,tag,attrs):
        if tag=='p' or (tag=='div' and dict(attrs).get('class')=='pagebody-copy'):
            self.current=[]
            self.element=tag
    def handle_data(self,s):
        if self.current is not None: self.current.append(s)
    def handle_endtag(self,tag):
        if self.current is not None and tag==self.element:
            value=' '.join(''.join(self.current).split())
            if 100<len(value)<1600: self.items.append(value)
            self.current=None
if __name__=='__main__':
    items=[]
    for symbol,date,kind,url in sources:
        time.sleep(1)
        try:
            with requests.get(url,timeout=18,stream=True) as response:
                response.raise_for_status()
                if not response.url.startswith(url.split('/')[0]+'//'+url.split('/')[2]+'/'): raise ValueError('unexpected redirect')
                b=bytearray()
                for chunk in response.iter_content(32768):
                    b.extend(chunk)
                    if len(b)>12000000: break
                if len(b)>12000000: raise ValueError('size limit')
            Path('data/'+date+'.html').write_bytes(b)
            html=Paragraphs()
            html.feed(b.decode('utf8',errors='replace'))
            print(kind,len(html.items),flush=True)
            for text in dict.fromkeys(html.items):
                if not any(word in text.lower() for word in ['inflation','federal funds','dividend','revenue','quarter','economic activity','monetary policy']): continue
                items.append(dict(symbol=symbol,title=text,type=kind,url=url,available=pd.Timestamp(date)+pd.offsets.BDay(1),published=pd.Timestamp(date,tz='UTC')))
        except Exception as error: print(url,error,flush=True)
    if items: pd.DataFrame(items).to_parquet('data/documents.parquet')
