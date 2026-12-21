"""Optional, checksum-pinned historical filing for local retrieval."""
import hashlib
from pathlib import Path
import pandas as pd
import pypdfium2 as pdf
from download import get
url='https://www.annualreports.com/HostedData/AnnualReportArchive/a/NASDAQ_AAPL_2022.pdf'
source='https://www.sec.gov/Archives/edgar/data/320193/000032019322000108/0000320193-22-000108-index.html'
def extract():
    path=Path('data/apple2022.pdf')
    if not path.exists(): get(url,path)
    if hashlib.sha256(path.read_bytes()).hexdigest()!='40f4a5169ac49f1c3011b8287afe28364138cd4f3e4db36c8d75c9da0f6b2a93':
        raise ValueError('Unexpected annual report bytes')
    items=[]
    with pdf.PdfDocument(path) as doc:
        for i in range(2,len(doc)):
            page=doc[i]
            text=' '.join(page.get_textpage().get_text_range().split())
            for start in range(0,len(text),620):
                excerpt=text[start:start+760]
                if len(excerpt)<150: continue
                items.append(dict(symbol='AAPL',title=excerpt,type='Annual report',url=url+f'#page={i+1}',
                    available=pd.Timestamp('2022-10-31'),published=pd.Timestamp('2022-10-28',tz='UTC'),filing=source))
            page.close()
    return pd.DataFrame(items)
if __name__=='__main__':
    rows=extract()
    rows.to_parquet('data/annual.parquet',index=False)
    print('Annual excerpts',len(rows))
