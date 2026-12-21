from download import get,ThreadPoolExecutor,Path,hashlib
root=Path('data/minilm')
url='https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/'
def part(start):
    file=root/str(start)
    size=min(3000000,90868376-start)
    if not file.exists() or file.stat().st_size!=size:
        get(url+'model.safetensors',file,(start,start+size-1))
    return file
if __name__=='__main__':
    root.mkdir(exist_ok=True)
    for k in ['config.json','vocab.txt','tokenizer.json','tokenizer_config.json']:
        get(url+k,root/k)
    with ThreadPoolExecutor(6) as pool:
        blob=b''.join(p.read_bytes() for p in pool.map(part,range(0,90868376,3000000)))
    if hashlib.sha256(blob).hexdigest()!='53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db':
        raise ValueError('Unexpected embedding model')
    (root/'model.safetensors').write_bytes(blob)
