from pathlib import Path
import hashlib,json,sys,sqlite3,time
from train import run
from universe import NAMES
from expand import checksum

def fingerprint():
    return hashlib.sha256(b''.join(Path(f).read_bytes() for f in ['research.py','train.py','models.py','expand.py','prepare.py','results/inputs.json'])).hexdigest()
def validate(folder):
    return all(checksum(folder/k)==v for k,v in json.loads((folder/'manifest.json').read_text())['files'].items())

if __name__=='__main__':
    Path('artifacts').mkdir(exist_ok=True)
    version=fingerprint()
    with sqlite3.connect('artifacts/runs.db') as db:
        db.execute('CREATE TABLE IF NOT EXISTS runs(version TEXT,symbol TEXT,window INT,completed REAL,scores TEXT)')
        for window in (20,30,60):
            for s in NAMES:
                out=Path('artifacts')/s/str(window)
                manifest=out/'manifest.json'
                if '--resume' in sys.argv and manifest.exists() and json.loads(manifest.read_text())['version']==version and validate(out):
                    continue
                print('Training',s,window,flush=True)
                run(window,s)
                manifest.write_text(json.dumps(dict(version=version,files={p.name:checksum(p) for p in out.iterdir() if p!=manifest and p.is_file()}),indent=2))
                assert validate(out)
                db.execute('INSERT INTO runs VALUES (?,?,?,?,?)',(version,s,window,time.time(),(out/'scores.csv').read_text()))
                db.commit()

