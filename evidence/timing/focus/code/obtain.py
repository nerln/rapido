"""Fetch pinned raw files and locally cache the CT chunks used by the illustrations."""
from pathlib import Path
import concurrent.futures as cf
import hashlib, json, os, time, requests, threading
local=threading.local()
ROOT=Path(__file__).resolve().parents[1]
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def get(item):
    path=ROOT/'inputs'/item['path']
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        for k in range(5):
            try:
                if not hasattr(local,"session"): local.session=requests.Session()
                r=local.session.get(item['url'], timeout=(12,50))
                r.raise_for_status()
                if len(r.content)!=item['bytes']: raise ValueError('bad length')
                if 'sha256' in item and hashlib.sha256(r.content).hexdigest()!=item['sha256']: raise ValueError('bad digest')
                tmp=path.with_suffix('.partial')
                tmp.write_bytes(r.content)
                os.replace(tmp,path)
                break
            except Exception:
                if k==4: raise
                time.sleep(2**k)
    digest=sha(path)
    if path.stat().st_size!=item['bytes'] or digest!=item.get('sha256',digest):
        raise ValueError('corrupt '+str(path))
    return dict(item, sha256=digest)
def batch(items):
    with cf.ThreadPoolExecutor(10) as pool:
        return list(pool.map(get,items))
if __name__=='__main__':
    base=ROOT/'rapido/mesh'
    items=[s for s in json.loads((base/'sources.json').read_text()) if '/343/' in s['path']]
    blocks=json.loads((base/'343-ct.json').read_text())
    print('preparing',len(items),len(blocks),flush=True)
    batch(items)
    for i in range(0,len(blocks),250):
        batch(blocks[i:i+250])
        print('checked',min(i+250,len(blocks)),flush=True)
