"""One process, warmed Reader V3, balanced blocks. All metrics are in elapsed ns."""
import os,sys,hashlib,time,platform,subprocess,gc,json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT/'rapido'
sys.path[:0]=[str(REPO/'mesh'),str(REPO)]
import numpy as np
from PIL import Image
import torch,focus_trial as ft
D=ft.real_deps()
DATA=ROOT/'inputs'
CT=DATA/'ct/343'
OLD=json.loads((REPO/'evidence/focus/343.json').read_text())
VIEWS=[tuple(r[k] for k in ('x','y','w','h')) for r in OLD['rows']]
OUT=ROOT/'proof'
DEV='mps'
ORDER=['ABDC','BCAD','CDBA','DACB']
def stamp(): return datetime.now(timezone.utc).isoformat()
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(a): return hashlib.sha256(a.tobytes()).hexdigest()
def sync():
    torch.mps.synchronize()
    return time.perf_counter_ns()
def save(p,obj):
    with p.open('x') as f: json.dump(obj,f,indent=2,allow_nan=False); f.write('\n')
def preflight():
    head=subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip()
    assert head=='7a795f0ddb8bd1080f544e9463ca3e1260c44036'
    subprocess.run(['git','-C',str(REPO),'diff','--exit-code','HEAD'],check=True)
    assert torch.backends.mps.is_available() and not any(os.environ.get(k) for k in
            ('PYTORCH_MPS_FAST_MATH','PYTORCH_MPS_PREFER_METAL','PYTORCH_ENABLE_MPS_FALLBACK'))
    assert len(VIEWS)==19 and VIEWS[0]==VIEWS[-1]
    assert all(v[2:]==(640,640) for v in VIEWS)
    assert sha(DATA/'sources.json')==sha(REPO/'mesh/sources.json')
    assert sha(ROOT/'reader-v3.pth')=='ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a'
    mesh=D.load_pair('343',DATA)[1]
    shape=D.LocalCT(CT).shape
    geo=D.layout(*mesh)
    keys=D.chunk_keys([geo],shape)
    assert len(keys)==973 and list(keys)==OLD['revised_keys']
    assert list(shape)==OLD['ct_shape']
    return mesh,shape
def measure(tag,mesh,shape,fn):
    gc.collect()
    counted=ft.Counted(fn)
    rec=[]; outputs=[]
    mode=tag[-1]
    start=sync()
    ct=D.LocalCT(CT)
    pool=ThreadPoolExecutor(max_workers=1) if mode in 'AD' else None
    if mode=='A':
        keys=D.chunk_keys([D.layout(*mesh)],shape)
        blocks=ct(keys)
        vol=D.Volume(shape,[(tuple(map(int,k.split('/'))),blocks[k]) for k in keys])
        _,slab=vol.full(mesh)
        full,_,calls=D.blend(slab,counted,pool,DEV)
        center=slab[8]
    elif mode=='D':
        geo=D.layout(*mesh)
    else:
        focus=D.Focus(mesh,shape,ct,counted,DEV,512 if mode=='B' else 0)
    prior=0
    for i,(x,y,w,h) in enumerate(VIEWS):
        hits=0
        if mode=='A':
            ink=full[y:y+h,x:x+w].copy()
            mid=center[y:y+h,x:x+w].copy()
            reads=len(keys) if i==0 else 0
            n=calls if i==0 else 0
        elif mode=='D':
            log=[]
            def read(k):
                log.extend(k)
                return ct(k)
            local=ft.render_box(D,geo,shape,read,y,x,h,w)
            ink,_,n=D.blend(local,counted,pool,DEV)
            mid=local[8].copy()
            reads=len(log)
        else:
            ink,mid,stats=focus.read(x,y,w,h)
            n=stats['calls']
            reads=len(stats['keys'])
            hits=stats['hits']
        outputs.append((np.ascontiguousarray(ink),np.ascontiguousarray(mid)))
        elapsed=sync()-start
        assert n==counted.calls-prior
        prior=counted.calls
        rec.append(dict(i=i,xywh=VIEWS[i],ns=elapsed,calls=n,hits=hits,reads=reads))
    if pool: pool.shutdown()
    rep=ct.report()
    assert rep['network_bytes']==0
    for row,(ink,mid),ref in zip(rec,outputs,OLD['rows']):
        assert ink.shape==mid.shape==(640,640) and ink.dtype==mid.dtype==np.uint8
        row.update(ink=digest(ink),ct=digest(mid),prior_ink=digest(ink)==ref['sha']['reference'],
                   prior_ct=digest(mid)==ref['sha']['reference_ct'])
    save(OUT/(tag+'.json'),dict(tag=tag,end=stamp(),chunks=rep['chunks'],rows=rec))
    if tag[0]=='1':
        np.savez_compressed(OUT/(mode+'.npz'),ink=np.stack([a for a,_ in outputs]),ct=np.stack([b for _,b in outputs]))
    if tag=='1A':
        Image.fromarray(full).save(OUT/'map.tif',compression='tiff_adobe_deflate')
        Image.fromarray(center).save(OUT/'center.tif',compression='tiff_adobe_deflate')
    print(tag,round(rec[0]['ns']/1e9,3),round(rec[17]['ns']/1e9,3),sum(x['calls'] for x in rec[:18]),flush=True)
def run():
    mesh,shape=preflight()
    if '--preflight' in sys.argv:
        print(shape,mesh[0].shape,D.versions())
        return
    assert not any(OUT.iterdir())
    inventory=json.loads((REPO/'mesh/343-ct.json').read_text())
    for item in inventory: assert sha(DATA/item['path'])==item['sha256']
    model=D.load_forward(ROOT/'reader-v3.pth',DEV)
    with torch.inference_mode():
        blank=np.zeros((17,640,640),'u1')
        blank[:,:384,:384]=np.random.default_rng(42).integers(1,256,(17,384,384),dtype='uint8')
        with ThreadPoolExecutor(max_workers=1) as pool:
            D.blend(blank,model,pool,DEV)
        sync()
    save(OUT/'machine.json',dict(start=stamp(),platform=platform.platform(),chip=subprocess.check_output(
        ['sysctl','-n','machdep.cpu.brand_string'],text=True).strip(),ram=int(subprocess.check_output(['sysctl','-n','hw.memsize'])),
        versions=D.versions(),code=D.code(),order=ORDER,views=VIEWS,blocks_verified=len(inventory)))
    for i,block in enumerate(ORDER,1):
        for mode in block: measure(str(i)+mode,mesh,shape,model)
if __name__=='__main__': run()
