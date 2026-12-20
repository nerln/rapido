"""One fixed paired-surface benchmark per process, from the experiment folder."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image
import torch

from rapido import infer
from rapido.refresh import versions
import ct_fetch
import layout
from mesh_inputs import load_pair, summary
from mesh_render import Volume
from mesh_ink import InkSession
from probe import verify

LABELS={'306':'PHerc0306B','343':'PHerc0343'}
ORDER={'306':['update','full'],'343':['full','update']}
HERE=Path(__file__).resolve().parent

def require(c,what):
    if not c:raise ValueError(what)

def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).data).hexdigest()

def validate_pins():
    pins=(HERE/'frozen.sha256').read_text().splitlines()
    for entry in pins:
        sha,rel=entry.split('  ',1)
        p=Path(infer.__file__).parent.parent/rel if rel.startswith('rapido/') else HERE/rel
        require(infer.sha256_file(p)==sha,rel)
    return infer.sha256_file(HERE/'frozen.sha256')

def volume(root,key,pair):
    base,keys=ct_fetch.plan(root,key)
    meta=json.loads((root/'ct'/key/'.zarray').read_text())
    shape=meta['shape']
    required=layout.chunk_keys([layout.layout(*surface) for surface in pair],shape)
    require(sorted(required)==keys,'chunk inventory')
    actual=json.loads((root/f'{key}-ct.json').read_text())
    require(len(actual)==len(keys),'chunk count')
    blocks=[]
    for row,k in zip(actual,keys):
        name=f'ct/{key}/'+k
        require(row['path']==name and row['url']==base+k and row['bytes']==128**3 and
                row['zero_fill'] is False and infer.sha256_file(root/name)==row['sha256'],name)
        blocks.append((tuple(map(int,k.split('/'))),root/name))
    return Volume(shape,blocks)

def independent_counts(a,b):
    initial=dirty=full=update=total=0
    for y in infer.starts(a.shape[1]):
        for x in infer.starts(a.shape[2]):
            box=np.s_[:,y:y+384,x:x+384]
            old,new=a[box],b[box]
            differs=not np.array_equal(old,new)
            nonempty=bool(new.any())
            initial+=int(old.any())
            full+=int(nonempty)
            dirty+=int(differs)
            update+=int(differs and nonempty)
            total+=1
    return dict(initial=initial,full=full,update=update,invalidated=dirty,total=total)

def summary_diff(a,b,trial,first,new,comp):
    changed=np.zeros(a.shape[1:],bool)
    different=0
    for i in range(17):
        changed |= a[i]!=b[i]
        different+=int(np.count_nonzero(trial[i]!=b[i]))
    outputs=first!=comp
    return dict(input_pixels=int(changed.sum()),changed_pixels=int(outputs.sum()),
                outside_pixels=int((outputs&~changed).sum()),slab_mismatch=different,
                map_mismatch=int(np.count_nonzero(new!=comp))),changed

def stage(s):
    print("stage",s,flush=True)

def warm(model):
    forward=infer.make_forward(model,False)
    with torch.inference_mode():
        rng=np.random.default_rng(42)
        for _ in range(2):
            a=rng.integers(0,256,(17,384,384),dtype=np.uint8)
            forward(infer.prepare(a,0,0).to('mps')).cpu()
    infer.sync('mps')
    return forward

def prepare_ct(vol):
    # Force reads of all pages even if the OS has evicted some between sections.
    return sum(int(a[::4096].sum(dtype=np.uint64)) for a in vol._maps)

def bench(key,weight,out):
    require(key in LABELS,'invalid key')
    require(out.is_dir() and not list(out.glob(key+'.*')),'output exists')
    stage('verify')
    pin=validate_pins()
    pair=load_pair(key,HERE)
    mesh0,mesh1=pair
    if key=='343':
        fixed=mesh0[1]==2
        require(np.array_equal(mesh0[0][fixed],mesh1[0][fixed]),'w048 mismatch')
    vol=volume(HERE,key,pair)
    model=infer.load_v3(weight,'mps')
    forward=warm(model)
    rep=dict(key=key,name=LABELS[key],freeze_sha256=pin,checkpoint=infer.sha256_file(weight),
             versions=versions(),order=ORDER[key],geometry=summary(key,HERE),
             forward='infer.make_forward(model, False)',chunks=len(vol._maps),tiffs={})
    pages=[]
    with ThreadPoolExecutor(max_workers=1) as pool:
        for branch in ['initial',*ORDER[key]]:
            stage(branch)
            pages.append(prepare_ct(vol))
            infer.sync('mps')
            start=time.perf_counter()
            if branch=='initial':
                geo0,slab0=vol.full(mesh0)
            elif branch=='full':
                geo1,slab1=vol.full(mesh1)
            else:
                trial_geo,trial,edited=vol.revise(geo0,slab0,mesh1)
            infer.sync('mps')
            middle=time.perf_counter()
            if branch=='initial':
                session=InkSession(slab0,forward,pool,'mps')
                initial=session.image
            elif branch=='full':
                complete,total,calls=infer.blend(slab1,forward,pool,'mps')
            else:
                predicted=session.update(trial)
            infer.sync('mps')
            end=time.perf_counter()
            rep[branch]=info=dict(render_s=middle-start,ink_s=end-middle,total_s=end-start)
            if branch=='full':
                info.update(calls=int(calls),total=total)
            else:
                info.update(calls=session.calls,total=session.total,invalidated=session.invalidated,
                            cache_bytes=session.cache_bytes)
    require(len(set(pages))==1,'CT pre-touch inconsistent')
    rep['page_checksum']=pages[0]
    rep['cell_count']=int(edited.size)
    rep['cells_rerendered']=int(edited.sum())
    rep['pixel_shape']=list(initial.shape)
    rep['rss_before_checks']=infer.peak_rss_bytes()
    stage('verify results')
    rep['checksums']={n:dict(slab=digest(s),image=digest(i)) for n,s,i in (
        ('initial',slab0,initial),('update',trial,predicted),('full',slab1,complete))}
    rep['expected']=independent_counts(slab0,slab1)
    rep['diff'],changed=summary_diff(slab0,slab1,trial,initial,predicted,complete)
    rep['probe']=[verify(*m,s,HERE/'ct'/key,count=max(s.shape)) for m,s in ((mesh0,slab0),(mesh1,slab1))]
    for tag,img in [('before',initial),('after',predicted),('ct0',slab0[8]),('ct1',slab1[8]),
                    ('input',changed.astype(np.uint8)*255)]:
        path=out/f'{key}.{tag}.tif'
        infer.save_tiff(path,img)
        with Image.open(path) as restored: require(np.array_equal(img,np.asarray(restored)),tag)
        rep['tiffs'][path.name]=infer.sha256_file(path)
    rep['rss_process_peak']=infer.peak_rss_bytes()
    require(pin==validate_pins(),'changed sources')
    data=json.dumps(rep,indent=2,allow_nan=False)
    with (out/f'{key}.json').open('x') as f:f.write(data+'\n')
    stage('complete')

if __name__=='__main__':
    bench(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]))
