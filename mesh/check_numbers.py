"""Audit saved files without loading the model or calling the scorer.

Usage: python check_numbers.py FOLDER

Prints JSON per surface. verdict and gates are copied from score.json and never recomputed.
Output-change counts come in two forms. *_vs_update_tif compares before.tif with the
incremental-update map after.tif. *_report is the report's comparison with the fresh full run.
They agree only when map_mismatch is 0. The prior keys changed_prediction, outside and
outside_pct keep their TIFF (vs update) meaning, and rss_GB keeps the decimal-GB whole-process peak.
"""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image

LABELS={'306':'PHerc0306B','343':'PHerc0343'}
ORDER={'306':['update','full'],'343':['full','update']}
BAND=1024

def require(cond,what):
    if not cond:
        raise ValueError('Inconsistent records: '+what)
def sha(data):
    return hashlib.sha256(data).hexdigest()
def sha_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        while chunk:=f.read(1<<22):
            h.update(chunk)
    return h.hexdigest()

def inspect(folder,key,score):
    filename = key+'.json'
    raw=(folder/filename).read_bytes()
    require(sha(raw)==score['reports'][filename],filename+' hash vs score.json')
    r=json.loads(raw)
    require(r['key']==key and r['name']==LABELS[key],'key and name')
    require(r['freeze_sha256']==score['freeze_sha256'],'freeze_sha256 vs score.json')
    require(r['order']==ORDER[key],'run order')
    require(set(r['tiffs'])=={f'{key}.{t}.tif' for t in ('before','after','ct0','ct1','input')},'TIFF name set')
    for name,pin in r['tiffs'].items():
        require(sha_file(folder/name)==pin,name+' hash')
    def read(name):
        with Image.open(folder/(key+'.'+name+'.tif')) as im:
            require(im.mode=='L' and list(im.size[::-1])==r['pixel_shape'],name+' mode and pixel_shape')
            return np.asarray(im)
    before,after,mask=map(read,('before','after','input'))
    require(sha(np.ascontiguousarray(before).data)==r['checksums']['initial']['image'],'before.tif vs checksums.initial.image')
    require(sha(np.ascontiguousarray(after).data)==r['checksums']['update']['image'],'after.tif vs checksums.update.image')
    require(np.all((mask==0)|(mask==255)),'input mask is 0/255')
    changed=before!=after
    n=int(changed.sum())
    m=int((mask!=0).sum())
    outside=int((changed & (mask==0)).sum())
    shape,pixels=before.shape,int(before.size)
    del before,after,changed
    d=r['diff']
    require(m==d['input_pixels'],'input_pixels')
    if d['map_mismatch']==0:
        require(n==d['changed_pixels'] and outside==d['outside_pixels'],'changed_pixels and outside_pixels')
    ct0,ct1=read('ct0'),read('ct1')
    require(not any(np.any((ct0[i:i+BAND]!=ct1[i:i+BAND])&(mask[i:i+BAND]==0)) for i in range(0,len(mask),BAND)),
            'CT differs outside input mask')
    del ct0,ct1,mask
    a,b,c=(r[s] for s in ['initial','update','full'])
    ratio=c['total_s']/b['total_s']
    require(abs(ratio-score['speedup'][key])<1e-10,'speedup vs score.json')
    for t in (a,b,c):
        require(abs(t['total_s']-t['render_s']-t['ink_s'])<1e-7,'render_s + ink_s = total_s')
    require('changed' in r['geometry'],'geometry.changed present')
    gates=score['gates'][key]
    cs=r['checksums']
    return dict(name=r['name'],shape=shape,pixels=pixels,
                revised_nodes=r['geometry']['changed'],cells=[r['cells_rerendered'],r['cell_count']],
                initial_s=a['total_s'],update_s=b['total_s'],full_s=c['total_s'],
                render_s=[b['render_s'],c['render_s']],ink_s=[b['ink_s'],c['ink_s']],
                saved_s=c['total_s']-b['total_s'],speedup=ratio,model_calls=[b['calls'],c['calls']],
                invalidated=b['invalidated'],rss_GB=r['rss_process_peak']/1e9,cache_MB=b['cache_bytes']/1e6,
                changed_input=m,changed_prediction=n,outside=outside,
                outside_pct=100*outside/n if n else None,slab_mismatch=d['slab_mismatch'],
                map_mismatch=d['map_mismatch'],probes=sum(t['probes'] for t in r['probe']),
                disagreements=sum(t['mismatches'] for t in r['probe']),
                verdict=score['verdict'],gates=gates,failed_gates=[g for g,v in gates.items() if not v],
                expected=r['expected'],initial_calls=a['calls'],
                probe_valid_points=[t['valid_points'] for t in r['probe']],
                probe_max_abs=[t['max_abs'] for t in r['probe']],
                slab_equal_update_vs_full=cs['update']['slab']==cs['full']['slab'],
                map_equal_update_vs_full=cs['update']['image']==cs['full']['image'],
                changed_vs_update_tif=n,outside_vs_update_tif=outside,
                changed_pixels_report=d['changed_pixels'],outside_pixels_report=d['outside_pixels'],
                rss_process_peak_GiB=r['rss_process_peak']/2**30,
                rss_before_checks_GiB=r['rss_before_checks']/2**30)

if __name__=='__main__':
    folder=Path(sys.argv[1])
    score=json.loads((folder/'score.json').read_bytes())
    print(json.dumps({k:inspect(folder,k,score) for k in ('306','343')},indent=2))
