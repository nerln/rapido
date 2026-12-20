"""Score once, only after both reports have been recorded."""
import json, math, sys
from pathlib import Path
from PIL import Image
import numpy as np
from bench_mesh import LABELS, ORDER, HERE, validate_pins, require, digest
from mesh_inputs import summary
from rapido.infer import sha256_file

def gates(r):
    a,b,c=r['initial'],r['update'],r['full']
    e=r['expected']
    d=r['diff']
    sha=r['checksums']
    h,w=r['pixel_shape']
    coverage=len(range(32,h,64))*len(range(32,w,64))*17
    return dict(
        probe=len(r['probe'])==2 and all(
            t['probes']==coverage and t['mismatches']==0 and t['max_abs']==0 and 0<t['valid_points']<=coverage
            for t in r['probe']),
        counts=(all(t['total']==e['total'] for t in (a,b,c)) and a['calls']==e['initial'] and
                b['invalidated']==e['invalidated'] and b['calls']==e['update'] and c['calls']==e['full']),
        exact_slab=d['slab_mismatch']==0 and sha['update']['slab']==sha['full']['slab'],
        exact_map=d['map_mismatch']==0 and sha['update']['image']==sha['full']['image'],
        nontrivial=d['input_pixels']>0 and d['changed_pixels']>0,
        at_least_2x=c['total_s']>=2*b['total_s'])

def read_report(key,folder,pin):
    filename=folder/f'{key}.json'
    r=json.loads(filename.read_text())
    require(r['key']==key and r['name']==LABELS[key] and r['order']==ORDER[key],'order')
    require(r['freeze_sha256']==pin and r['geometry']==summary(key,HERE),'source fingerprint')
    require(r['checkpoint']=='ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a','model')
    require(r['pixel_shape']==[n*20 for n in r['geometry']['shape']],'shape')
    for t in (r['initial'],r['update'],r['full']):
        require(all(math.isfinite(t[k]) and t[k]>0 for k in ['render_s','ink_s','total_s']),'timing')
        require(math.isclose(t['render_s']+t['ink_s'],t['total_s'],abs_tol=1.e-7),'timing sum')
    names={f'{key}.{tag}.tif' for tag in ['before','after','ct0','ct1','input']}
    require(names==set(r['tiffs']),'file set')
    def image(tag):
        p=folder/f'{key}.{tag}.tif'
        require(sha256_file(p)==r['tiffs'][p.name],'TIFF file')
        with Image.open(p) as im:
            require(im.mode=='L' and im.format=='TIFF' and list(im.size[::-1])==r['pixel_shape'],'format')
            return np.array(im)
    before,after=image('before'),image('after')
    require(digest(before)==r['checksums']['initial']['image'] and digest(after)==r['checksums']['update']['image'],'map bytes')
    mask=image('input')
    require(np.all((mask==0)|(mask==255)) and int(np.count_nonzero(mask))==r['diff']['input_pixels'],'input')
    for t in ['ct0','ct1']: image(t)
    if r['diff']['map_mismatch']==0:
        require(int(np.count_nonzero(before!=after))==r['diff']['changed_pixels'],'changed predictions')
        require(int(np.count_nonzero((before!=after)&(mask==0)))==r['diff']['outside_pixels'],'outside predictions')
    return r

def score(folder):
    expected={f'{key}.{suffix}' for key in LABELS for suffix in ('json','before.tif','after.tif','input.tif','ct0.tif','ct1.tif')}
    require(set(p.name for p in folder.iterdir() if not p.name.startswith('.'))==expected,'unexpected files or previous score')
    pin=validate_pins()
    reports={key:read_report(key,folder,pin) for key in LABELS}
    require(reports['306']['versions']==reports['343']['versions'],'environment changed')
    require((folder/'306.json').stat().st_mtime_ns<=(folder/'343.before.tif').stat().st_mtime_ns,'scroll order')
    result={k:gates(r) for k,r in reports.items()}
    ratios={k:r['full']['total_s']/r['update']['total_s'] for k,r in reports.items()}
    verdict='PASS' if all(all(g.values()) for g in result.values()) else 'STOP'
    record=dict(verdict=verdict,freeze_sha256=pin,reports={k+'.json':sha256_file(folder/(k+'.json')) for k in LABELS},
                speedup=ratios,gates=result)
    with (folder/'score.json').open('x') as out:json.dump(record,out,indent=2,allow_nan=False)
    print(verdict)

if __name__=='__main__':score(Path(sys.argv[1]))
