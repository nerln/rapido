"""Recount requests, compare decoded pixels and derive all totals from raw clocks."""
from pathlib import Path
from statistics import median
import csv,hashlib,json
import numpy as np
from PIL import Image
P=Path(__file__).resolve().parents[1]/'proof'
def doc(k): return json.loads((P/(k+'.json')).read_text())
def sha(a): return hashlib.sha256(a.tobytes()).hexdigest()
def stats(times):
    return dict(median=median(times),low=min(times),high=max(times),seconds=times)
def verify():
    machine=doc('machine')
    views=machine['views']
    assert len(views)==19 and views[0]==views[-1]
    assert machine['order']==['ABDC','BCAD','CDBA','DACB']
    raw={str(i)+a:doc(str(i)+a) for i in range(1,5) for a in 'ABCD'}
    records=[raw[str(i)+a] for i,block in enumerate(machine['order'],1) for a in block]
    assert [r['end'] for r in records]==sorted(r['end'] for r in records)
    full={}
    for channel,name in [('ct','center'),('ink','map')]:
        im=np.asarray(Image.open(P/(name+'.tif')))
        assert im.dtype==np.uint8 and im.shape==(2560,6720)
        full[channel]=np.stack([im[y:y+h,x:x+w] for x,y,w,h in views])
    summary={}
    with (P/'requests.csv').open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow(['arm','round','request','x','y','w','h','elapsed_ns','latency_ns','calls','hits','reads','ct_mismatch','ink_mismatch','ink_ge8','ink_max'])
        for a in 'ABCD':
            data=np.load(P/(a+'.npz'),allow_pickle=False)
            diffs={}
            for k in ('ink','ct'):
                x=data[k]
                assert x.dtype==np.uint8 and x.shape==full[k].shape
                diffs[k]=np.abs(x.astype(np.int16)-full[k])
            rounds=[raw[str(i)+a] for i in range(1,5)]
            prior_ink=prior_ct=0
            counts=[]
            for j,run in enumerate(rounds,1):
                assert run['tag']==str(j)+a and len(run['rows'])==19
                last=0
                for i,r in enumerate(run['rows']):
                    assert r['xywh']==views[i] and r['i']==i and r['ns']>last
                    for k in ('ink','ct'):
                        # All four rounds must match the first saved stack, byte for byte.
                        assert r[k]==sha(data[k][i])
                    prior_ink+=int(not r['prior_ink'])
                    prior_ct+=int(not r['prior_ct'])
                    delta=diffs['ink'][i]
                    out.writerow([a,j,i+1,*views[i],r['ns'],r['ns']-last,r['calls'],r['hits'],r['reads'],
                             np.count_nonzero(diffs['ct'][i]),np.count_nonzero(delta),np.count_nonzero(delta>=8),delta.max()])
                    last=r['ns']
                counts.append([sum(x[k] for x in run['rows'][:18]) for k in ('calls','hits','reads')])
            assert counts.count(counts[0])==4
            def clock(i):return [run['rows'][i]['ns']/1e9 for run in rounds]
            e=diffs['ink'][:18]
            summary[a]=dict(first=stats(clock(0)),total=stats(clock(17)),revisit=stats(
                [(run['rows'][18]['ns']-run['rows'][17]['ns'])/1e9 for run in rounds]),
                calls=counts[0][0],hits=counts[0][1],reads=counts[0][2],requested_pixels=int(e.size),
                mismatches=int(np.count_nonzero(e)),ge8=int((e>=8).sum()),maximum=int(e.max()),
                ct_mismatches=int(np.count_nonzero(diffs['ct'][:18])),
                revisit_ink_diff=int(np.count_nonzero(diffs['ink'][18])),
                revisit_ct_diff=int(np.count_nonzero(diffs['ct'][18])),
                prior_ink_disagreements=prior_ink,prior_ct_disagreements=prior_ct)
    ratios={}
    for a in 'ACD':
        for k in ('first','total'):
            x,y=[summary[arm][k] for arm in (a,'B')]
            each=[xx/yy for xx,yy in zip(x['seconds'],y['seconds'])]
            exact=all(summary[arm][entry]==0 for arm in (a,'B') for entry in
                  ('mismatches','ct_mismatches','revisit_ink_diff','revisit_ct_diff'))
            ratios[a+'_over_B_'+k]=dict(medians=x['median']/y['median'],paired=each,exact=exact,
                                        focus_faster_exact=exact and min(each)>1)
    report=dict(summary=summary,ratios=ratios,stable_rounds=True)
    (P/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print('arm   first(s)  total(s)  revisit(ms)  calls   ink_diff    ct_diff')
    for k,v in summary.items():print(k,*[round(v[j]['median']*(1000 if j=='revisit' else 1),4) for j in ('first','total','revisit')],v['calls'],v['mismatches'],v['ct_mismatches'])
    print([(a,round(x['medians'],3),x['focus_faster_exact']) for a,x in ratios.items()])
if __name__=='__main__': verify()
