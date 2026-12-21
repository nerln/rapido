"""Portable, script-free comparison of all 18 measured views."""
import json,base64,io
import numpy as np
from pathlib import Path
from PIL import Image
from statistics import median
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parents[1]/'proof'
def doc(k): return json.loads((P/(k+'.json')).read_text())
s=doc('results')['summary']
colors=['#3c536c','#007868','#7591a0','#ac531e']
names=['Whole map','Focus','Focus without reuse','Independent crop']
def draw():
    fig,ax=plt.subplots(1,2,figsize=(11.8,5.4))
    fig.subplots_adjust(left=.19,right=.97,bottom=.245,top=.72,wspace=.27)
    fig.text(.046,.89,'How long until the predictions are ready?',size=21,weight='bold',color='#142940')
    fig.text(.046,.812,'PHerc0343    /    18 regions on the same joined surface    /    Reader V3 on Apple M4    /    seconds',size=12)
    for i,(k,title) in enumerate([('first','First view'),('total','All 18 views')]):
        a=ax[i]
        a.set_title(title,loc='left',size=12,pad=10,weight='bold',color='#142940')
        for j,mode in enumerate('ABCD'):
            r=s[mode][k]
            a.barh(3-j,r['median'],color=colors[j],height=.49)
            a.scatter(r['seconds'],[3-j+off for off in (-.106,-.035,.035,.106)],s=18,c='white',edgecolors=colors[j],linewidths=.9)
            a.annotate(f"{r['median']:.2f}",(r['high'],3-j),xytext=(7,-4),textcoords='offset points',fontsize=11)
        a.set_xlim(0,max(s[m][k]['high'] for m in 'ABCD')*1.24)
        a.set_yticks(range(3,-1,-1),names if i==0 else ['']*4)
        a.xaxis.grid(True,alpha=.22)
        a.set_axisbelow(True)
        a.spines[:].set_visible(False)
        a.tick_params(axis='both',length=0,pad=10)
    fig.text(.046,.105,'Bars show medians. Dots show individual runs. The orange method changes predictions in the requested windows.',fontsize=10.4)
    fig.text(.046,.047,'Timed from local CT to decoded arrays after model warm-up. Excludes downloads, file export and display.',fontsize=10.4)
    fig.savefig(P/'timing.png',dpi=166)
def uri(data):
    return 'data:image/png;base64,'+base64.b64encode(data).decode('ascii')
def pic(x,name):
    f=io.BytesIO()
    Image.fromarray(x).save(f,format='PNG')
    return '<figure><img alt="'+name+'" src="'+uri(f.getvalue())+'"><figcaption>'+name+'</figcaption></figure>'
def gallery():
    ink={k:np.load(P/(k+'.npz'))['ink'] for k in ('A','B','D')}
    raw={k:[doc(str(t)+k)['rows'] for t in (1,2,3,4)] for k in 'ABCD'}
    table=''
    for i,mode in enumerate('ABCD'):
        r=s[mode]
        table+=f"""<tr><th>{names[i]}</th><td>{r['first']['median']:.2f} s</td><td>{r['total']['median']:.2f} s</td><td>{r['calls']}</td><td>{r['mismatches']:,}</td></tr>"""
    rows=''
    for i,(x,y,w,h) in enumerate(doc('machine')['views'][:18]):
        diff=np.abs(ink['D'][i].astype(np.int16)-ink['A'][i])
        assert np.array_equal(ink['B'][i],ink['A'][i])
        def medclock(k):
            return median((r[i]['ns']-(r[i-1]['ns'] if i else 0))/1e9 for r in raw[k])
        rows+=f"""<details {'open' if i==0 else ''}><summary>View {i+1:02d} &nbsp; · &nbsp; x {x}, y {y} &nbsp; · &nbsp; Focus {medclock('B'):.3f} s</summary>
        <p>Focus matches every full-map pixel. The independent crop differs at {(diff!=0).sum():,} of {w*h:,} pixels, with a maximum absolute difference of {diff.max()} levels.</p>
        <div class="strip">"""
        for k,name in zip('ABD',('Whole map · cropped','Focus','Independent crop')):
            rows+=pic(ink[k][i],name)
        rows+=pic(np.minimum(255,diff*8).astype('u1'),'Crop difference · ×8')+'</div></details>'
    html="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Rapido Focus | PHerc0343</title><style>
*{box-sizing:border-box}body{max-width:1180px;margin:0 auto;padding:4vw;color:#162d40;font:17px/1.5 system-ui,sans-serif}
header{font-weight:680;letter-spacing:.1em;color:#007868;font-size:.81em}h1{font-size:clamp(28px,4vw,47px);line-height:1.13;margin:.45em 0;letter-spacing:-.03em}p{max-width:83ch}
h2{font-size:1.35rem;margin:2.2em 0 .4em}img{display:block;width:100%;height:auto}.strip{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}figure{margin:0}figcaption{font-size:.86em;padding:.6em 0}
details{border-top:1px solid #c9d6d5;padding:.88em 0}summary{cursor:pointer;color:#006f63;font-weight:625}table{width:100%;font-size:.95em;border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:.7em;border-bottom:1px solid #c9d6d5}th:first-child{text-align:left}thead{background:#edf5f5}footer{margin-top:3em;font-size:.82em;color:#456}a{color:#006f63}
@media(max-width:750px){body{font-size:15px}.strip{grid-template-columns:repeat(2,1fr)}th,td{font-size:12px;padding:5px}}
</style><header>RAPIDO FOCUS &nbsp; / &nbsp; PHERC0343 &nbsp; / &nbsp; 21 DEC 2026</header>
<h1>Reviewing 18 regions on a scroll</h1>
<p>Four runs of each method on one Apple M4. All methods use the same local CT, joined surface, Reader V3 weights and device. A whole map also computes predictions outside the requested regions.</p>
<img alt="First and total time in four repeated runs" src=\""""+uri((P/'timing.png').read_bytes())+"""">
<table><thead><tr><th>Method</th><th>First</th><th>18 views</th><th>Calls</th><th>Changed pixels</th></tr></thead>"""+table+"""</table>
<p>Times are medians. Pixel counts compare each request to a full-map crop, counting overlapping regions each time. The later revisit is excluded. File reads and CT rendering are included. Model loading, downloads and display are excluded.</p>
<h2>Inspect the predictions</h2>
<p>Open any view for the 640 × 640 images. Coordinates mark the top-left corner. Times below measure each request after the preceding views, in the published order. A bright difference marks disagreement with a full-map crop, not a mistake against known ink.</p>"""+rows+"""
<footer>CT from the Vesuvius Challenge · Surface and site coordinates by Nieuwlaar · Reader V3 by domenicor046 · Images and derived data CC BY-NC 4.0. No claim about ink accuracy or reading speed. <a href="https://github.com/nerln/rapido/blob/7a795f0ddb8bd1080f544e9463ca3e1260c44036/mesh/FOCUS.md">Rapido methods and credits</a>.</footer></html>"""
    assert html.count('<details ')==18 and html.count('data:image/png;')==73
    (P/'review.html').write_text(html,encoding='utf-8')
draw()
gallery()
