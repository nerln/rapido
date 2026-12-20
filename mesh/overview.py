"""One display window per mesh, selected by changed INPUT coverage only."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap


def display_window(mask, size=512, step=128):
    # Choose the grid-aligned window closest to half changed. Row, then column, breaks ties.
    counts = mask.reshape(mask.shape[0]//step, step, mask.shape[1]//step, step).sum((1,3))
    n = size // step
    totals = np.lib.stride_tricks.sliding_window_view(counts, (n,n)).sum((2,3))
    i, j = np.unravel_index(abs(totals.astype(float)-size**2/2).argmin(), totals.shape)
    return int(i)*step, int(j)*step


def figure(folder, dest):
    score = json.loads((folder/'score.json').read_bytes())
    fig = plt.figure(figsize=(16,8.35), dpi=128, facecolor='#fcfbf8')
    fg, sub = '#172727', '#465b5c'
    fig.text(.017, .949, 'How far does a surface edit reach?', size=23, weight='bold', color=fg)
    fig.text(.018, .902, 'One 512 × 512 window per surface. Each row follows the same coordinates from the CT slice to the updated prediction.', fontsize=13, color=sub)
    cm = ListedColormap(['#162525','#5bc3ba','#ffbb48'])
    names=['CT before', 'CT revised', 'Reader V3 before', 'Reader V3 revised', 'Changed predictions']
    for row,key in enumerate(('306','343')):
        path=folder/(key+'.json')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=score['reports'][path.name]:
            raise ValueError('report checksum')
        report=json.loads(path.read_bytes())
        def read(tag):
            p=folder/f'{key}.{tag}.tif'
            if hashlib.sha256(p.read_bytes()).hexdigest()!=report['tiffs'][p.name]:
                raise ValueError('image checksum')
            with Image.open(p) as im:
                return np.array(im)
        mask=read('input')>0
        h,w=mask.shape
        y,x=display_window(mask[:h//128*128,:w//128*128])
        box=np.s_[y:y+512,x:x+512]
        tiles=[read(tag)[box].copy() for tag in ('ct0','ct1','before','after')]
        changes=(tiles[2]!=tiles[3])
        tiles.append(changes.astype('u1')*(2-mask[box].astype('u1')))
        d=report['diff']
        if d['map_mismatch'] or d['slab_mismatch']:
            raise ValueError('requires exact update')
        print(key, 'row',y,'column',x,'input',int(mask[box].sum()),'output',int(changes.sum()))
        top=.826-row*.400
        fig.text(.018, top, report['name'], weight='bold', fontsize=15, color=fg)
        fig.text(.155, top, f'row {y:,}   ·   column {x:,}', fontsize=12, color=sub)
        for i,t in enumerate(tiles):
            ax=fig.add_axes([.018+i*.194,top-.367,.186,.3564])
            ax.imshow(t, vmin=0, vmax=2 if i==4 else 255, cmap=cm if i==4 else 'gray', interpolation='nearest')
            ax.set_axis_off()
            ax.text(.03,.935,names[i],transform=ax.transAxes,color='white',fontsize=11,weight='medium',
                    bbox={'facecolor':'#162525','edgecolor':'none','pad':4,'alpha':.92})
    fig.text(.018, .013, 'Right panel', weight='bold', color=fg, fontsize=11)
    fig.text(.118, .013, '■', color='#259991', fontsize=12)
    fig.text(.135, .013, 'Prediction changed where CT samples changed', color=fg, fontsize=11)
    fig.text(.533, .013, '■', color='#ef9a0a', fontsize=12)
    fig.text(.55, .013, 'Prediction changed despite identical CT samples at that pixel', color=fg, fontsize=11)
    with dest.open('xb') as f:
        fig.savefig(f,format='png')
    plt.close(fig)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('dest', type=Path)
    args=parser.parse_args()
    figure(args.run,args.dest)
