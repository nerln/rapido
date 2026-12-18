"""Generate benchmark figures from the archived report and lossless predictions."""
from pathlib import Path
import argparse
from hashlib import sha256
import json

from .verify_edits import verified_report
from .figures import canvas, title, INK, MUTED, GRID, PAPER, plt
import numpy as np
from PIL import Image
from matplotlib.patches import Circle

GREEN, GOLD, SLATE, BEIGE = "#006653", "#ad5522", "#526d83", "#dacfc3"
COLORS = dict(fresh=SLATE, box="#97867b", cache=GOLD, update=GREEN)
LABELS = dict(fresh="Full rerun", box="One box", cache="Tile cache", update="Refresh")


def summary(report, dest):
    rows = [c for s in report["surfaces"] for c in s["cases"]]
    fig = canvas(12, 7.3)
    title(fig, .035, .96, "Updating a complete Reader V3 map after a local edit", 19, True)
    title(fig, .035, .892, f"{report['environment']['benchmark']['processor']}    /    {len(rows)} controlled revisions    /    One process per measurement, including startup", 12, color=MUTED)
    for i, key in enumerate(LABELS):
        title(fig, .035+.192*i, .83, "■  "+LABELS[key], 12, True, COLORS[key])
    title(fig, .21, .748, "Time to write the next map", 13, True)
    title(fig, .71, .748, "State kept for this update", 13, True)
    ymax = len(rows)
    for left, width, methods, xlabel in [(.21,.41,tuple(LABELS),"Seconds"),(.71,.235,("cache","update"),"MB  (1 MB = 1,000,000 bytes)")]:
        ax = fig.add_axes((left,.13,width,.558),facecolor=PAPER)
        highest=0
        for i,c in enumerate(rows):
            pos = ymax-1-i
            if len(methods)==4:
                vals = c["wall_seconds"]
                title(fig,.035,.683-i*.1395,c["surface"].split("-")[0],13,True)
                title(fig,.035,.642-i*.1395,"Single edit" if c["version"]==1 else "Two edits",11,color=MUTED)
            else:
                st = c["storage_before_update"]
                vals = dict(cache=st["prior_tilecache_cache_bytes"]/1e6,
                            update=st["refresh_retained_bytes"]/1e6)
            for x in vals.values():
                highest=max(x,highest)
            if pos:
                ax.axhline(pos-.5,color=GRID,lw=.6)
            for mode,offset in zip(methods, np.linspace(.29,-.29,4) if len(methods)==4 else [.13,-.13]):
                value=vals[mode]
                ax.barh(pos+offset,value,height=.145 if len(methods)==4 else .20,color=COLORS[mode])
                ax.annotate(f"{value:.2f}" if len(methods)==4 else f"{value:.1f}",(value,pos+offset),
                            xytext=(4,0),textcoords="offset points",va="center",fontsize=9.6,
                            fontweight="bold" if mode=="update" else "regular",color=COLORS[mode])
        ax.set_ylim(-.5, ymax-.5)
        ax.set_xlim(0, highest*(1.17 if len(methods)==4 else 1.30))
        ax.set_axisbelow(True)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.grid(axis="x",lw=.6,color=GRID)
        ax.tick_params(length=0,colors=MUTED,labelsize=10)
        ax.set_xlabel(xlabel,color=MUTED,fontsize=10)
    title(fig,.035,.046,"Refresh retains a TIFF and a hash manifest. The tile cache keeps uncompressed float32 predictions. Both reuse the same input and weights.",10,color=MUTED)
    fig.savefig(dest/"edits.png")
    plt.close(fig)


def crop(maps, report, key, y, x, side=224):
    f=maps/(key+".tif")
    row=next(r for r in report["runs"] if r["key"]==key)
    if sha256(f.read_bytes()).hexdigest()!=row["tiff_sha256"]:
        raise ValueError(f"{key} hash mismatch")
    with Image.open(f) as img:
        if min(x,y,img.width-x,img.height-y)<side:
            raise ValueError("crop outside map")
        return np.asarray(img.crop((x-side,y-side,x+side,y+side)))


def examples(report,maps,dest):
    for surface in report["surfaces"]:
        name=surface["name"]
        fig=canvas(12,10.5)
        title(fig,.035,.975,name+"   /   Every simulated edit",19,True)
        title(fig,.035,.928,"Matched 448 × 448 crops   ·   Ink values 0–255   ·   Right column shows changed bytes relative to the prior map",11.6,color=MUTED)
        for i,word in enumerate(("Prior map","Full rerun","Refresh","Where bytes changed")):
            title(fig,.035+.24*i,.872,word,12,True)
        for j,(y,x,k) in enumerate(surface["edit_points_yxk"]):
            v=1 if j==0 else 2
            old=crop(maps,report,f"{name}.{v-1}.update",y,x)
            full=crop(maps,report,f"{name}.{v}.fresh",y,x)
            fast=crop(maps,report,f"{name}.{v}.update",y,x)
            top=.835-.266*j
            for i,data in enumerate((old,full,fast,full!=old)):
                ax=fig.add_axes((.035+.24*i,top-.229,.20,.229))
                if i<3:
                    ax.imshow(data,cmap="gray",vmin=0,vmax=255,interpolation="antialiased")
                else:
                    from matplotlib.colors import ListedColormap
                    ax.imshow(data,cmap=ListedColormap(["#152934","#f4b241"]),vmin=0,vmax=1,interpolation="nearest")
                    ax.add_patch(Circle((224,224),64,edgecolor="#fafafa",lw=1,fill=False))
                ax.set_axis_off()
            title(fig,.035,top-.232,f"Revision {v}     /     x {x:,}     y {y:,}     /     Peak shift {k:+d} voxels",10.7,color=MUTED)
        title(fig,.035,.028,"The circle marks the radius of the input edit. Changes can extend beyond it because neighbouring pixels share a prediction window.",10,color=MUTED)
        fig.savefig(dest/(name+"-edits.png"))
        plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("maps",type=Path)
    p.add_argument("report",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    report,_=verified_report(a.maps,a.report)
    a.output.mkdir(exist_ok=False)
    summary(report,a.output)
    examples(report,a.maps,a.output)
