"""Common mesh geometry, affected-cell mask and conservative CT chunk inventory."""
from pathlib import Path
import itertools, json, sys
import numpy as np

def corners(x):
    return np.stack((x[:-1,:-1], x[:-1,1:], x[1:,:-1], x[1:,1:]), axis=2)

def layout(xyz, ids):
    """Bilinear positions per cell, central-difference unit normals per vertex.
    Cells crossing distinct source charts are not rendered. Normal support is
    also restricted to one chart. A zero normal means no samples at this node.
    """
    if xyz.dtype!=np.float32 or xyz.shape!=(*ids.shape,3) or ids.dtype!=np.uint8 or ids.ndim!=2:
        raise ValueError('Expected float32 XYZ, uint8 chart ids')
    xyz=xyz.astype(np.float64)
    if not np.isfinite(xyz).all() or (xyz[ids!=0]<0).any(): raise ValueError('Invalid coordinates')
    c=corners(xyz)
    chart=corners(ids)
    valid=(chart[...,0]!=0)&np.all(chart==chart[...,:1],axis=2)
    n=np.zeros_like(xyz)
    mid=ids[1:-1,1:-1]
    good=(mid!=0)&(ids[1:-1,:-2]==mid)&(ids[1:-1,2:]==mid)&(ids[2:,1:-1]==mid)&(ids[:-2,1:-1]==mid)
    cross=np.cross(xyz[1:-1,2:]-xyz[1:-1,:-2],xyz[2:,1:-1]-xyz[:-2,1:-1])
    nx,ny,nz=np.moveaxis(cross,-1,0)
    mag=np.sqrt(nx*nx+ny*ny+nz*nz)
    good&=mag>1e-10
    n[1:-1,1:-1][good]=cross[good]/mag[good,None]
    nc=corners(n)
    valid &= np.any(nc!=0,axis=(2,3))
    return c,nc,valid

def affected(old,new):
    a,b,u=old
    c,d,v=new
    if a.shape!=c.shape: raise ValueError('mesh dimensions differ')
    return (u!=v) | ((v&u) & (np.any(a!=c,axis=(2,3))|np.any(b!=d,axis=(2,3))))

def chunk_keys(surfaces, shape, size=128):
    """All trilinear neighbours at signed offsets -7.5..8.5 lie within this box.
    size is the side of the blocks to list: 128, or 64 for the cubes of a .vcd3d.zarr scan."""
    keys=set()
    for c,nc,ok in surfaces:
        cells=c[ok]
        if (cells.min(axis=1)-9 < 0).any() or (cells.max(axis=1)+10 >= np.array(shape)[::-1]).any():
            raise ValueError("Trilinear support outside scan")
        lo=np.floor((cells.min(axis=1)-9)/size).astype(int)
        hi=np.floor((cells.max(axis=1)+10)/size).astype(int)
        if (lo<0).any() or (hi*size>=np.array(shape)[::-1]).any(): raise ValueError("outside scan")
        for a,b in np.unique(np.column_stack((lo,hi)),axis=0).reshape(-1,2,3):
            keys.update(itertools.product(*(range(u,v+1) for u,v in zip(a[::-1],b[::-1]))))
    return ['/'.join(map(str,k)) for k in sorted(keys)]

def plan(root,key):
    from mesh_inputs import load_pair
    pair=load_pair(key,root)
    shapes=json.loads((root/'ct'/key/'.zarray').read_text())
    layouts=[layout(*s) for s in pair]
    keys=chunk_keys(layouts,shapes['shape'])
    print(key,len(keys),round(len(keys)*128**3/1e9,3),"GB", "shapes", [s[0].shape for s in pair],flush=True)
    with (root/f"{key}-keys.json").open("x") as f: json.dump(keys,f,indent=1)

if __name__=="__main__":
    for key in sys.argv[1:]:plan(Path.cwd(),key)
