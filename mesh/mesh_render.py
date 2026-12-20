"""Re-render precisely the cells affected by a mesh edit, using local CT slabs."""
import ctypes as C
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from layout import layout, affected

KERNEL=Path(__file__).with_name('mesh_render.dylib')
P=C.c_void_p
I=C.c_int
_lib=C.CDLL(str(KERNEL))
_rows=_lib.render_rows
_rows.restype=I
_rows.argtypes=[P,I,I,I,P,P,P,P,I,I,I,I,P]

class Volume:
    """Hold references to immutable raw CT blocks for the lifetime of the lookup table."""
    def __init__(self, shape, chunks):
        self.shape=tuple(map(int,shape))
        if len(self.shape)!=3 or not all(2<=n<=100000 for n in self.shape):
            raise ValueError('bad CT shape')
        self._table=np.zeros(tuple((k+127)//128 for k in self.shape),np.uintp)
        self._maps=[]
        for key,source in chunks:
            if len(key)!=3 or any(not 0<=v<m for v,m in zip(key,self._table.shape)):
                raise ValueError('bad chunk key')
            if isinstance(source, Path):
                if source.stat().st_size!=128**3: raise ValueError('chunk length')
                source=np.memmap(source,dtype='u1',mode='r')
            if source.dtype!=np.uint8 or source.size!=128**3 or not source.flags.c_contiguous:
                raise ValueError('invalid CT block')
            if self._table[key]: raise ValueError('duplicate chunk')
            self._maps.append(source)
            self._table[key]=source.ctypes.data
        self._table.flags.writeable=False

    def _render(self, geo, selected, img):
        points,normals,valid=geo
        h,w=valid.shape
        geom=[np.ascontiguousarray(x,dtype=np.float64) for x in (points,normals)]
        masks=[np.ascontiguousarray(x,dtype='u1') for x in (valid,selected)]
        if (min(h,w)<1 or max(h,w)>50000 or any(x.shape!=(h,w,4,3) for x in geom)
            or masks[1].shape!=(h,w) or img.shape!=(17,20*(h+1),20*(w+1))
            or img.dtype!=np.uint8 or not img.flags.c_contiguous or not img.flags.writeable):
            raise ValueError('array shape or type')
        args=[self._table.ctypes.data,*self.shape,*(x.ctypes.data for x in geom+masks),h+1,w+1]
        def work(start):
            return _rows(*args,start,min(start+4,h),img.ctypes.data)
        with ThreadPoolExecutor(max_workers=4) as pool:
            codes=list(pool.map(work,range(0,h,4)))
        if any(codes): raise ValueError('missing chunk or point outside CT')
        img.flags.writeable=False
        return img

    def full(self, mesh):
        geo=layout(*mesh)
        slab=np.zeros((17,mesh[0].shape[0]*20,mesh[0].shape[1]*20),np.uint8)
        return geo,self._render(geo,geo[2],slab)

    def revise(self, prior_geo, prior_slab, mesh):
        geo=layout(*mesh)
        changed=affected(prior_geo,geo)
        return geo,self._render(geo,changed,prior_slab.copy()),changed
