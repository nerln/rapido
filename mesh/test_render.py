import unittest
import numpy as np
from mesh_render import Volume
from layout import layout,chunk_keys

def sheet():
    v,u=np.indices((6,7),dtype=np.float32)
    return np.stack((u*20+68,v*20+78,0*v+127.75),axis=-1),np.ones(u.shape,'u1')

def cube():
    z,y,x=np.indices((128,128,128),dtype=np.uint8)
    return Volume((256,256,256),[((iz,iy,ix),np.ascontiguousarray(
        (x//2+y//3+z//4+iz*23+iy*9+ix*35).astype('u1'))) for iz,iy,ix in np.ndindex(2,2,2)])

class RenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ct=cube()

    def test_xyz_sampling(self):
        mesh=sheet()
        geo,img=self.ct.full(mesh)
        self.assertEqual(len(chunk_keys([geo],self.ct.shape)),8)
        self.assertTrue(np.all(geo[1][1,1,:,:]==[0,0,1]))
        self.assertEqual(img.shape,(17,120,140))
        self.assertFalse(img.flags.writeable)
        self.assertTrue(np.all(img[:,100:]==0))
        self.assertTrue(np.all(img[:,:,120:]==0))
        for y,x in ((49,59),(50,59),(49,60),(20,78)):
            for plane in range(17):
                xx,yy,zz=68+x+.5,78+y+.5,127.75+plane-7.5
                t=0
                for a,b,c in np.ndindex(2,2,2):
                    i,j,k=int(xx)+a,int(yy)+b,int(zz)+c
                    val=i%128//2+j%128//3+k%128//4+(k//128)*23+(j//128)*9+(i//128)*35
                    t+=val*(1-abs(i-xx))*(1-abs(j-yy))*(1-abs(k-zz))
                self.assertEqual(img[plane,y,x],int(t+.5))

    def test_revise(self):
        mesh=sheet()
        geo,slab=self.ct.full(mesh)
        q,id2=sheet()
        q[3,3,2]+=14
        for change in (None,0,2):
            if change is not None:id2[3,3]=change
            ng,updated,changed=self.ct.revise(geo,slab,(q,id2))
            _,full=self.ct.full((q,id2))
            self.assertTrue(changed.any())
            np.testing.assert_array_equal(updated,full)
            self.assertFalse(np.array_equal(slab,full))
            if change is not None:self.assertFalse(full[:,55:68,55:68].any())
            _,back,_=self.ct.revise(ng,updated,mesh)
            np.testing.assert_array_equal(back,slab)
        _,same,mask=self.ct.revise(geo,slab,mesh)
        self.assertFalse(mask.any())
        np.testing.assert_array_equal(same,slab)

    def test_guards(self):
        with self.assertRaises(ValueError): Volume((256,256,256),[]).full(sheet())
        q,ids=sheet()
        q[3,3]=[238,238,238]
        with self.assertRaises(ValueError): Volume((200,200,200),[]).full((q,ids))
        with self.assertRaises(ValueError): Volume((256,256,256),[((0,0,0),np.zeros(2,dtype='u1'))])
        q[0,0]=np.nan
        with self.assertRaises(ValueError):layout(q,ids)

    def test_no_interpolation_between_charts(self):
        xyz,idx=sheet()
        idx[:,3:]=2
        g,before=self.ct.full((xyz,idx))
        self.assertFalse(before[:,:,40:60].any())
        idx[:]=1
        g2,after,modified=self.ct.revise(g,before,(xyz,idx))
        self.assertTrue(after[:,:,40:60].any())
        self.assertTrue(modified.any())
        np.testing.assert_array_equal(after,self.ct.full((xyz,idx))[1])
