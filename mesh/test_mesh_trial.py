"""Small synthetic CPU run for the benchmark and scoring interfaces."""
from pathlib import Path
import tempfile,json, unittest
from unittest.mock import patch
import numpy as np
from mesh_render import Volume
from mesh_ink import InkSession
from rapido import infer
import bench_mesh
import score_mesh

class RunTest(unittest.TestCase):
    def test_driver_on_synthetic_chart(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            out=root/'run'
            out.mkdir()
            y,x=np.indices((22,25),dtype='f')
            ids=np.ones(y.shape,dtype='u1')
            xyz=np.stack([20+x*3,20+y*3,60+x*0],axis=2)
            moved=xyz.copy()
            moved[10:13,10:14,2]+=5
            pair=((xyz,ids),(moved,ids.copy()))
            raw=np.random.default_rng(108).integers(0,256,(128,128,128),dtype='u1')
            for key in ['306','343']:
                ct=root/'ct'/key
                (ct/'0/0').mkdir(parents=True)
                raw.tofile(ct/'0/0/0')
                (ct/'.zarray').write_text(json.dumps(dict(dtype='|u1',shape=[128]*3,chunks=[128]*3)))
            v=Volume((128,128,128),[((0,0,0),raw)])
            frozen={'shape':[22,25]}
            load=lambda *a:pair
            fp='ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a'
            weight=root/'dummy'
            weight.write_text('sample')
            digest=infer.sha256_file
            original=infer.blend
            with (patch.multiple(bench_mesh,HERE=root,load_pair=load,summary=lambda *a:frozen,
                                 warm=lambda m:lambda t:t[:,0,8].sigmoid(),
                                 validate_pins=lambda:'fixture',volume=lambda *a:v,
                                 InkSession=lambda a,b,c,d:InkSession(a,b,c,'cpu')),
                  patch.multiple(infer,load_v3=lambda *a:None,sync=lambda *a:None,
                                 sha256_file=lambda p:fp if p==weight else digest(p),
                                 blend=lambda v,f,p,d:original(v,f,p,'cpu')),
                  patch.multiple(score_mesh,validate_pins=lambda:'fixture',summary=lambda *a:frozen)):
                score_mesh.require(list(score_mesh.ORDER)==['306','343'],'surface order')
                for k in ('306','343'):
                    bench_mesh.bench(k,weight,out)
                score_mesh.score(out)
                result=json.loads((out/'score.json').read_text())
                for k in ('306','343'):
                    r=json.loads((out/f'{k}.json').read_text())
                    g=result['gates'][k]
                    self.assertTrue(all(v for label,v in g.items() if label!='at_least_2x'),g)
                    r['diff']['slab_mismatch']=1
                    self.assertFalse(score_mesh.gates(r)['exact_slab'])
                    r['expected']['update']+=1
                    self.assertFalse(score_mesh.gates(r)['counts'])
                    r['probe'][0]['mismatches']=1
                    self.assertFalse(score_mesh.gates(r)['probe'])
                with self.assertRaises(ValueError):score_mesh.score(out)
