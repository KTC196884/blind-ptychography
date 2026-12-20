"""Cross-check the native updates on disposable non-integer, masked scans."""
from pathlib import Path
import subprocess
import tempfile
import unittest

import h5py
import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]


class TestExact(unittest.TestCase):
    def test_native(self):
        for shape in [(6,8),(5,7)]:
            with self.subTest(shape=shape):
                self.check_trajectory(shape)

    def check_trajectory(self,shape):
        rng = np.random.default_rng(431)
        z = lambda s: rng.normal(size=s)+1j*rng.normal(size=s)
        h,w = shape
        n = 6
        shape = (h,w)
        obj, probe = z((h+2,w+2)), z(shape)
        pos = np.array([[0,0],[.3,.6],[2,2],[.1,2],[1,.3],[1.95,1.07]])
        mask = rng.random((n,h,w))>.22
        mag = abs(z((n,h,w)))
        orders = np.array([rng.permutation(n) for _ in range(3)])
        center = (2,5)
        def fft(x):
            return np.roll(np.fft.fft2(np.fft.ifftshift(x),norm='ortho'),center,axis=(0,1))
        def adj(x):
            return np.fft.fftshift(np.fft.ifft2(np.roll(x,(-2,-5),axis=(0,1)),norm='ortho'))

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            scan = base/'datasets/cameraman/768'
            scan.mkdir(parents=True)
            for name,fields in [
                ('objects',{'O0_uniform_seed0':obj, 'O0_ones':np.ones_like(obj)}),('probes',{'P0':probe}),
                ('measurements',dict(positions=pos, valid_mask=mask.astype('u1'),
                     frame_ids=np.arange(n)+1, beam_center_yx=center,I=mag**2))]:
                with h5py.File(scan/(name+'.h5'),'w') as f:
                    for k,v in fields.items(): f[k]=v
            for count in (1,3):
                with h5py.File(base/f'{count}.h5','w') as f:f['acquisition']=orders[:count]

            def run(count,out,options=(),success=True):
                cmd = [ROOT/'build/run_exact_epie','--root',base,'--output',base/out,
                    '--scan','cameraman','--window','768','--order','acquisition',
                    '--orders',base/f'{count}.h5','--object','uniform_seed0','--probe','P0',
                    '--fft-threads','1', *options]
                result = subprocess.run(cmd,capture_output=True,text=True)
                self.assertEqual(result.returncode==0,success,result.stderr)
            run(1,'reject',['--object','ones'],False)
            run(1,'first')
            parent=base/'first/sweep1.h5'
            run(3,'resumed',['--resume-from',parent])
            run(3,'direct',['--wisdom-from',parent])
            for name in ('sweep3.h5','history_sweep3.h5'):
                with h5py.File(base/'direct'/name) as a,h5py.File(base/'resumed'/name) as b:
                    for k in (['obj','probe'] if 'obj' in a else ['history/'+s for s in a['history']]):
                        np.testing.assert_array_equal(a[k][:],b[k][:])
            with h5py.File(base/'direct/history_sweep3.h5') as f:
                self.assertNotIn('alpha', f['parameters'])
                tol=f['parameters/search_diameter_tolerance'][()]
                counts=f['history/region_counts'][:].astype(int).ravel()
                regions=f['history/regions'][:]
                self.assertTrue((counts>=1).all())
                self.assertEqual(regions.shape,(counts.sum(),10))
                self.assertTrue((np.hypot(regions[:,1]-regions[:,0],regions[:,3]-regions[:,2])<=tol).all())
                self.assertEqual(f['parameters/minimum_relative_displacement'][()],1)
                motion=f['history/relative_displacement_sq'][:]
                gap=f['history/relative_gap'][:]
                self.assertTrue(((0<=gap)&(gap<=1e-8)).all())
                self.assertTrue((f['history/evaluations'][:]>=1).all())
                alpha,beta,loss=(f['history/'+key][:] for key in ['alpha','beta','loss'])
            self.assertGreater(max(alpha.max(),beta.max()),2)
            for k, (u,v) in enumerate(zip(alpha.flat,beta.flat)):
                rows=regions[counts[:k].sum():counts[:k+1].sum()]
                x,y=rows[:,4:7]@[u,v,u*v],rows[:,7:10]@[u,v,u*v]
                self.assertTrue(((rows[:,0]<=x)&(x<=rows[:,1])&(rows[:,2]<=y)&(y<=rows[:,3])).any())
            with h5py.File(parent,'r+') as f:
                tol=f['parameters/search_diameter_tolerance'][()]
                del f['parameters/search_diameter_tolerance']
            run(3,'obsolete',['--resume-from',parent],False)
            with h5py.File(parent,'r+') as f:
                f['parameters/search_diameter_tolerance']=tol
                del f['parameters/minimum_relative_displacement']
            run(3,'old_ties',['--resume-from',parent],False)
            with h5py.File(parent,'r+') as f:
                f['parameters/minimum_relative_displacement']=1.
            (base/'first/history_sweep1.h5').unlink()
            run(3,'missing',['--resume-from',parent],False)
            run(1,'first',success=False)
            for it,order in enumerate(orders):
                for t,j in enumerate(order):
                    y,x=pos[j].astype(int)
                    fy,fx=pos[j]-[y,x]
                    slices=[(np.s_[y+i:y+i+h,x+l:x+l+w],a*b)
                            for i,a in enumerate([1-fy,fy]) for l,b in enumerate([1-fx,fx]) if a*b]
                    sample=lambda field: sum(field[s]*a for s,a in slices)
                    patch=sample(obj)
                    field=fft(patch*probe)
                    r=mask[j]*(field-mag[j]*np.exp(1j*np.angle(field)))
                    delta=-adj(r)
                    do=np.zeros_like(obj)
                    for s,a in slices:do[s]+=a*probe.conj()*delta/np.max(abs(probe))**2
                    dp=patch.conj()*delta/np.max(abs(patch))**2
                    # Re-evaluate the original objective by direct FFT for every
                    # trial point, independently of the native polynomial expansion.
                    def evaluate(step):
                        u,v=step
                        pred=fft(sample(obj+v*do)*(probe+u*dp))
                        return .5*np.linalg.norm(mask[j]*(abs(pred)-mag[j]))**2
                    u,v=alpha[it,t],beta[it,t]
                    self.assertTrue(np.isfinite([u,v]).all() and u>=0 and v>=0)
                    cp=np.vdot(dp,dp).real/np.vdot(probe,probe).real
                    co=np.vdot(do,do).real/np.vdot(obj,obj).real
                    h_step=cp*u*u+co*v*v
                    np.testing.assert_allclose(motion[it,t],h_step,rtol=2e-12)
                    k=it*n+t
                    rows=regions[counts[:k].sum():counts[:k+1].sum()]
                    # These random full-rank examples use the original coordinates.
                    np.testing.assert_allclose(h_step,np.min(cp*rows[:,0]**2+co*rows[:,2]**2),rtol=2e-12)
                    start=evaluate((0,0))
                    actual=evaluate((u,v))
                    self.assertLessEqual(actual,start+1e-11)
                    for seed in [(0,0),(2,2),(2,0),(0,2),(1,1),(u,v)]:
                        ref=minimize(evaluate,seed,method="L-BFGS-B",bounds=[(0,None)]*2)
                        self.assertLessEqual(actual,ref.fun+gap[it,t]*start+1e-9)
                    obj+=v*do
                    probe+=u*dp
                self.assertTrue(np.isfinite(loss[it]))
            with h5py.File(base/'direct/sweep3.h5') as f:
                np.testing.assert_allclose(obj,f['obj'][:],atol=1e-11)
                np.testing.assert_allclose(probe,f['probe'][:],atol=1e-11)
