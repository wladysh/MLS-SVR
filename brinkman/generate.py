"""Periodic Stokes-Brinkman reference. Axis order is x,y with y increasing upwards."""
import numpy as np
from pathlib import Path
from multiprocessing import Pool
ROOT = Path(__file__).resolve().parent
from fem import controls
FEM_FIELDS, FEM_K = controls()
from scipy.fft import fft2,ifft2,fftfreq
from functools import lru_cache
@lru_cache(None)
def tables(n):
 x,y=np.meshgrid(fftfreq(n)*n*2*np.pi,fftfreq(n)*n*2*np.pi,indexing='ij')
 d=x*x+y*y
 ix=d.copy();ix[0,0]=1
 P=np.array([1-x*x/ix,1-y*y/ix,-x*y/ix])
 P[:,n//2,:]=0;P[:,:,n//2]=0
 return d,P
def solve(a,r):
 f=np.repeat(np.repeat(a==0,r,0),r,1).astype(float);n=len(f)
 d,P=tables(n);m=1000*(1-f.mean())
 D=P/(d+m);alpha=1000*(1-f)-m
 def pre(v):
  x,y=fft2(v)
  return ifft2(np.array([D[0]*x+D[2]*y,D[2]*x+D[1]*y])).real
 # PCG in the solenoidal subspace. Track (m-Delta)p separately.
 out=[]
 for e in np.eye(2):
  b=e[:,None,None]*f
  v=pre(b);u=np.zeros_like(v);rho=(b*v).sum();hp=b.copy();rho0=rho
  for i in range(120):
   t=hp+alpha*v
   step=rho/(t*v).sum()
   u+=step*v;b-=step*t;z=pre(b);q=(b*z).sum()
   if q<1e-12*rho0:break
   v=z+q/rho*v;hp=b+q/rho*hp;rho=q
  else:raise RuntimeError('No CG convergence')
  out.append((u*f).sum((1,2))/f.sum())
 return np.array([out[0][0],out[1][1],(out[0][1]+out[1][0])/2])
x,y=np.indices((32,32))+.5
def grid(edges,angle,shift=0,mode='crop'):
 if mode=='crop':
  t=np.deg2rad(angle)
  pos=(y-16)*np.cos(t)-(x-16)*np.sin(t)+16
 else:
  p,q=angle;pos=p*y-q*x
 return 1000*(np.searchsorted(edges,(pos+shift+1e-12)%32,side='right')%2)
def key(a):
 # translation, reflection and quarter-turn invariant fingerprint
 z=np.rint(np.fft.ifft2(abs(np.fft.fft2(a==0))**2).real).astype('<i2')
 return min(np.roll(np.flip(v,axis=ax),1,axis=ax).tobytes() for v in (z,z.T) for ax in ((),(0,),(1,),(0,1)))
def generate():
 rng=np.random.default_rng(411)
 seen={key(row) for row in FEM_FIELDS}
 profiles=set()
 for split,count,dirs in [('test',180,[(3,1),(3,-1),(3,2),(4,1),(5,2)]),('val',100,[(4,3),(5,1)]),('train',600,[(1,0),(1,1),(2,1),(1,2),(5,3),(2,-3)])]:
  i=0
  while i<count:
   n=2+i%7
   mode='periodic' if i%5==0 else 'crop'
   ang=dirs[rng.integers(len(dirs))] if mode=='periodic' else rng.uniform(0,180)
   edges=sorted(rng.choice(np.arange(1,32),n-1,replace=False).tolist())
   profile=tuple(edges)
   if n>2 and profile in profiles:continue
   shift=rng.uniform(0,32)
   a=grid(edges,ang,shift,mode)
   k=key(a)
   if k in seen or a.max()==a.min():continue
   seen.add(k);profiles.add(profile)
   yield a,(split,n,mode,str(ang),str(edges),shift)
   i+=1

def sweep():
 profiles=[[13],[4,12,23],[2,5,11,15,19,21,28]]
 return np.array([grid(profiles[i%3],i,2.25) for i in range(180)])
def extra(original, meta, controls):
 rng=np.random.default_rng(31241)

 seen={key(a) for a in list(original)+list(sweep())+list(controls)}
 profiles=set(meta[:280,4])
 out=[]
 while len(out)<2200:
  n=int(rng.integers(2,9))
  e=sorted(rng.choice(np.arange(1,32),n-1,replace=False).tolist())
  if n>2 and str(e) in profiles:continue
  if rng.random()<.24:
   dirs=[(1,0),(1,1),(2,1),(2,-3),(5,3),(5,4),(7,1),(6,-1),(7,3)]
   a=grid(e,dirs[rng.integers(len(dirs))],rng.uniform(0,32),'periodic')
  else:a=grid(e,rng.uniform(0,180),rng.uniform(0,32))
  k=key(a)
  if k in seen or a.max()==a.min():continue
  seen.add(k);out.append(a)
 return np.array(out,dtype=np.uint16)

def geometry():
    fields, meta = zip(*generate())
    original = np.array(fields)
    controls = list(FEM_FIELDS)
    for direction in [(3,1),(3,-1),(3,2),(4,1),(5,2)]:
        for w in [10,14,18]:
            controls.append(grid([w],direction,0,'periodic'))
    controls.extend(grid([w,16,32-w],0) for w in [2,4,8])
    controls.extend(grid([16],angle) for angle in [0,15,30,45,60,90,135])
    controls.extend(grid([w],0) for w in [1,4,28,31])
    added = extra(original,np.array(meta),controls)
    a = np.concatenate([original[280:],added,original[180:280],original[:180],controls,sweep()])
    held_out = {key(b) for b in a[2800:]}
    keep = [i for i in range(2800) if key(a[i]) not in held_out]
    assert len(keep)==2796
    ix = np.r_[keep,2800:len(a)]
    return a[ix], ix

def reference(pair):
    i,a = pair
    if 600 <= i < 2800:
        high = solve(a,4)
        return high+(high-solve(a,2))/3
    if i < 3080:
        high = solve(a,6)
        return high+0.8*(high-solve(a,4))
    if i < 3104:
        return FEM_K[i-3080]
    return solve(a,8 if i<3133 else 6)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--rebuild',action='store_true')
    parser.add_argument('--workers',type=int,default=4)
    args = parser.parse_args()
    fields, ix = geometry()
    cache = ROOT/'data/layers.npz'
    if args.rebuild:
        with Pool(args.workers) as pool:
            labels = list(pool.imap(reference,zip(ix,fields),chunksize=4))
        tmp = cache.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,fluid=fields==0,K=labels,source_index=ix)
        tmp.replace(cache)
    else:
        d = np.load(cache)
        np.testing.assert_array_equal(fields==0,d['fluid'])
        np.testing.assert_array_equal(ix,d['source_index'])
    print('Verified geometry and split:',len(ix))
