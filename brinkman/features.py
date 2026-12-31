from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
RUN = ROOT.parent / 'runs' / 'brinkman'

def features(a):
 b=(a==0).astype(float);f=b.mean((1,2))
 x,y=np.meshgrid(np.fft.fftfreq(32)*32,np.fft.fftfreq(32)*32,indexing='ij')
 d=x*x+y*y;d[0,0]=1
 q=np.array([y*y/d,x*x/d,-x*y/d]);q[2,16,:]=q[2,:,16]=0;q[:,0,0]=0
 F=np.fft.fft2(b);F[:,0,0]=0
 out=[np.log(f/(1-f)),f]
 for w in [np.exp(-d/2.25),np.exp(-d/16),np.exp(-d/144)]:
  g=np.fft.ifft2(F[:,None,:,:]*(w*q)).real
  m=(b[:,None]*g).mean((2,3))
  z=m/(f*(1-f))[:,None]
  out.extend(z.T)
  u,v,t=g.transpose(1,0,2,3)
  for phase in [b,1-b]:
   for part in (u*u+t*t,v*v+t*t,t*(u+v)):
    out.append((phase*part).mean((1,2))/(f*(1-f)))
  for part in (u**3+t*t*(2*u+v),v**3+t*t*(2*v+u),t*(u*u+v*v+u*v+t*t)):
   out.append((b*part).mean((1,2))/(f*(1-f)))
 return np.array(out).T

def orb(x):
 # order of each triple xx yy xy
 r=[]
 for swap in [False,True]:
  for s in [1,-1]:
   z=x.copy();a=z[:,2:].reshape(len(x),-1,3)
   if swap:a[:]=a[:,:,[1,0,2]]
   a[:,:,2]*=s;r.append(z)
 return np.vstack(r)
def sym(y):
 a,b,c,d=np.split(y,4)
 return (a+b*[1,1,-1]+c[:,[1,0,2]]+d[:,[1,0,2]]*[1,1,-1])/4
def mat(z):
 return z[..., [0,2,2,1]].reshape(z.shape[:-1]+(2,2))
def vec(A):return A[..., [0,1,0],[0,1,1]]
def func(z,f):
 w,V=np.linalg.eigh(mat(z))
 return vec((V*f(w)[...,None,:])@V.swapaxes(-1,-2))
def log(z):return func(z,np.log)
def exp(z):return func(z,np.exp)
def inv(z):return vec(np.linalg.inv(mat(z)))
def err(p,y):
 norm=lambda t:np.linalg.norm(mat(t),axis=(-1,-2))
 return 100*norm(p-y)/norm(y)
