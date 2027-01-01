import numpy as np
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
