import numpy as np
from scipy.fft import fft2,ifft2
k=np.pi*np.fft.fftfreq(32)
x,y=np.meshgrid(k,k,indexing='ij')
g=np.array([np.sin(x)*np.cos(y),np.cos(x)*np.sin(y),1j*np.sqrt(2/3)*np.sin(x)*np.sin(y)])
den=np.sum(abs(g)**2,axis=0)
den[0,0]=1

def reflection(v):
    f=fft2(v)
    p=(g.conj()*f).sum(1)/den
    f-=2*g*p[:,None]
    f[:,:2,0,0]=0
    return ifft2(f)
def gram(x,y):
    # pack two load directions into real and imaginary parts
    p=(x*y).sum((1,2,3))/2048
    q=(x.conj()*y).sum((1,2,3)).real/2048
    return np.stack([q+p.real,q-p.real,p.imag],1)
def moments(a,n=12):
    a=a[:,::-1,:].transpose(0,2,1)
    c=np.sqrt(a.min((1,2))*a.max((1,2)))[:,None,None]
    r=np.where(a>c,1.,-1.)[:,None]
    v=np.zeros((len(a),3,32,32),complex)
    v[:,0]=1;v[:,1]=1j
    u=v*r
    out=[gram(u,v)]
    for j in range(n):
        v=reflection(u)
        out.append(gram(u,v))
        u=v*r
        out.append(gram(u,v))
    return np.stack(out,1)
def batch(a,n=12):
    return np.vstack([moments(a[i:i+48],n) for i in range(0,len(a),48)])
