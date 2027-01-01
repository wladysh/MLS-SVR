"""Lossless conversion of a current LB2 or BKV3 text export."""
from pathlib import Path
import math, struct, sys
import numpy as np

def pack(src, dest):
    with open(src,encoding='ascii') as f:
        tag,n,d,p=f.readline().split()
        magic,width={'LB2':(b'L2B1',41),'BKV3':(b'B3B1',38)}[tag]
        n,d,p=int(n),int(d),float(p)
        if not (0<n<=100000 and d==width and math.isfinite(p) and p>0):
            raise ValueError('Invalid header')
        a=np.loadtxt(f,dtype='<f8')
    if a.shape!=(2*d+3+n*(d+3),) or not np.isfinite(a).all() or min(a[d:2*d])<=0:
        raise ValueError('Invalid parameters')
    buf=struct.pack('<4sIId',magic,n,d,p)+a.tobytes()
    dest=Path(dest)
    if dest.exists():
        if dest.read_bytes()!=buf:raise FileExistsError(dest)
    else:
        with dest.open('xb') as f:f.write(buf)
    assert dest.read_bytes()==buf
    print(tag,n,d,len(buf),'bytes',dest)

if __name__=='__main__':
    if len(sys.argv)!=3:raise SystemExit('Usage: python3 common/pack_models.py input.txt output.bin')
    pack(*sys.argv[1:])
