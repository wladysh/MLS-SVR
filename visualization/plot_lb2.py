"""Generate German figures for the independent Laplace test."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
root=Path(__file__).resolve().parents[1]
src=root/'runs/laplace_binary'
out=root/'examples/laplace_binary'
out.mkdir(parents=True,exist_ok=True)
data=np.loadtxt(src/'metrics.csv',delimiter=',',skiprows=1)
assert data.shape==(3360,21)
d=data[2450:3150]
e=d[:,-1]
contrast=np.maximum(d[:,4]/d[:,5],d[:,5]/d[:,4])
colors=['#13577c','#d07521','#187865']
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.titlelocation':'left','font.size':10,'axes.titleweight':'bold'})
def save(fig,name):
    fig.tight_layout()
    fig.savefig(out/(name+'.png'),dpi=180,bbox_inches='tight')
    plt.close(fig)
def plot(title):
    fig,ax=plt.subplots(figsize=(7,3.8))
    ax.set_title(title,pad=13)
    ax.grid(axis='y',alpha=.2)
    ax.set_axisbelow(True)
    ax.set_ylabel('Relativer Tensorfehler (%)')
    return fig,ax
fig,axes=plt.subplots(1,3,figsize=(10,3.4))
for j,ax in enumerate(axes):
    x,y=d[:,14+j],d[:,17+j]
    lo,hi=min(x.min(),y.min()),max(x.max(),y.max())
    ax.plot([lo,hi],[lo,hi],color='#64748b',lw=1)
    ax.scatter(x,y,s=8,c=colors[j],alpha=.6)
    ax.set(aspect='equal',xlabel='Q1-FEM',ylabel='MLS-SVR')
    ax.set_title(['Kxx','Kyy','Kxy'][j])
save(fig,'parity')
curve=np.loadtxt(src/'curve.csv',delimiter=',',skiprows=1)
fig,ax=plot('Lernkurve auf 700 unabhängigen Rastern')
for i,name in enumerate(['Median','Mittelwert','95. Perzentil']):
    ax.plot(curve[:,0],curve[:,i+1],'o-',label=name,color=colors[i])
ax.set_xlabel('Trainingsraster')
ax.set_yscale('log')
ax.legend(frameon=False)
save(fig,'learning_curve')
for key,x,xlabel,title in [('angle',d[:,2],'Winkel (°)','Fehler nach Schichtwinkel'),('contrast',contrast,'Verhältnis der Koeffizienten','Fehler nach Materialkontrast')]:
    fig,ax=plot(title+' · 700 Raster')
    ax.scatter(x,np.maximum(e,1e-10),s=11,alpha=.6,color=colors[0])
    ax.set_yscale('log')
    if key=='contrast':ax.set_xscale('log')
    ax.set_xlabel(xlabel)
    save(fig,key)
fig,ax=plot('Fehler je Schichtzahl · 100 Raster pro Gruppe')
for i,p in enumerate([50,95]):
    ax.plot(range(2,9),[np.percentile(e[d[:,1]==n],p) for n in range(2,9)],'o-',color=colors[i],label=['Median','95. Perzentil'][i])
ax.set_xlabel('Anzahl der Schichten')
ax.set_yscale('log')
ax.legend(frameon=False)
save(fig,'layers')
np.savetxt(out/'learning_curve.csv',curve,fmt='%.9g',delimiter=',',header='n,median,mean,p95',comments='')
