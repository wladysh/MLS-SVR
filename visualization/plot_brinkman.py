"""Reproduce the two Brinkman example figures from the saved evaluation."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.io import loadmat

out = Path(__file__).resolve().parents[1] / 'runs/brinkman'
data = loadmat(out / 'evaluation.mat')
c, y, p = (data[key] for key in ('curve', 'Y', 'P'))
colors = ['#15557a','#0d8578','#c55d27']
labels = ['Kxx','Kyy','Kxy']
plt.rcParams.update({'axes.spines.top':False, 'axes.spines.right':False,
                     'axes.labelcolor':'#233c50','text.color':'#19354a',
                     'font.size':10,'axes.grid':True,'grid.alpha':.18})
fig, axes = plt.subplots(1,2,figsize=(11,4),layout='constrained')
fig.suptitle('Brinkman   /   Lernkurve auf 180 festen Testfeldern',weight='bold')
for ax, start, names, title in zip(axes, (1,4), (labels,['Median','Mittelwert']),
                                    ('RMSE je Komponente','Relativer Frobenius-Fehler (%)')):
    for j, name in enumerate(names):
        ax.plot(c[:,0], c[:,start+j], 'o-', color=colors[j], label=name, ms=5)
    ax.set(xlabel='Trainingsfelder',ylabel=title,ylim=(0,None))
    ax.set_xticks(c[:,0])
    ax.legend(frameon=False)
axes[0].ticklabel_format(axis='y',style='sci',scilimits=(0,0))
fig.savefig(out/'learning_curve.png',dpi=180)
fig, axes = plt.subplots(1,3,figsize=(11,4),layout='constrained')
fig.suptitle('Brinkman   /   Vorhersage und spektrale Referenz',weight='bold')
for i,ax in enumerate(axes):
    lo,hi = min(y[:,i].min(),p[:,i].min()),max(y[:,i].max(),p[:,i].max())
    ax.plot([lo,hi],[lo,hi],'--',color='#758794',lw=1)
    ax.scatter(y[:,i],p[:,i],s=13,color=colors[i],alpha=.65)
    ax.set(xlabel='Referenz',title=labels[i],aspect='equal')
axes[0].set_ylabel('Vorhersage')
fig.savefig(out/'parity.png',dpi=180)
