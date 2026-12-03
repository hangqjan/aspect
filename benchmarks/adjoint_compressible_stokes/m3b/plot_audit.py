#!/usr/bin/env python3
"""Visualize actual native FD convergence and conflicting P0 support traces."""
import csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
HERE=Path(__file__).resolve().parent
DATA=HERE/'validation'
def main():
 data=json.loads((DATA/'summary-release.json').read_text())['cases']
 choose=lambda mode:next(r for r in data if r['dim']==2 and r['refinement']==2 and r['ranks']==1 and r['bottom']==0 and r['scale']==2.3 and not r['up'] and r['mode']==mode)
 smooth=choose('rho support');p0=choose('cell rho')
 fig,axes=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
 for row,label,marker in [(smooth,'Smooth density trace','o'),(p0,'P0: assumed trace vs native FD','s')]:
  steps=np.array(row['steps']);errors=np.abs(np.array(row['fd'])-row['paired_vjp']);axes[0].loglog(steps,errors,marker+'-',label=label)
 ref=np.array(smooth['steps']);anchor=abs(smooth['fd'][0]-smooth['paired_vjp']);axes[0].loglog(ref,anchor*(ref/ref[0])**2,'k:',label='Order 2 reference')
 axes[0].set(xlabel='Signed perturbation step h',ylabel='|native central FD - VJP|',title='Fixed-state derivative audit');axes[0].legend(fontsize=8);axes[0].grid(True,which='both',alpha=.2)
 candidates=[]
 for path in (DATA/'cases'/p0['name']).glob('trace-candidates-rank*.csv'):
  candidates+=list(csv.DictReader(path.open()))
 groups={}
 for r in candidates:groups.setdefault(float(r['x']),[]).append(float(r['density_direction']))
 x=np.array(sorted(groups));lo=np.array([min(groups[p]) for p in x]);hi=np.array([max(groups[p]) for p in x]);axes[1].vlines(x,lo,hi,color='#bd562d',lw=3)
 axes[1].scatter(x,lo,label='Candidate minimum',marker='o',color='#326b9e');axes[1].scatter(x,hi,label='Candidate maximum',marker='x',color='#bd562d')
 axes[1].set(xlabel='Boundary support coordinate x',ylabel='P0 density perturbation direction',title='Shared node: multiple cell-local traces');axes[1].legend(fontsize=8);axes[1].grid(alpha=.2)
 dest=HERE/'figures';dest.mkdir(exist_ok=True)
 fig.savefig(dest/'fixed_state_audit.png',dpi=180);fig.savefig(dest/'fixed_state_audit.svg');plt.close(fig)
if __name__=='__main__':main()
