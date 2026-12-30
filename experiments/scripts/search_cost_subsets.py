"""How often a smaller hyperparameter search finds a setup with which training from scratch matches MAE with FullFT.

Uses the eight setups of the search (stages 1, 28, 46, 47, and 51: learning-rate ceiling, backpropagation length, input
normalization) on six settings and seeds 7, 42, 99. Every return is divided by the seed-mean return of training from
scratch with the common setup in the same setting.
Usage: python search_cost_subsets.py    (printed output: logs/study2/analysis/sec33/search_cost_subsets.txt)
"""
from pathlib import Path

import numpy as np
import pandas as pd

A = str(Path(__file__).resolve().parent.parent / 'logs' / 'study2' / 'analysis') + '/'
b=pd.read_csv(A+'budgets.csv'); b['iters']=b.run_id.str.extract(r'__it(\d+)$')[0].astype(int)
b=b[(b.K==600)&(b.iters==600)&(b['mode']=='FullFT')&b.seed.isin([7,42,99])]
T=[t for t in b[b.stage==1].task.unique()]; print(T)
b=b[b.task.isin(T)]
c=b[b.stage.isin([1,28,46,47,51])&b.init.str.startswith(('random','MAE'))].groupby(['stage','init']).size(); print(c.to_string())
S={'common':'','bptt32':'_bptt32','runnorm':'_runnorm','bptt32+runnorm':'_C3_bptt32_runnorm','C5':'_C5','C5+bptt32':'_C5_bptt32','C5+runnorm':'_C5_runnorm','C5+bptt32+runnorm':'_C5_bptt32_runnorm'}
b=b[b.stage.isin([1,28,46,47,51])]; sd=[7,42,99]
def M(a): return np.array([[[b[(b.init==a+s)&(b.task==t)&(b.seed==k)].ret.iloc[-1] for k in sd] for t in T] for s in S.values()])
R,P=M('random'),M('MAE'); ref=R[0].mean(1)[:,None]; R=R/ref; P=P/ref
names=list(S); mR=R.mean((1,2)); target=P[0].mean(); print('MAE-FullFT common',round(target,3)); print({n:round(x,3) for n,x in zip(names,mR)})
good=mR>=target; print('setups that match:',[n for n,g in zip(names,good) if g])
# per setting: does the best / the tuned setup match MAE-FullFT common there
for i,t in enumerate(T): print(t,'MAE',round(P[0,i].mean(),2),'scratch by setup',np.round(R[:,i].mean(1),2),'n matching',int((R[:,i].mean(1)>=P[0,i].mean()).sum()))
def pick(cost,sels,crit):
    ok=[]; 
    for ti,si in sels:
        sc=R[:,ti][:,:,si].mean((1,2)); ok.append(crit(int(sc.argmax()),ti))
    print(f'{cost}: hit {np.mean(ok):.2f} over {len(ok)} choices')
avg=lambda j,ti: good[j]
own=lambda j,ti: R[j,ti].mean()>=P[0,ti].mean()
sub=[[0],[1],[2]]; all3=[0,1,2]
for nm,cr in (('average over six settings',avg),('in the searched settings',own)):
    print('--- criterion:',nm)
    pick('1 setting x 1 seed, 8 runs',[([i],s) for i in range(6) for s in sub],cr)
    pick('1 setting x 3 seeds, 24 runs',[([i],all3) for i in range(6)],cr)
    pick('6 settings x 1 seed, 48 runs',[(list(range(6)),s) for s in sub],cr)
    pick('6 settings x 3 seeds, 144 runs',[(list(range(6)),all3)],cr)
from math import comb
print('expected setups tried in random order until one of',good.sum(),'good of the 7 others:',round((7+1)/(good.sum()+1),2))
