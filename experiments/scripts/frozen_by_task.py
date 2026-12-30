"""Final gain of MAE and ACP (run name PIDM) with Frozen adaptation per task, on the seven new seeds of stage 33, and, as a
check, of MAE with FullFT on ten seeds. Mean over settings per seed, Student-t 95% interval over seeds.
Usage: python frozen_by_task.py    (printed output: logs/study2/analysis/sec33/frozen_by_task_new_seeds.txt)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

A = Path(__file__).resolve().parent.parent / 'logs' / 'study2' / 'analysis'
b=pd.read_csv(A / 'budgets.csv'); b['iters']=b.run_id.str.extract(r'__it(\d+)$')[0].astype(int)
b=b[(b.K==600)&(b.iters==600)]
new=[13,21,123,256,512,777,2024]; S10=new+[7,42,99]
def tab(init,mode,st,seeds): 
    q=b[(b.init==init)&(b['mode']==mode)&b.stage.isin(st)&b.seed.isin(seeds)].sort_values('stage').drop_duplicates(['task','seed']); return q.pivot(index='seed',columns='task',values='ret')
s=tab('random','FullFT',[1,2],S10); m=tab('MAE','FullFT',[1,2],S10); print(s.shape,m.shape)
def rep2(name,r,s,tasks):
    x=((r[tasks]-s.loc[r.index,tasks])/s[tasks].mean()).mean(axis=1).dropna(); h=stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)); print(f'{name:40s} {x.mean():+.5f} [{x.mean()-h:+.5f}, {x.mean()+h:+.5f}] n={len(x)}')
T={'hold':['state_setpoint_baseQuad_clean','state_setpoint_x500_clean','ss_lmf2_clean'],'recovery':['recovery_baseQuad','recovery_x500','recovery_lmf2'],'far':['agg_baseQuad','agg_x500','agg_lmf2']}
s7=s.loc[new]
for i,n in (('MAE','MAE-Frozen'),('PIDM','ACP-Frozen')):
    f=tab(i,'EncFrozen',[33],new); rep2(n+' nine',f,s7,sum(T.values(),[]))
    for k,v in T.items(): rep2(n+' '+k,f,s7,v)
for k,v in T.items(): rep2('check MAE-FullFT 10 '+k,m,s,v)
