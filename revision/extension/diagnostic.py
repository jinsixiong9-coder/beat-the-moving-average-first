"""Post hoc checks prompted by the contact range audit; no fit or rank changes."""
import json, csv, numpy as np, importlib.util
from experiment import R, out, features, load, predict, writecsv, read
print('mdtraj available:',bool(importlib.util.find_spec('mdtraj')))
rows=[]
for fold in ['f0','f1','f2']:
    folder=out/fold
    with np.load(folder/'Q.npz',allow_pickle=False) as f: b=dict(f)
    for k in read(folder/'roles.json')['test']:
        w,y=features(load([k],'Q'));p=predict(w,b)
        m=read(R/(k+'.json'))['reference_contacts']
        for j,h in enumerate([100,1000,5000]):
            u=y[:,j,0]/10; a=p['MLP'][:,j,0]/10; c=p['W1'][:,j,0]/10
            assert ((u>=0)&(u<=1)).all()
            clip=lambda x:x.clip(0,1)
            snap=lambda x:np.rint(clip(x)*m)/m
            for op,fun in [('raw',lambda x:x),('clip',clip),('grid',snap)]:
                ae=np.mean(np.abs(fun(a)-u));ce=np.mean(np.abs(fun(c)-u))
                rows.append(dict(fold=fold,id=k,ps=h,operation=op,contacts=m,n=len(u),out_of_range=int(((a<0)|(a>1)).sum()),mean_error=ae,w1=ce,gain=100*(1-ae/ce) if ce>0 else None))
writecsv(R/'Q_bound_check.csv',rows)
summary=[]
for panel in ('holdout','rotating'):
    for ps in (100,1000,5000):
        for op in ('raw','clip','grid'):
            for min_count in (1,2,50):
                v=[r for r in rows if r['ps']==ps and r['operation']==op and r['contacts']>=min_count and (r['fold']=='f0' or panel=='rotating')]
                g=[r['gain'] for r in v];n=len(g); valid=all(x is not None for x in g)
                summary.append(dict(panel=panel,ps=ps,op=op,min_count=min_count,chains=n,n=sum(r['n'] for r in v),out_of_range=sum(r['out_of_range'] for r in v),gain=np.mean(g) if valid else None,wins=sum(x>0 for x in g) if valid else None,min_contacts=min(r['contacts'] for r in v)))
writecsv(R/'Q_bound_summary.csv',summary)
for r in summary:
    if r['ps']==1000 and (r['op']=='raw' or r['min_count']==1):print(*r.values())
print('contact count below 50:',[(r['fold'],r['id'],r['contacts'],r['gain']) for r in rows if r['contacts']<50 and r['ps']==1000 and r['operation']=='raw'])
print('DONE DIAGNOSTICS')
