"""Audit published contrasts from saved errors, independently of tabulate.py.
Never computes a forecast. Deletion diagnostics leave all fitted models fixed.
"""
from pathlib import Path
from collections import Counter
import csv,math,statistics as st, json, hashlib,zipfile
ROOT=Path(__file__).resolve().parent;T=ROOT/'tables';L=ROOT/'legacy'
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(f,rs):
    with f.open('w',newline='') as o:w=csv.DictWriter(o,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def check(x,y,tol=1e-10):assert abs(x-float(y))<tol,(x,y)
assert __debug__
missing={a['id'] for a in rows(L/'split.csv') if a['CATH_topology']=='-'};assert len(missing)==4
seq=rows(T/'sequence_pairs.csv');assert len(seq)==384
for r in seq:
    assert int(r['missing_cath'])==int(bool(missing & {r['a'],r['b']}));check(100*int(r['identities'])/int(r['columns']),r['identity_pct'])
for short in (True,False):
    tag='primary' if short else 'ns';s='train' if short else 'regime';nm='error' if short else 'mae';n=24 if short else 32
    raw=rows(T/(tag+'_by_entry.csv'));idx={(r[s],r['ps'],r['model'],r['id']):float(r['mae']) for r in raw};assert len(raw)==len(idx)
    pairs=rows(T/(tag+'_pairs.csv'));out=[]
    for p in pairs:
        a,h,m,b=p[s],p['ps'],p['model'],p['reference'];ids=[i for x,y,z,i in idx if (x,y,z)==(a,h,m)];assert len(set(ids))==n
        u=[idx[a,h,m,k] for k in ids];v=[idx[a,h,b,k] for k in ids];changes=[0. if abs(i-j)<1e-10 else 100*(j-i)/j for i,j in zip(u,v)]
        check(st.mean(changes),p['gain']);check(st.mean(u),p[nm]);check(st.mean(v),p['base' if short else 'ref_mae']);assert sum(i>0 for i in changes)==int(p['wins'])
        if a=='transfer':
            group={a['id']:int(a['fold']) for a in rows(L/'split.csv')};assert Counter(group.values())=={i:8 for i in range(4)}
            for q in range(4):check(st.mean(x for x,k in zip(changes,ids) if group[k]==q),p[f'fold{q}'])
            known=[x for x,k in zip(changes,ids) if k not in missing];assert len(known)==28
            out.append(dict(ps=h,model=m,reference=b,all32=p['gain'],fixed_predictions_known28=st.mean(known),wins28=sum(i>0 for i in known)))
    if out:save(T/'known_label_sensitivity.csv',out)
    print('verified',len(pairs),tag,'pairs')
for h,windows in [('100',[12]*4),('1000',[100,200,50,200]),('5000',[200,501,200,501])]:
    rr=[r for r in rows(L/'smoothers.csv') if r['regime']=='transfer' and r['ps']==h];rr.sort(key=lambda r:r['fold']);assert [int(r['long']) for r in rr]==windows
    assert [min([1,3,6,12,24,50,100,200,501],key=lambda k:float(r['validation_'+str(k)])) for r in rr]==windows
assert len(list((ROOT/'runs').glob('*/*.npz')))==1216
for p in (ROOT/'runs').glob('*/*.npz'):
    with zipfile.ZipFile(p) as f:assert f.testzip() is None,p
rs=rows(T/'blocked_by_fold.csv');assert len(rs)==96*16
for r in rows(T/'blocked_summary.csv'):
    rr=[a for a in rs if a['design']==r['design']];nn=sum(int(a['ntest']) for a in rr);assert nn==96*int(r['ntest_per_replica'])
    for field in ['ols','mean12']:check(sum(int(a['ntest'])*float(a[field]) for a in rr)/nn,r[field])
    for field in ['target_reused','any_shared']:check(100*sum(int(a[field]) for a in rr)/nn,r[field+'_pct'])
print('passed: window choices, split diagnostics, pairwise sequence denominators and NPZ integrity')
