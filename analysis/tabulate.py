"""Join already scored results only; does not import training code or fit models.
All changes are paired per entry. Do not bootstrap overlapping transfer folds.
"""
import os,sys,hashlib,json,itertools
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parent;os.chdir(ROOT/'legacy');sys.path.insert(0,str(Path.cwd()))
from util import read,write,paired,NEW,PANEL,Q,partitions,H,np,spr
T=ROOT/'tables';R=ROOT/'runs'; SHORT=(10,50,100)

def check_provenance():
    cpu={r['file']:r['sha256'] for r in read(T/'handover_sha256.csv')}; colab=json.loads((T/'gpu.json').read_text());gpu=colab['files']
    assert cpu.keys().isdisjoint(gpu) and set(cpu)|set(gpu)=={p.relative_to(ROOT).as_posix() for p in R.glob('*/*') if p.suffix in ['.npz','.csv']}
    for name,sha in (cpu|gpu).items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==sha,name
    assert (len(cpu),len(gpu))==(1220,204) and sum(i.endswith('.npz') for i in gpu)==175
    print('Unchanged CPU files:',len(cpu),'new files:',len(gpu),'on',colab['device'])

def collate(rows,keys,models,roles,horizons):
    expect=set(itertools.product(keys,models,roles,horizons));by=defaultdict(list)
    for r in rows:
        k,m,s,h=r['id'],r['model'],r['role'],int(r['ps']);assert (k,m,s,h) in expect,(k,m,s,h);expect.remove((k,m,s,h))
        a,b=float(r['mae']),float(r['mse']);assert np.isfinite(a+b) and b>=a*a and a>0
        by[k,m,h].append((a,b))
    assert not expect, sorted(expect)[:5]
    return {k:np.mean(vals,0) for k,vals in by.items()}

def allscores(folder,keys):return [r for k in keys for r in read(R/f'{folder}/{k}.csv')]

def primary():
    one=[''.join(a) for a in itertools.permutations('123')];two=list('123');rows=[];stored=read(T/'frozen_full_scores.csv')
    legacy={r['id']:r for r in read('short_by_entry.csv')};lin=read('linear.csv');by={(r['id'],int(r['ps'])):r for r in read('by_protein.csv')}
    results=[];dev=[]
    for n,task,roles in [(1,'primary',one),(2,'dual_delta',two)]:
        full=collate([r for r in stored if r['role'] in roles],NEW,'MP',roles,SHORT)
        delta=collate(allscores(task,NEW),NEW,'MP',roles,SHORT)
        for k in NEW:
            for t in '123':
                for m in 'MP':
                    curves=[]
                    for s in one:
                        if s[-1]!=t:continue
                        with np.load(R/f'primary/{k}_{s}_{m}.npz') as w:
                            assert np.array_equal(w['epochs'],1+w['validation'].argmin(0));curves.append(w['validation'].astype(float))
                    with np.load(R/f'dual_delta/{k}_{t}_{m}.npz') as w:assert np.array_equal(w['epochs'],1+np.mean(curves,0).argmin(0))
        for h in SHORT:
            maes={};mses={};ref={k:by[k,h] for k in NEW}
            for k in NEW:
                for m in 'MP':
                    orig=float(ref[k][m+'_A']) if n==1 else np.mean([r['mae'] for r in json.loads(Path(f'dual/{k}.json').read_text())['scores'] if r['model']==m and r['ps']==h])
                    dev.append(abs(orig-full[k,m,h][0])); assert dev[-1]<1e-6
                    maes[k,m]=orig;mses[k,m]=full[k,m,h][1];maes[k,m+'0'],mses[k,m+'0']=delta[k,m,h]
                maes[k,'A']=float(ref[k]['A_A']);maes[k,'Hold']=float(ref[k]['H_A'])
                if h==100:
                    subset=[r for r in lin if r['id']==k and int(r['ntrain'])==n]
                    for m in ('A','Diff','OLS'):
                        val=np.mean([float(r[f'test_{m}_mae']) for r in subset]);assert abs(val-float(legacy[k][m+str(n) if m!='A' else m]))<1e-8
                        maes[k,m]=val;mses[k,m]=np.mean([float(r[f'test_{m}_mse']) for r in subset])
            names=sorted(m for c,m in maes if c==NEW[0]);e={m:np.array([maes[k,m] for k in NEW]) for m in names}
            for m in names:
                for k in NEW:rows.append(dict(train=n,ps=h,id=k,model=m,mae=maes[k,m],mse=mses.get((k,m),'')))
                for base in ['A','Hold','M','P','M0']:
                    if base==m:continue
                    r=paired(e[m],e[base]);r['mse']=np.mean([mses[k,m] for k in NEW]) if (NEW[0],m) in mses else ''
                    results.append(dict(train=n,ps=h,model=m,reference=base,**r))
                    if h==100 and (base=='A' or (m,base) in [('P','M'),('M0','M'),('P0','P'),('P0','M0')]):
                        print(n,m,base,'MAE %.5f gain %+.2f [%.2f, %.2f] %s/24 MSE %s'%(r['error'],r['gain'],r['lo'],r['hi'],r['wins'],str(r['mse'])[:10]))
    print('Largest frozen full MAE difference by entry:',max(dev));write(T/'primary_by_entry.csv',rows);write(T/'primary_pairs.csv',results)

def extended(preview=False):
    d={};errs={};details=[];pairs=[];roles=list('123')
    for r in read('ns_by_entry.csv'):
        for m,v in r.items():
            if m not in ['regime','id','fold','ps'] and v:d[r['regime'],r['id'],int(r['ps']),m]=float(v)
    for r in read('matched_by_entry.csv'):
        if r['mode']!='mae':continue
        for m in ('M9','P9','Mix4','Equal','Mix','A'):
            key='transfer',r['id'],int(r['ps']),m;v=float(r[m]);assert abs(d.get(key,v)-v)<1e-8;d[key]=v
    def add(v,regime,suffix):
        for (k,m,h),(a,b) in v.items():
            index=regime,k,h,m+suffix;assert index not in d;d[index]=a;errs[index]=b
    for task,post in [('delta','0'),('fullL1','_L1'),('deltaL1','0_L1'),('nine','9')]:
        add(collate(allscores(task,PANEL),PANEL,'MP',roles,H),'local',post)
    for arm,m,suffix in [('L1','M','9_L1'),('L1','P','9_L1'),('raw501','M','_raw501'),('log','P','9_log')]:
        if preview and arm=='log':continue
        for q in range(4):
            stem=R/'scale'/f'{arm}_{m}_{q}';grid=read(str(stem)+'_grid.csv');assert len(grid)==6
            assert {r['fold'] for r in grid}=={str(q)} and {(float(r['lr']),int(r['epoch'])) for r in grid}==set(itertools.product([.001,.003],[3,6,12]))
            assert [r for r in grid if r['selected']=='1']==[min(grid,key=lambda r:float(r['mean']))]
            for r in grid:assert abs(np.mean([float(r[f'v{h}']) for h in H])-float(r['mean']))<1e-10
            add(collate(read(str(stem)+'_test.csv'),partitions(q)[2],[m],roles,H),'transfer',suffix)
    if not preview:
        add(collate(read(T/'lad_scores.csv'),PANEL,['Mix_L1'],roles,H),'transfer','')
        weights=read(T/'lad_weights.csv');assert len(weights)==12 and {(int(w['fold']),int(w['ps'])) for w in weights}==set(itertools.product(range(4),H))
        for w in weights:
            vec=[float(v) for k,v in w.items() if k.startswith('w')];assert len(vec)==9 and min(vec)>=0 and abs(sum(vec)-1)<1e-10 and float(w['mae_bound'])<3e-6
    for reg in ['local','transfer']:
        print(reg)
        for h in H:
            names=sorted(m for rr,k,hh,m in d if rr==reg and k==PANEL[0] and hh==h)
            maes={m:np.array([d[reg,k,h,m] for k in PANEL]) for m in names}
            for m in names:
                mse=[errs.get((reg,k,h,m),'') for k in PANEL]
                for i,k in enumerate(PANEL):details.append(dict(regime=reg,ps=h,id=k,group=Q[k],model=m,mae=maes[m][i],mse=mse[i]))
                for base in ['A','Mix','Hold','Long','M','P','M0','P0','M9','P9']+(['Equal']+([] if preview else ['Mix_L1']) if reg=='transfer' else []):
                    if base==m:continue
                    g=100*(1-maes[m]/maes[base]);g[np.abs(maes[m]-maes[base])<1e-10]=0;folds=[np.mean([v for k,v in zip(PANEL,g) if Q[k]==q]) for q in range(4)] if reg=='transfer' else ['']*4
                    rec=dict(regime=reg,ps=h,model=m,reference=base,n=32,mae=maes[m].mean(),ref_mae=maes[base].mean(),gain=g.mean(),wins=int((g>0).sum()),ties=int((g==0).sum()),median=np.median(g),mse=np.mean(mse) if mse[0]!='' else '',**{f'fold{q}':v for q,v in enumerate(folds)})
                    pairs.append(rec)
                    if base==('Mix' if ('9' in m or m=='M_raw501') else 'A'):
                        print('%4d %-11s %.5f %+.2f %2d'%(h,m,rec['mae'],rec['gain'],rec['wins']), ' '.join('%+.2f'%f for f in folds if f!=''))
    assert len(d)==len(details)
    if not preview:write(T/'ns_by_entry.csv',details);write(T/'ns_pairs.csv',pairs)
if __name__=='__main__':
    if '--preview' in sys.argv:extended(True)
    else:check_provenance();primary();extended()
