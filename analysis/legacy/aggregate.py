from util import *
from collections import defaultdict
from itertools import chain

def rows(path):return json.loads(Path(path).read_text())
def series(R,field):return np.array([float(r[field]) for r in R])
def byid(R,keys,field):
    return np.array([series([r for r in R if r['id']==k],field).mean() for k in keys])
def read_group(file,keys):return [r for r in read(file) if r['id'] in keys]

def original(panel,keys):
    lin=read_group('linear.csv',keys);batches=read_group('batches.csv',keys);nn=read_group('neural_gap.csv',keys);part=read_group('split_demo.csv',keys)
    sums={};raw={r['id']:r for r in read('by_protein.csv') if r['ps']=='100'}
    cols={m:np.array([float(raw[k][m+'_A']) for k in keys]) for m in 'HAMPUL'}
    for j in [1,2]:
        R=[r for r in lin if int(r['ntrain'])==j];sm={f:byid(R,keys,f) for f in R[0] if f not in ['id','train','ntrain','test']};shift=sm['rms_shift'];sums['linear'+str(j)]={f:v.mean() for f,v in sm.items()}
        for mod in ('OLS','Diff'):
            g=gain(sm['test_'+mod+'_mae'],sm['test_A_mae']);sums['linear'+str(j)][mod+'_rho_excess_shift']=spr(shift,-g);sums['linear'+str(j)][mod+'_r_excess_shift']=corr(shift,-g);sums['linear'+str(j)][mod+'_mean_worse_mse']=int((sm['test_'+mod+'_mse']>sm['test_A_mse']).sum());cols[mod+str(j)]=sm['test_'+mod+'_mae']
    assert np.allclose(cols['L'],cols['OLS1'])
    for mod in ['M','P']:
        R=[r for r in nn if r['model']==mod];sums['nn'+mod]={f:series(R,f).mean() for f in R[0] if f not in ['id','fold','model']};assert np.allclose(cols[mod],byid(R,keys,'test_mae'),atol=1e-6)
        R=[r for k in keys for r in rows(f'dual/{k}.json')['scores'] if r['ps']==100 and r['model']==mod];cols[mod+'2']=byid(R,keys,'mae')
    for f in ('Mean12','random','past','other','target_in_train_history'):sums['demo_'+f]=series(part,f).mean()
    for f in ('past','other'):sums['demo_random_vs_'+f]=paired(byid(part,keys,'random'),byid(part,keys,f))
    for w in (50,200,500):
        R=[r for r in batches if int(r['block'])==w];sums['block'+str(w)]={f:np.percentile(series(R,f),[25,50,75]) for f in ['n','lag1','iid_se','block_se','ratio','variance_equiv_n']}
    sums['paired']={a+'_'+b:paired(cols[a],cols[b]) for a,b in [('M','H'),('M','A'),('P','M'),('P','A'),('M2','A'),('P2','A'),('P2','M2'),('M2','M'),('P2','P'),('OLS1','A'),('OLS2','A'),('Diff1','A'),('Diff2','A')]}
    return sums,[dict(id=k,**{m:v[i] for m,v in cols.items()}) for i,k in enumerate(keys)]

def extended():
    entries=defaultdict(dict);grid=[];checks=set()
    def push(r,regime,suffix=''):
        code=r['id'];t=int(r['test']);h=int(r['ps']);name=r['model']+suffix;idx=(regime,code,t,h);assert name not in entries[idx];entries[idx][name]=float(r['mae'])
    for r in read('classic_scores.csv'):push(r,r['regime'])
    for k in PANEL:
        for r in rows(f'local/{k}.json')['scores']:push(r,'local')
    for folder,s in [('transfer',''),('invariant','0')]:
        for q in range(4):
            rec=rows(f'{folder}/{q}.json');assert partitions(q)==(rec['train'],rec['valid'],rec['test'])
            for r in rec['scores']:assert Q[r['id']]==q;push(r,'transfer',s)
            for r in rec['grid']:grid.append(dict(setting=folder,**r,selected=int(r==rec['selected'][r['model']])))
    write('selection.csv',grid);assert len(entries)==32*2*3*3;out=[];bulk=[];summ=[]
    for regime in ('transfer','local'):
        for h in H:
            names=list(entries[regime,PANEL[0],1,h].keys());assert len(names)==(11 if regime=='transfer' else 12)
            data={}
            for k in PANEL:
                tmp=[entries[regime,k,t,h] for t in [1,2,3]];assert all(set(u)==set(names) for u in tmp)
                rec={m:np.mean([u[m] for u in tmp]) for m in names};data[k]=rec;out.append(dict(regime=regime,id=k,fold=Q[k],ps=h,**rec))
                for t,r in enumerate(tmp):bulk.append(dict(regime=regime,id=k,test=t+1,ps=h,**r))
            cols={m:np.array([data[k][m] for k in PANEL]) for m in names}
            for base in ['A','Hold','Short','Long','Mix','M','DVAR']:
                for m in names:
                    result=paired(cols[m],cols[base],PANEL);summ.append(dict(regime=regime,ps=h,model=m,reference=base,**result))
    for a in out+bulk:
        for m in ['OU','EDMD','MSM','M0','P0']:a.setdefault(m,'')
    write('ns_by_entry.csv',out);write('ns_by_replica.csv',bulk);write('ns_pairs.csv',summ)

if __name__=='__main__':
    obs={}
    for l,ks in [('new',NEW),('old',OLD),('all',PANEL)]:obs[l],tmp=original(l,ks)
    write('short_by_entry.csv',tmp);dump('summary_100ps.json',obs);extended()
    for l,diag in obs.items():
        if l=='old':continue
        print('\n',l)
        for id1,d in diag.items():
            if id1=='paired':
                for n,p in d.items():print(n,*[round(float(p[f]),5) for f in ['error','base','gain','lo','hi','wins']]);
            else:print(id1,d if not isinstance(d,dict) else {k:np.round(v,5).tolist() for k,v in d.items()})
    rr=read('ns_pairs.csv');
    for l in ('transfer','local'):
        for h in H:
            print('\n',l,h,'error, gain %, interval, wins, 4 fold gains')
            for r in rr:
                if r['regime']==l and r['ps']==str(h) and r['reference']=='A':print(f"{r['model']:7} {float(r['error']):.5f}",*(round(float(r[f]),3) for f in ['gain','lo','hi','wins','fold0','fold1','fold2','fold3']))
