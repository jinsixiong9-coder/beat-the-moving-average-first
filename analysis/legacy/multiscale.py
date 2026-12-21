"""Post-hoc equal-history controls, not additional independent confirmation."""
from train_revision import *
from classic import blend
p=Path('matched');p.mkdir(exist_ok=True)
def feats(s):
    assert s.shape[1:]==(3,9) and np.max(abs(s[:,:,0]))<1.e-10
    return s[:,:,::-1].transpose(0,2,1)
def encode(z,mu,sg):
    x=np.zeros((len(z),12,3));x[:,3:11]=(feats(z)[:,:-1]-mu)/sg;return tensor(x)
def choose(q):
    tr,va,te=partitions(q);training=lambda ks:combine([tuple(map(flat,long_data(k,10)[1:])) for k in ks]);y,s=training(tr);v,b=training(va);fe=feats(s)[:,:-1];mu=fe.mean((0,1));sg=fe.std((0,1));train=encode(s,mu,sg);valid=encode(b,mu,sg);target=tensor((y-s[:,None,:,3]).reshape(len(y),9));period=(len(y)+BATCH-1)//BATCH
    assert (len(train),len(valid),period)==(43200,21600,43);grid=[];selected={};weights={};preds=[]
    sw=blend(y,s[:,:,:4]);lw=blend(y,s)
    for kind in ['M','P']:
        best=np.inf
        for lr in (.001,.003):
            points=[3,6,12];all_runs=[fit(train,target,kind,seed,lr,points,period,12,valid) for seed in SEEDS]
            for ep in points:
                w=stack([run[ep][0] for run in all_runs]);yh=np.mean([run[ep][1] for run in all_runs],0)+b[:,None,:,3];err=mae(v,yh)
                info=dict(fold=q,model=kind,lr=lr,epoch=ep,val_mae=err.mean(),**{'v'+str(h):z for h,z in zip(H,err)});grid.append(info)
                if err.mean()<best:best=err.mean();weights[kind]=w;selected[kind]=info
        np.savez_compressed(p/f'{q}_{kind}.npz',**weights[kind],mu=mu,sg=sg)
    for code in te:
        _,a,s=long_data(code);u=flat(s);xt=encode(u,mu,sg);base=u[:,None,:,3]
        for k,yh in [('M9',forward('M',weights['M'],xt)+base),('P9',forward('P',weights['P'],xt)+base),('Equal',u.mean(-1)[:,None,:]),('Mix4',(u[:,:,:4]@sw).transpose(0,2,1)),('Mix',(u@lw).transpose(0,2,1)),('A',base)]:
            e=abs(a-yh.reshape(3,9000,-1,3));assert e[:,::1001].shape==(3,9,3,3)
            for j in range(3):
                for i,h in enumerate(H):preds.append(dict(id=code,fold=q,test=j+1,ps=h,model=k,mae=e[j,:,i].mean(),sparse_mae=e[j,::1001,i].mean()))
    dump(p/f'{q}.json',dict(train=tr,valid=va,test=te,selected=selected,grid=grid,short_weights=sw,long_weights=lw,scores=preds))
def stats():
    rs=[];pairs=[];grid=[];original={(r['id'],int(r['ps'])):r for r in read('ns_by_entry.csv') if r['regime']=='transfer'}
    for q in range(4):
        rec=json.loads((p/f'{q}.json').read_text());assert partitions(q)==(rec['train'],rec['valid'],rec['test']);grid.extend([dict(**r,selected=int(rec['selected'][r['model']]==r)) for r in rec['grid']]);rs+=rec['scores']
    write('matched_selection.csv',grid);write('matched_replica.csv',rs);summary=[]
    for name in ['mae','sparse_mae']:
        for h in H:
            R=[r for r in rs if r['ps']==h];cols={m:np.array([np.mean([r[name] for r in R if r['id']==k and r['model']==m]) for k in PANEL]) for m in ('A','Mix4','Equal','Mix','M9','P9')}
            if name=='mae':
                for m in ('A','Mix'):assert np.allclose(cols[m],[float(original[k,h][m]) for k in PANEL],atol=1e-9,rtol=0)
            for i,k in enumerate(PANEL):summary.append(dict(mode=name,ps=h,id=k,**{m:y[i] for m,y in cols.items()}))
            for base in ['A','Equal','Mix','Mix4','M9']:
                for m,v in cols.items():pairs.append(dict(mode=name,ps=h,model=m,reference=base,**paired(v,cols[base],PANEL)))
    write('matched_by_entry.csv',summary);write('matched_pairs.csv',pairs)
    for r in pairs:
        if (r['reference']=='A' and r['mode']=='mae') or (r['reference'] in ['Equal','Mix4'] and r['model']=='Mix') or (r['reference']=='Mix' and r['model'] in ('M9','P9') and r['mode']=='mae'):
            print(r['mode'],r['ps'],r['model'],r['reference'],*[round(float(r[f]),5) for f in ['error','gain','lo','hi','wins','fold0','fold1','fold2','fold3']])
if __name__=='__main__':
    if '--summary' not in sys.argv:
        t0=time.perf_counter()
        for q in range(4):choose(q);print('fold',q,'elapsed',round(time.perf_counter()-t0,1),flush=True)
        dump(p/'runtime.json',dict(**env(),jobs=list(range(4)),seconds=time.perf_counter()-t0))
    stats()
