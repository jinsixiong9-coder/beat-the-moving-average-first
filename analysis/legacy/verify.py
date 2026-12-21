"""No torch: independently reconstruct all selected revision forecasts and the main smoother comparison."""
from util import *
from audit import predict,data,signature
from concurrent.futures import ProcessPoolExecutor
import os

def load(f):return json.loads(Path(f).read_text())
def arrays(f):
    with np.load(f,allow_pickle=False) as a:return {k:v.astype('float64') for k,v in a.items()}
def run(w,k,x):
    result=[]
    for i in range(3):
        mod={n:t[i] for n,t in w.items() if n not in ('mu','sg','epochs')};assert sum(arr.size for n,arr in mod.items() if n!='pe')==(5351 if k=='M' else 5355)
        f=np.concatenate([predict(mod,k,chunk) for chunk in np.array_split(x,10)]);result.append(f)
    return np.mean(result,0).reshape(len(x),3,3)
def error(score,ref):
    gap=float(np.max(abs(score-np.asarray(ref))));assert gap<1.e-6,(gap,score,ref);return gap

def independent(k,stride=1,scales=False):
    d=get(k);current=d[:,500:9500:stride];target=np.stack([d[:,500+h:9500+h:stride] for h in [10,100,500]],2)
    if scales:
        # Sums from the present back to the past, independent of the forward cumulative sum used at training.
        origin=np.arange(500,9500,stride);z=np.zeros_like(current);vals=[]
        for i in range(501):
            z+=d[:,origin-i]
            if i+1 in WIDTHS:vals.append(z/(i+1))
        return np.stack(vals,axis=2),target
    hist=np.lib.stride_tricks.sliding_window_view(d,12,axis=1)[:,489:9489:stride].transpose(0,1,3,2).copy();assert np.array_equal(hist[:,:,11],current)
    av=hist.mean(2);hist[:,:,:11]-=current[:,:,None];return hist,target,av

def retrained(k):
    d=get(k);summary={}
    for folder in ('dual','local'):
        rec=load(f'{folder}/{k}.json');gaps=[];logs=[]
        if folder=='dual':x,y,av=data(d);hs=[10,50,100]
        else:x,y,av=independent(k);hs=H
        for t in range(3):
            others=[i for i in range(3) if i!=t];u=np.vstack([x[j] for j in others]);a=u[:,:11].reshape(-1,3);b=u[:,11];mu=np.vstack([a.mean(0)]*11+[b.mean(0)]);sg=np.vstack([a.std(0)]*11+[b.std(0)])
            for net in 'MP':
                w=arrays(f'{folder}/{k}_{t+1}_{net}.npz');assert np.allclose(mu,w['mu']) and np.allclose(sg,w['sg'])
                if folder=='dual':
                    with zipfile.ZipFile(which(k)) as z:
                        vals=[]
                        for i,j in itertools.permutations(others):
                            with np.load(io.BytesIO(z.read(f'{k}/{i+1}{j+1}{t+1}_{net}.npz'))) as fw:vals.append(fw['validation'].astype(float))
                        assert np.array_equal(w['epochs'],np.argmin(vals[0]+vals[1],axis=0)+1)
                pred=run(w,net,(x[t]-mu)/sg)+(av[t,:,None] if folder=='local' else 0.)
                ref=[r['mae'] for r in rec['scores'] if r['test']==t+1 and r['model']==net];assert len(ref)==3
                gaps.append(error(abs(y[t]-pred).mean((0,2)),ref))
        summary[folder]=max(gaps)
    return summary

def generalize(q):
    tr,va,te=partitions(q);summary={};ns=[r for r in read('ns_by_replica.csv') if r['regime']=='transfer'];mc=load(f'matched/{q}.json');classic=[r for r in read('smoothers.csv') if r['regime']=='transfer' and int(r['fold'])==q];ws=np.array([[float(r['w'+str(w)]) for w in WIDTHS] for r in classic]);assert np.max(abs(ws-np.array(mc['long_weights']).T))<1e-9
    # Independent equality constrained KKT checks. Sum/positivity and zero first-order feasible improvements for all vertices.
    xtr,ytr=combine([tuple(map(flat,independent(k,10,True))) for k in tr]);gx=xtr-xtr[:,0:1];gy=ytr-xtr[:,0:1];recons=0.
    for n,wt in [(4,np.array(mc['short_weights']).T),(9,ws)]:
        assert wt.min()>-1e-9 and np.max(abs(wt.sum(1)-1))<1e-8
        pred=wt@gx[:,:n];grad=np.einsum('bhd,bnd->hn',pred-gy,gx[:,:n])/(len(pred)*3)
        assert np.max((grad*wt).sum(1)-grad.min(1))<5.e-6
    tx=np.vstack([flat(independent(k,10)[0]) for k in tr]);a=tx[:,:11].reshape(-1,3);b=tx[:,11];mu0=np.vstack([a.mean(0)]*11+[b.mean(0)]);sg0=np.vstack([a.std(0)]*11+[b.std(0)])
    for folder in ('transfer','invariant','matched'):
        rec=load(f'{folder}/{q}.json');assert partitions(q)==(rec['train'],rec['valid'],rec['test']);gaps=[]
        if folder=='matched':mu=gx[:,1:].mean((0,1));sg=gx[:,1:].std((0,1))
        else:mu=mu0;sg=sg0
        for net in 'MP':
            w=arrays(f'{folder}/{q}_{net}.npz');error(mu,w['mu']);error(sg,w['sg']);sel=rec['selected'][net];assert sel==min([r for r in rec['grid'] if r['model']==net],key=lambda r:r['val_mae'])
            vy=[]
            for code in va+te:
                test=code in te;step=1 if test else 10
                if folder=='matched':
                    scales,y=independent(code,step,True);av=scales[:,:,3];xx=scales[:,:,1:][:,:,::-1]-scales[:,:,0:1];x=np.zeros((*xx.shape[:2],12,3));x[:,:,3:11]=(xx-mu)/sg
                    if test and net=='M':
                        for t in range(3):
                            b0=next(r for r in ns if r['id']==code and int(r['test'])==t+1 and int(r['ps'])==1000)
                            for name,pred in [('Mix',ws@scales[t]),('Equal',scales[t].mean(1,keepdims=True)),('A',av[t,:,None]),('Mix4',np.array(rec['short_weights']).T@scales[t,:,:4])]:
                                rr=[r for r in rec['scores'] if r['id']==code and r['test']==t+1 and r['model']==name];ab=abs(pred-y[t]);recons=max(recons,error(ab.mean((0,2)),[r['mae'] for r in rr]),error(ab[::1001].mean((0,2)),[r['sparse_mae'] for r in rr]))
                            assert abs(float(b0['Mix'])-abs((ws@scales[t])[:,1]-y[t,:,1]).mean())<1.e-9
                else:
                    x,y,av=independent(code,step);x=(x-mu)/sg
                    if folder=='invariant':x[:,:,11]=0
                pred=run(w,net,flat(x)).reshape(y.shape)+av[:,:,None];ab=abs(pred-y)
                if not test:vy.append(ab.mean((0,1,3)));continue
                for t in range(3):
                    mod=net+('9' if folder=='matched' else '');rr=[r for r in rec['scores'] if r['id']==code and r['test']==t+1 and r['model']==mod];assert len(rr)==3
                    gaps.append(error(ab[t].mean((0,2)),[r['mae'] for r in rr]))
                    if folder=='matched':gaps.append(error(ab[t,::1001].mean((0,2)),[r['sparse_mae'] for r in rr]))
            gaps.append(error(np.mean(vy,axis=0),[sel['v'+str(h)] for h in H]))
        summary[folder]=max(gaps)
    summary['mixture']=recons;return summary

if __name__=='__main__':
    t0=time.perf_counter();prior=load('audit.json');assert prior['status']=='pass'
    for cohort in ('old','new'):
        assert sha(ARCHIVES[cohort].read_bytes())==prior['sha256'][cohort]
        for k,rec in loadlog(cohort)['entries'].items():assert signature(get(k))==rec['distance_hash']
    with ProcessPoolExecutor(max_workers=int(os.getenv('NJOBS',4))) as pool:
        local={};folds={}
        for k,r in zip(PANEL,pool.map(retrained,PANEL)):local[k]=r;print(k,r,round(time.perf_counter()-t0,1),flush=True)
        for k,r in enumerate(pool.map(generalize,range(4))):folds[k]=r;print(k,r,round(time.perf_counter()-t0,1),flush=True)
    rv=dict(status='pass',prior_sha256=prior['sha256'],n_selected=(32*3*2*2+4*2*3)*3,n_test_scores=(32*3*2*2+32*3*2*3)*3,local=local,byfold=folds,max_gap=max([max(z.values()) for z in [*local.values(),*folds.values()]]),seconds=time.perf_counter()-t0)
    dump('verified.json',rv);print('pass',rv['n_selected'],rv['max_gap'])
