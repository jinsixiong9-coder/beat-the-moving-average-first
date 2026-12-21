"""New CPU training. Run `python train_revision.py transfer` and `python train_revision.py dual`."""
from util import *
from models import initials, BATCH
from audit import data
import torch,sys,os,platform
torch.set_num_threads(int(os.environ.get('NCPU',2)))
torch.use_deterministic_algorithms(True)

def tensor(a):return torch.tensor(a,dtype=torch.float32)
def save_model(net):return {k:v.detach().cpu().numpy().copy() for k,v in net.state_dict().items()}
def fit(x,y,k,seed,lr,points,period,total,valid=None):
    # One training schedule per initialization; record only requested checkpoints.
    m=initials(k,seed);opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,total,eta_min=lr*.05)
    rng=torch.Generator().manual_seed(seed);steps=0;records={}
    while steps<max(points)*period:
        for idx in torch.randperm(len(x),generator=rng).split(BATCH):
            opt.zero_grad(set_to_none=True);loss=(m(x[idx])-y[idx]).square().mean();loss.backward();opt.step();steps+=1
            if steps%period:continue
            sched.step();ep=steps//period
            if ep in points:
                records[ep]=(save_model(m),apply(m,valid) if valid is not None else None)
            if ep>=max(points):break
    assert set(records)==set(points)
    return records
@torch.inference_mode()
def apply(m,x):return torch.cat([m(b) for b in x.split(2048)]).numpy().astype('float64').reshape(-1,3,3)

def stack(w):return {k:np.stack([row[k] for row in w]) for k in w[0]}
def forward(kind,w,xt):
    est=[]
    for i,s in enumerate(SEEDS):
        m=initials(kind,s);m.load_state_dict({k:tensor(v[i]) for k,v in w.items()});est.append(apply(m,xt))
    return np.mean(est,0)

def env():return dict(torch=str(torch.__version__),numpy=np.__version__,python=platform.python_version(),machine=platform.machine(),device='CPU',threads=torch.get_num_threads(),plan=sha(Path('revision_protocol.md').read_bytes()),split=sha(Path('split.csv').read_bytes()),seeds=SEEDS)
def merged(keys):
    x,y=combine([tuple(map(flat,seq(k,10))) for k in keys]);return x,y,x[:,:11].sum(1)[:,None]/12

def transfer(q,remove=False):
    tr,va,te=partitions(q);x,y,av=merged(tr);u,v,bv=merged(va);mu,sg=scalepar(x);train=tensor((x-mu)/sg);valid=tensor((u-mu)/sg);target=tensor((y-av).reshape(len(x),9));period=(len(x)+BATCH-1)//BATCH
    assert (len(x),len(u),period)==(43200,21600,43)
    if remove:train[:,11]=0;valid[:,11]=0
    grid=[];selected={};preds=[];p=Path('invariant' if remove else 'transfer')
    for kind in ['M','P']:
        best=np.inf;selected_w=None
        for lr in (.001,.003):
            points=[3,6,12];all_runs=[fit(train,target,kind,s,lr,points,period,12,valid) for s in SEEDS]
            for ep in points:
                weights=stack([run[ep][0] for run in all_runs]);yh=np.mean([run[ep][1] for run in all_runs],0)+bv;err=mae(v,yh)
                info=dict(fold=q,model=kind,lr=lr,epoch=ep,val_mae=err.mean(),**{'v'+str(h):z for h,z in zip(H,err)});grid.append(info)
                if err.mean()<best:best=err.mean();selected_w=weights;selected[kind]=info
        np.savez_compressed(p/f'{q}_{kind}.npz',**selected_w,mu=mu,sg=sg)
        print('out-of-protein',q,kind,'selected on held-out validation',selected[kind],flush=True)
    # Only now access the test trajectories.
    for kind in ['M','P']:
        with np.load(p/f'{q}_{kind}.npz',allow_pickle=False) as f:w={k:v for k,v in f.items() if k not in ['mu','sg']}
        for code in te:
            x,y=seq(code);a=flat(x);ma=a[:,:11].sum(1)[:,None]/12;xt=tensor((a-mu)/sg)
            if remove:xt[:,11]=0
            yh=forward(kind,w,xt)+ma
            err=abs(y-yh.reshape(y.shape)).mean((1,3))
            for t0,e in enumerate(err):
                for h,d in zip(H,e):preds.append(dict(id=code,fold=q,test=t0+1,ps=h,model=kind,mae=d))
    dump(p/f'{q}.json',dict(train=tr,valid=va,test=te,selected=selected,grid=grid,scores=preds))

def dual(code):
    x,y,a=data(get(code));p=Path('dual');res=[];epochs={};
    with zipfile.ZipFile(which(code)) as z:
        for t in range(3):
            tr=[i for i in range(3) if i!=t];roles=[f'{a1+1}{b1+1}{t+1}' for a1,b1 in itertools.permutations(tr)];u=flat(x[tr]);v=flat(y[tr]);mu,sg=scalepar(u);train=tensor((u-mu)/sg);target=tensor(v.reshape(len(v),9));assert len(train)==19958
            for k in ['M','P']:
                vals=[]
                for f in roles:
                    assert set(f[:2])=={str(i+1) for i in tr}
                    with np.load(io.BytesIO(z.read(f'{code}/{f}_{k}.npz')),allow_pickle=False) as ar:vals.append(ar['validation'].astype('float64'))
                ep=np.mean(vals,0).argmin(0)+1;ws=stack([fit(train,target,k,s,.003,[int(e)],10,60)[e][0] for e,s in zip(ep,SEEDS)])
                epochs[str(t+1)+k]=ep.tolist();np.savez_compressed(p/f'{code}_{t+1}_{k}.npz',**ws,mu=mu,sg=sg,epochs=ep)
                yh=forward(k,ws,tensor((x[t]-mu)/sg));err=mae(y[t],yh)
                for h,d in zip([10,50,100],err):res.append(dict(id=code,test=t+1,ps=h,model=k,mae=d))
    dump(p/f'{code}.json',dict(epochs=epochs,scores=res))
    print('dual',code,'steps per model',round(np.mean(list(epochs.values()))*10,1),flush=True)
if __name__=='__main__':
    start=time.perf_counter();k=sys.argv[1];assert k in ('dual','transfer','invariant');p=Path(k);p.mkdir(exist_ok=True)
    print(env(),flush=True);items=PANEL if k=='dual' else list(range(4));args=sys.argv[2:];done=[]
    for item in items:
        if args and str(item) not in args:continue
        (dual(item) if k=='dual' else transfer(item,k=='invariant'));done.append(item);print('finished',item,'elapsed',round(time.perf_counter()-start,1),flush=True)
    dump(p/('runtime.json' if not args else 'partial_'+str(done[0])+'.json'),dict(**env(),jobs=done,seconds=time.perf_counter()-start))
