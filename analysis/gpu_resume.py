"""A100 or L4 continuation at the handover. Run inside the pack_resume.py bundle.
Use a dedicated working directory. Resume at saved ensemble boundaries. No API keys,
Drive mount, notebook state or network requests are required by the training code.
"""
from pathlib import Path
import sys,os,json,time,hashlib,zipfile,platform
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
ROOT=Path(__file__).resolve().parent;os.chdir(ROOT/'legacy');sys.path.insert(0,str(Path.cwd()))
import util as u
from functools import lru_cache
import torch, numpy as np
from models import initials, BATCH, batch_models
from audit import data,scale
from util import NEW, PANEL, SEEDS, scalepar, flat, partitions, long_data, combine, WIDTHS, H, write, read
from itertools import permutations
@lru_cache(None)
def get(k):return np.load(ROOT/f'signals/{k}.npy',allow_pickle=False)
u.get=get
RUN=ROOT/'runs';(RUN/'scale').mkdir(exist_ok=True,parents=True);(ROOT/'tables').mkdir(exist_ok=True)
prev={r['file'] for r in read(ROOT/'tables/handover_sha256.csv')}
short=(10,50,100)
def path(rel):return ROOT/rel
def gpu(v):return torch.as_tensor(v,device='cuda',dtype=torch.float32)
def snapshot(p,b):return {n:t.detach().cpu().numpy().copy() for n,t in {**p,**b}.items()}
def archive(p):
    with np.load(p,allow_pickle=False) as a:return dict(a)
@torch.no_grad()
def predict(k,w,x):
    out=[]
    for j,s in enumerate(SEEDS):
        net=initials(k,s).cuda();net.load_state_dict({n:gpu(w[n][j]) for n in net.state_dict()})
        out.append(torch.cat([net(v) for v in x.split(4096)]).cpu().numpy().astype(float))
    return np.mean(out,0).reshape(-1,3,3)
def score(rows,code,role,k,y,pred,hs=short):
    d=pred-y;assert np.isfinite(d).all() and d.shape==y.shape
    for h,m,e in zip(hs,np.abs(d).mean((0,2)),(d*d).mean((0,2))):
        rows.append(dict(id=code,role=role,model=k,ps=h,mae=m,mse=e))
def paths(k,x,y,lr,epochs,period,points,valid=None,log=False):
    # Three seeds in parallel; separate moments, equal to independent AdamW updates.
    fn,p,b=batch_models([k],'cuda');gens=[torch.Generator().manual_seed(s) for s in SEEDS]
    if log:
        pos=torch.tensor([11.,10.,9.]+[np.log2(w) for w in WIDTHS[:0:-1]],dtype=torch.float64)
        phase=pos[:,None]*10000.**(-torch.arange(8,dtype=torch.float64)/8)
        pe=torch.stack([phase.sin(),phase.cos()],-1).flatten(1)
        b['pe'].copy_(gpu((pe-pe.mean(0))*.5).expand(3,-1,-1))
    opt=torch.optim.AdamW(p.values(),lr=lr,weight_decay=.01,fused=True)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=lr*.05)
    steps=0;weights={};vals=[]
    while steps<max(points)*period:
        order=torch.stack([torch.randperm(len(x),generator=g) for g in gens]).cuda()
        for ii in order.split(BATCH,1):
            opt.zero_grad(set_to_none=True);diff=fn(p,b,x[ii])-y[ii]
            diff.square().mean((1,2)).sum().backward();opt.step();steps+=1
            if steps%period:continue
            sch.step();ep=steps//period
            if ep in points:
                weights[ep]=snapshot(p,b)
                if valid is not None:
                    vx,vy=valid
                    with torch.no_grad():
                        yp=torch.cat([fn(p,b,t.expand(3,-1,-1,-1)) for t in vx.split(4096)],1)
                        vals.append((yp-vy).abs().view(3,2,9979,9).mean((2,3)).T.cpu().numpy())
            if ep>=max(points):break
    return weights,np.array(vals)
def choose(ws,ep):return {n:np.stack([ws[e][n][j] for j,e in enumerate(ep)]) for n in ws[ep[0]]}
def one(code):
    out=RUN/'primary';out.mkdir(exist_ok=True);x,y,_=data(get(code));rows=[]
    for a in range(3):
        others=[i for i in range(3) if i!=a];xx=gpu(scale(x,a));xx[:,:,11]=0;yy=gpu(y.reshape(3,9979,9))
        for k in 'MP':
            roles=[f'{a+1}{v+1}{t+1}' for v,t in permutations(others)]
            files=[out/f'{code}_{role}_{k}.npz' for role in roles]
            assert files[0].exists()==files[1].exists()
            if not files[0].exists():
                ws,vals=paths(k,xx[a],yy[a],.003,60,10,range(1,61),(xx[others].flatten(0,1),yy[others].flatten(0,1)))
                assert vals.shape==(60,2,3) and np.isfinite(vals).all()
                for j,f in enumerate(files):
                    ep=vals[:,j].argmin(0)+1
                    np.savez_compressed(f,**choose(ws,ep),validation=vals[:,j],epochs=ep)
            for f,role in zip(files,roles):
                t=int(role[-1])-1;score(rows,code,role,k,y[t],predict(k,archive(f),xx[t]))
    write(out/f'{code}.csv',rows)
def dual(code):
    out=RUN/'dual_delta';out.mkdir(exist_ok=True);x,y,_=data(get(code));rows=[]
    for t in range(3):
        tr=[i for i in range(3) if i!=t];mu,sg=scalepar(flat(x[tr]));xx=gpu((x-mu)/sg);xx[:,:,11]=0
        for k in 'MP':
            f=out/f'{code}_{t+1}_{k}.npz';v=[]
            for a,b in permutations(tr):v.append(archive(RUN/f'primary/{code}_{a+1}{b+1}{t+1}_{k}.npz')['validation'].astype(float))
            ep=np.mean(v,0).argmin(0)+1
            if not f.exists():
                ws,_=paths(k,xx[tr].flatten(0,1),gpu(y[tr].reshape(19958,9)),.003,60,10,ep)
                np.savez_compressed(f,**choose(ws,ep),epochs=ep,mu=mu,sg=sg)
            w=archive(f);assert np.array_equal(ep,w['epochs'])
            score(rows,code,t+1,k,y[t],predict(k,w,xx[t]))
    write(out/f'{code}.csv',rows)
def final_log(q=3):
    tr,va,te=partitions(q);k='P';out=RUN/'scale';f=out/f'log_P_{q}'
    def collect(group):return combine([tuple(flat(z) for z in long_data(code,10)[1:]) for code in group])
    y,s=collect(tr);v,b=collect(va);assert len(s)==43200 and len(b)==21600
    feat=lambda z:z[:,:,1:][:,:,::-1].transpose(0,2,1)
    mu=feat(s).mean((0,1));sg=feat(s).std((0,1))
    def encode(z):
        u=np.zeros((len(z),12,3));u[:,3:11]=(feat(z)-mu)/sg;return gpu(u)
    x=encode(s);valid=encode(b);target=gpu((y-s[:,None,:,3]).reshape(len(y),9));grid=[];best=np.inf
    if not f.with_suffix('.npz').exists():
        for lr in (.001,.003):
            ws,_=paths(k,x,target,lr,12,43,[3,6,12],log=True)
            for ep,w in ws.items():
                err=np.abs(v-(predict(k,w,valid)+b[:,None,:,3])).mean((0,2));assert np.isfinite(err).all()
                grid.append(dict(fold=q,arm='log',kind=k,lr=lr,epoch=ep,mean=err.mean(),v100=err[0],v1000=err[1],v5000=err[2]))
                if err.mean()<best:best=err.mean();weights=w;sel=len(grid)-1
        for i,r in enumerate(grid):r['selected']=int(i==sel)
        write(str(f)+'_grid.csv',grid);np.savez_compressed(f.with_suffix('.npz'),**weights,mu=mu,sg=sg)
    w=archive(f.with_suffix('.npz'));rows=[]
    for code in te:
        _,y,s=long_data(code);u=flat(s);hat=(predict(k,w,encode(u))+u[:,None,:,3]).reshape(y.shape)
        for t in range(3):score(rows,code,t+1,k,y[t],hat[t],H)
    write(str(f)+'_test.csv',rows)
def frozen():
    # Test MSE from unmodified, previously selected full-input models. No optimizer.
    rows=[]
    for code in NEW:
        x,y,_=data(get(code))
        for a,b,t in permutations(range(3)):
            role=f'{a+1}{b+1}{t+1}';xx=gpu(scale(x,a)[t])
            for k in 'MP':score(rows,code,role,k,y[t],predict(k,archive(ROOT/f'frozen/one/{code}/{role}_{k}.npz'),xx))
        for t in range(3):
            for k in 'MP':
                w=archive(ROOT/f'frozen/two/{code}_{t+1}_{k}.npz')
                score(rows,code,t+1,k,y[t],predict(k,w,gpu((x[t]-w['mu'])/w['sg'])))
    assert len(rows)==1296;write(ROOT/'tables/frozen_full_scores.csv',rows)

def export(start):
    new=sorted([p for p in RUN.glob('*/*') if p.relative_to(ROOT).as_posix() not in prev]);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    logs={p.relative_to(ROOT).as_posix():sha(p) for p in new}
    env=dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__),numpy=np.__version__,python=platform.python_version(),cuda=str(torch.version.cuda),tf32=False,seconds=round(time.time()-start,2),files=logs)
    meta=ROOT/'tables/gpu.json';meta.write_text(json.dumps(env,indent=2));dest=ROOT/'completion_GPU.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for p in new+[meta,ROOT/'tables/frozen_full_scores.csv']:
            if p.exists():z.write(p,p.relative_to(ROOT).as_posix())
    print('export',len(new),dest,sha(dest),flush=True)
if __name__=='__main__':
    start=time.time();print(torch.__version__,torch.cuda.get_device_name(),flush=True);assert any(g in torch.cuda.get_device_name() for g in ("A100","L4"))
    torch.backends.cuda.matmul.allow_tf32=False;torch.use_deterministic_algorithms(True);torch.set_num_threads(2)
    try:
        for task,func in [('primary',one),('dual_delta',dual)]:
            for code in NEW:
                rel=f'runs/{task}/{code}.csv'
                if rel in prev or path(rel).exists():continue
                func(code);print(task,code,round(time.time()-start,1),flush=True)
        if not (RUN/'scale/log_P_3_test.csv').exists():final_log();print('log_P_3 complete',flush=True)
        if not path('tables/frozen_full_scores.csv').exists():frozen();print('frozen scores complete',flush=True)
    finally:export(start)
