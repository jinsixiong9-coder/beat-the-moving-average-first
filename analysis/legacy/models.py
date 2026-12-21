#@title ATLAS | 2. Paired temporal Transformers and parameter-matched MLP
import torch, json, platform, itertools, io, time, hashlib, zipfile
from datetime import datetime, timezone
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, stack_module_state
import numpy as np
from pathlib import Path
SEEDS=(11,29,47)
N_EPOCHS=60
BATCH=1024

def make_windows(d):
    t=np.arange(11,len(d)-10)
    hist=d[t[:,None]+np.arange(-11,0)]-d[t,None]
    y=(d[t[:,None]+np.array([1,5,10])]-d[t,None]).reshape(len(t),9)
    return np.concatenate([hist,d[t,None]],1), y, np.tile(hist.sum(1)/12,(1,3))

def normalize(x,train):
    h=x[train,:,:11].reshape(-1,3);c=x[train,:,11]
    mean=np.vstack([np.tile(h.mean(0),(11,1)),c.mean(0)])
    std=np.vstack([np.tile(h.std(0),(11,1)),c.std(0)])
    assert std.min()>0
    return (x-mean)/std

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(36,46),nn.SiLU(),nn.Linear(46,65),nn.SiLU(),nn.Linear(65,9))
    def forward(self,x):
        return self.layers(torch.cat((x[:,11],x[:,:11].flatten(1)),1))

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1=nn.LayerNorm(16);self.qkv=nn.Linear(16,48);self.o=nn.Linear(16,16)
        self.n2=nn.LayerNorm(16);self.ff=nn.Sequential(nn.Linear(16,41),nn.SiLU(),nn.Linear(41,16))
    def forward(self,x,last=False):
        b=x.shape[0]
        q,k,v=self.qkv(self.n1(x)).reshape(b,12,3,2,8).permute(2,0,3,1,4).unbind(0)
        # The final layer only needs the current query. All keys/values remain visible.
        if last:q=q[:,:,-1:];x=x[:,-1:]
        logits=(q@k.transpose(-2,-1))*(8**-0.5)
        a=(logits.softmax(-1)@v).transpose(1,2).reshape(b,-1,16)
        z=x+self.o(a)
        return z+self.ff(self.n2(z))

class Temporal(nn.Module):
    def __init__(self,ordered):
        super().__init__()
        self.history=nn.Linear(3,16);self.current=nn.Linear(3,16)
        self.b1=Block();self.b2=Block();self.norm=nn.LayerNorm(16);self.head=nn.Linear(16,9)
        phase=torch.arange(11,0,-1,dtype=torch.float64)[:,None]*10000.**(-torch.arange(8,dtype=torch.float64)/8)
        pe=torch.stack((phase.sin(),phase.cos()),-1).flatten(1)
        self.register_buffer('pe',((pe-pe.mean(0))*(0.5 if ordered else 0.)).float())
    def forward(self,x):
        z=torch.cat([self.history(x[:,:11])+self.pe,self.current(x[:,11:])],1)
        return self.head(self.norm(self.b2(self.b1(z),True)[:,0]))

def initials(kind,seed):
    torch.manual_seed(seed)
    mod=MLP() if kind=='M' else Temporal(kind=='P')
    assert sum(p.numel() for p in mod.parameters())==(5351 if kind=='M' else 5355)
    return mod

def batch_models(kinds,device):
    mods=[initials(k,s).to(device) for k in kinds for s in SEEDS]
    p,b=stack_module_state(mods)
    if len(kinds)==2:assert all(torch.equal(v[:3],v[3:]) for v in p.values())
    template=mods[0]
    fn=torch.vmap(lambda params,buf,x:functional_call(template,(params,buf),(x,)))
    return fn,p,b

def metrics(p,y):
    return np.abs(p-y).reshape(-1,3,3).mean((0,2))

def fit_group(X,Y,raw_y,idx,a,kinds,device,epochs):
    fn,p,b=batch_models(kinds,device);q=len(kinds)*3
    optim=torch.optim.AdamW(p.values(),lr=.003,weight_decay=.01,fused=(device=='cuda'))
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optim,epochs,eta_min=.00015)
    n=X.shape[1];others=[i for i in range(3) if i!=a]
    vx=X[others].reshape(2*n,12,3).expand(q,-1,-1,-1);vy=Y[others]
    val=[];record={name:torch.empty((epochs,)+tuple(w.shape),device=device) for name,w in p.items()}
    for ep in range(epochs):
        for ii in idx[ep].split(BATCH,1):
            rows=ii if len(kinds)==1 else torch.cat((ii,ii),dim=0)
            z=fn(p,b,X[a][rows]);loss=(z-Y[a][rows]).square().mean((1,2)).sum()
            optim.zero_grad(set_to_none=True);loss.backward();optim.step()
        sched.step()
        with torch.no_grad():
            pred=fn(p,b,vx).reshape(q,2,n,9)
            val.append((pred-vy).abs().mean((2,3)))
            for name,w in p.items():record[name][ep].copy_(w)
    vals=torch.stack(val);assert torch.isfinite(vals).all().item()
    rows=[]
    with torch.no_grad():
        for j,valid in enumerate(others):
            test=others[1-j];assert len({a,valid,test})==3
            role=str(a+1)+str(valid+1)+str(test+1)
            best=vals[:,:,j].argmin(0)
            sel={name:t[best,torch.arange(q,device=device)] for name,t in record.items()}
            tx=X[test];flipped=torch.cat([tx[:,:11].flip(1),tx[:,11:]],1)
            inputs=torch.cat([tx,flipped],0).expand(q,-1,-1,-1)
            out=fn(sel,b,inputs).reshape(len(kinds),3,2,n,9).cpu().numpy().astype('float64')
            assert np.isfinite(out).all()
            for g,k in enumerate(kinds):
                lim=slice(3*g,3*g+3)
                weights={key:w[lim].cpu().numpy() for key,w in sel.items()}
                if b:weights.update({key:w[lim].cpu().numpy() for key,w in b.items()})
                pr,rev=out[g].mean(0);target=raw_y[test]
                scores=dict(mae=metrics(pr,target).tolist(),reverse=metrics(rev,target).tolist(),
                            change=metrics(pr,rev).tolist(),peak_change=float(np.abs(pr-rev).max()),
                            seed_mae=[metrics(u[0],target).tolist() for u in out[g]],
                            epochs=(best[lim]+1).tolist())
                weights['validation']=vals[:,lim,j].cpu().numpy()
                rows.append((role,k,weights,scores))
    return rows

def fit_system(D,code,device='cuda',epochs=N_EPOCHS,train_roles=(0,1,2)):
    started=time.perf_counter();payload={};x,y,avg=map(np.stack,zip(*[make_windows(d) for d in D]))
    scores={};Y=torch.tensor(y,dtype=torch.float32,device=device);ng=len(y[0]);order=[]
    for seed in SEEDS:
        rng=torch.Generator().manual_seed(seed)
        order.append(torch.stack([torch.randperm(ng,generator=rng) for ep in range(epochs)]))
    idx=torch.stack(order,1).to(device)
    for a in train_roles:
        X=torch.tensor(normalize(x,a),dtype=torch.float32,device=device)
        for kinds in [('M',),('U','P')]:
            for role,k,weights,s in fit_group(X,Y,y,idx,a,kinds,device,epochs):
                buf=io.BytesIO();np.savez(buf,**weights);payload[code+'/'+role+'_'+k+'.npz']=buf.getvalue()
                test=int(role[2])-1
                scores.setdefault(role,{'A':{'mae':metrics(avg[test],y[test]).tolist()}})[k]=s
        print(code,'training replica',a+1,'done in %.1f s'%(time.perf_counter()-started),flush=True)
    return payload,dict(scores=scores,seconds=time.perf_counter()-started,windows=ng)
