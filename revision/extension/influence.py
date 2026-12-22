"""Secondary, post-result sensitivity. One deletion for EVERY training chain.
Refit joint MLP (entire original grid) plus W1 and W2 at 1 ns. No edits to the original models.
"""
from experiment import R, out, sha, stamp, env, save, writecsv, read, load, features, dev, stdx, network, neural, simplex, units, W, H
from pathlib import Path
import time, csv, json
import torch
import numpy as np
ROOT=Path('influence'); ROOT.mkdir(exist_ok=True)
P=out/'f0';roles=read(P/'roles.json');train,val,test=[roles[n] for n in ('train','val','test')]
assert len(train)==19 and len(val)==6 and len(test)==12
assert sha((P/'scores.csv').read_bytes())==read(P/'sealed.json')['scores']
code=sha(Path(__file__).read_bytes())
def run():
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if not (ROOT/'plan.json').exists():save(ROOT/'plan.json',dict(**env(),code=code,original=read(P/'sealed.json'),train=train,val=val,test=test,design='Every one of the 19 training chains removed in turn; validation and test fixed. Refit MLP joint and both simplexes for C,P,Q; report all runs as post-hoc. No test scores until all choices saved.'))
    assert read(ROOT/'plan.json')['code']==code
    start=time.monotonic();print('INFLUENCE START',stamp(),code,flush=True)
    for o in 'CPQ':
        v,t=features(load(val,o))
        for i,k in enumerate(train):
            key=o+'_'+k
            if (ROOT/(key+'.json')).exists():continue
            ids=[s for s in train if s!=k];w,y=features(load(ids,o));z=dev(w);mu=z.mean((0,1));sd=z.std((0,1));assert sd.min()>0
            b=dict(mu=mu,sd=sd);meta=dict(train=ids,removed=k,obs=o,code=code)
            for n in ('W1','W2'):b[n],meta[n]=simplex(w,y[:,1],n=='W1')
            weights,meta['MLP']=neural(w,y,v,t,mu,sd,False);b.update({'MLP'+name:a for name,a in weights.items()})
            np.savez_compressed(ROOT/(key+'.npz'),**b);meta['hash']=sha((ROOT/(key+'.npz')).read_bytes()); save(ROOT/(key+'.json'),meta)
            if i in (0,4,9,14,18):print('FIT',o,i+1,round(time.monotonic()-start,1),flush=True)
    if not (ROOT/'freeze.json').exists():save(ROOT/'freeze.json',dict(utc=stamp(),inputs={p.name:sha(p.read_bytes()) for p in ROOT.iterdir() if p.is_file()}))
    freeze=read(ROOT/'freeze.json'); assert all(sha((ROOT/k).read_bytes())==v for k,v in freeze['inputs'].items())
    assert len(freeze['inputs'])==115
    with (P/'scores.csv').open() as f:orig={(r['obs'],r['model'],r['id']):float(r['mae']) for r in csv.DictReader(f) if r['ps']=='1000' and r['stride']=='1'}
    summary=[];full=[]; maxerr=0
    for o in 'CPQ':
        w,y=features(load(test,o));y=y[:,1];names=('MLP','W1','W2')
        original={n:np.array([orig[o,n,k] for k in test]) for n in names}
        for k in train:
            key=o+'_'+k
            with np.load(ROOT/(key+'.npz'),allow_pickle=False) as ar:b=dict(ar)
            meta=read(ROOT/(key+'.json'));assert meta['code']==code and k not in meta['train'] and len(meta['train'])==18
            x=stdx(w,b['mu'],b['sd']);p={'MLP':network(x,b,'MLP').reshape(len(w),3,-1)[:,1]+w[:,5]}
            for n in ['W1','W2']:p[n]=np.einsum('nwc,w->nc',w,b[n]);assert abs(b[n].sum()-1)<1e-10
            err={n:np.abs(p[n]-y).reshape(12,3,899,-1).mean((1,2,3))/units(o) for n in names}
            assert all(np.isfinite(e).all() and min(e)>0 for e in err.values())
            # Independent GPU check of selected MLP outputs and 1ns smoothers, with direct means.
            d=torch.tensor(load(test,o),dtype=torch.float64,device='cuda');hw=d.unfold(1,51,1)[:,:899];wt=torch.stack([hw[...,-a:].mean(-1) for a in W],2).reshape(len(w),9,-1)
            bt={n:torch.tensor(a,dtype=torch.float64,device='cuda') for n,a in b.items()};g=((wt.flip(1)[:,:8]-wt[:,:1])-bt['mu'])/bt['sd'];xx=torch.nn.functional.pad(g.flatten(1),(4*g.shape[-1],0));outp=[]
            for j in range(3):
                a=xx
                for layer in (0,2,4):
                    a=torch.nn.functional.linear(a,bt[f'MLP{layer}.weight'][j],bt[f'MLP{layer}.bias'][j]);a=torch.nn.functional.silu(a) if layer!=4 else a
                outp.append(a.reshape(len(w),3,-1)[:,1])
            outputs={'MLP':torch.stack(outp).mean(0)+wt[:,5],'W1':bt['W1']@wt,'W2':bt['W2']@wt}
            for n,u in outputs.items():
                check=(u-d[:,60:959].reshape_as(u)).abs().reshape(12,-1).mean(1).cpu().numpy()/units(o)
                maxerr=max(maxerr,float(np.max(abs(err[n]-check))))
            for i,s in enumerate(test):full.append(dict(obs=o,removed=k,id=s,**{n:e[i] for n,e in err.items()}))
            for n in ('W1','W2'):
                gain=100*(1-err['MLP']/err[n]);base=100*(1-original['MLP']/original[n]);frozen=100*(1-original['MLP']/err[n]); net=100*(1-err['MLP']/original[n]);
                summary.append(dict(obs=o,removed=k,ncontacts=read(R/(k+'.json'))['reference_contacts'],reference=n,mae=err['MLP'].mean(),ref_mae=err[n].mean(),gain=gain.mean(),wins=int((gain>0).sum()),original=base.mean(),shift_pp=(gain-base).mean(),only_ref_refit=frozen.mean(),only_mlp_refit=net.mean(),lr=meta['MLP']['best']['lr'],epoch=meta['MLP']['best']['epoch']))
    assert maxerr<1e-8 and len(full)==684 and len(summary)==114
    writecsv(ROOT/'summary.csv',summary);writecsv(ROOT/'by_entry.csv',full); ranges=[]
    for o in 'CPQ':
        for n in ('W1','W2'):
            a=[r for r in summary if r['obs']==o and r['reference']==n]; v=np.array([r['gain'] for r in a]); largest=max(a,key=lambda r:abs(r['shift_pp']))
            d=dict(obs=o,ref=n,original=a[0]['original'],minimum=v.min(),maximum=v.max(),median=np.median(v),positive=int((v>0).sum()),most_change=largest['removed'],shift=largest['shift_pp'],most_changed_gain=largest['gain'],ref_only=largest['only_ref_refit'],net_only=largest['only_mlp_refit']);ranges.append(d);print('RANGE',*d.values(),flush=True)
    writecsv(ROOT/'ranges.csv',ranges)
    print('INFLUENCE DONE',len(full),maxerr,stamp(),flush=True)
    save(ROOT/'complete.json',dict(utc=stamp(),verified=len(full)*3,max_abs_error=maxerr,wall=time.monotonic()-start))
if __name__=='__main__':run()
