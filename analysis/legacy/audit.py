"""Replay from archived weights, independent NumPy implementation. No PyTorch or web access required."""
import hashlib, time, io, json, zipfile, csv, sys, os
from pathlib import Path
from itertools import permutations
import numpy as np
from cohort import META, PANEL, ARCHIVES, loadlog, loadsignals, which, sha
def signature(d):return hashlib.sha256(np.round(d*1e6).astype('<i8').tobytes()).hexdigest()
SEEDS=(11,29,47)

def data(x):
    # (3,9979,12,3), chronological; displacement at three target times
    histories=np.lib.stride_tricks.sliding_window_view(x,12,axis=1)[:,:-10].transpose(0,1,3,2).copy()
    c=histories[:,:,-1]
    targets=np.stack([x[:,11+h:11+h+len(c[0])]-c for h in (1,5,10)],axis=2)
    naive=histories.mean(2)-c
    histories[:,:,:11]-=c[:,:,None,:]
    return histories,targets,naive

def scale(x,a):
    h=x[a,:,:11];s=h.std((0,1));m=h.mean((0,1));c=x[a,:,-1]
    o=np.empty_like(x);o[:,:,:11]=(x[:,:,:11]-m)/s;o[:,:,11]=(x[:,:,11]-c.mean(0))/c.std(0)
    return o

def swap(x):return x[:,[10,9,8,7,6,5,4,3,2,1,0,11]]

def predict(w,k,x):
    def fc(x,b):return x@w[b+'.weight'].T+w[b+'.bias']
    def norm(x,b):
        a=x-x.mean(-1,keepdims=True)
        return (a/np.sqrt((a*a).mean(-1,keepdims=True)+1e-5))*w[b+'.weight']+w[b+'.bias']
    def act(x):return x/(1.+np.exp(-x))
    if k=='M':
        z=np.concatenate([x[:,-1],x[:,:11].reshape(len(x),33)],1)
        return fc(act(fc(act(fc(z,'layers.0')),'layers.2')),'layers.4')
    z=np.concatenate([fc(x[:,:11],'history')+w['pe'],fc(x[:,11:],'current')],axis=1)
    for blk in ['b1.','b2.']:
        q,ky,v=np.split(fc(norm(z,blk+'n1'),blk+'qkv'),3,axis=2)
        if blk=='b2.':q=q[:,11:];z=z[:,11:]
        heads=[]
        for h in [slice(0,8),slice(8,16)]:
            dots=(q[:,:,h]@ky[:,:,h].transpose(0,2,1))/np.sqrt(8.)
            r=np.exp(dots-dots.max(-1,keepdims=True));weights=r/r.sum(-1,keepdims=True)
            heads.append(weights@v[:,:,h])
        z=z+fc(np.concatenate(heads,-1),blk+'o')
        z=z+fc(act(fc(norm(z,blk+'n2'),blk+'ff.0')),blk+'ff.2')
    return fc(norm(z[:,0],'norm'),'head')

def check(code):
    with zipfile.ZipFile(which(code)) as archive:
        log=json.loads(archive.read('experiment.json'));entry=log['entries'][code]
        assert log['seeds']==list(SEEDS) and log['epochs']==60 and entry['windows']==9979
        d,info=loadsignals(code,archive)
        assert signature(d)==entry['distance_hash']
        assert info['zip_sha256']==entry['raw_hash']
        x,y,av=data(d);gaps={'mae':[],'change':[],'reverse':[],'seed_mae':[],'validation':[]}
        output=[];max_invar=0.; n=0; maxperm=0.; nchecks=0
        def ck(which,v1,v2):
            gap=np.abs(np.asarray(v1)-v2)
            assert np.isfinite(gap).all() and np.max(gap)<1.e-6,(code,which,v1,v2)
            gaps[which]+=gap.ravel().tolist()
        for a in range(3):
            scaled=scale(x,a)
            for b,t in permutations([j for j in range(3) if j!=a]):
                role=f'{a+1}{b+1}{t+1}';scores=entry['scores'][role]
                err=lambda d:np.abs(d).mean((0,2))
                ck('mae',err(y[t]-av[t,:,None]),scores['A']['mae'])
                for k in ['M','U','P']:
                    pr=[];reverse=[];v=scores[k]
                    with np.load(io.BytesIO(archive.read(f'{code}/{role}_{k}.npz')),allow_pickle=False) as fw:
                        w=dict(fw)
                    val=w.pop('validation');assert val.shape==(60,3) and np.isfinite(val).all()
                    assert list(val.argmin(0)+1)==v['epochs'];assert all(len(arr)==3 for arr in w.values())
                    assert sum(z[0].size for key,z in w.items() if key!='pe')==log['parameters'][k]
                    for i,seed in enumerate(SEEDS):
                        model={key:values[i].astype(np.float64) for key,values in w.items()};n+=1
                        if k!='M':
                            phase=np.outer(np.arange(11,0,-1),10.**(-np.arange(8)*.5))
                            pos=np.dstack([np.sin(phase),np.cos(phase)]).reshape(11,16)
                            pe=(pos-pos.mean(0))*(.5 if k=='P' else 0.)
                            assert np.max(abs(model['pe']-pe))<4e-8
                        def apply(z):return np.concatenate([predict(model,k,p) for p in np.array_split(z,6)]).reshape(-1,3,3)
                        pred=apply(scaled[t]);pr.append(pred)
                        rv=apply(swap(scaled[t]));reverse.append(rv)
                        ck('seed_mae',err(pred-y[t]),v['seed_mae'][i]);ck('validation',np.abs(apply(scaled[b])-y[b]).mean(),val[:,i].min())
                        if k=='U':
                            max_invar=max(max_invar,abs(pred-rv).max())
                            r=np.random.default_rng(1025+i);subset=scaled[t,::41].copy();subset[:,:11]=subset[:,r.permutation(11)]
                            maxperm=max(maxperm,np.max(np.abs(apply(subset)-pred[::41])));nchecks+=len(subset)
                    pred=np.mean(pr,0);rv=np.mean(reverse,0);ck('mae',err(pred-y[t]),v['mae']);ck('reverse',err(rv-y[t]),v['reverse']);ck('change',err(pred-rv),v['change'])
                    for j,h in enumerate((10,50,100)):
                        row=dict(id=code,fold=role,model=k,ps=h,mae=v['mae'][j],np_mae=err(pred-y[t])[j],rev_mae=v['reverse'][j],perturb=v['change'][j],mean12=scores['A']['mae'][j])
                        for col,er in zip(['AB','BC','AC'],np.abs(pred-y[t])[:,j].mean(0)):row[col]=er
                        for seed,r,ep in zip(SEEDS,v['seed_mae'],v['epochs']):row['mae_'+str(seed)]=r[j];row['epoch_'+str(seed)]=ep
                        output.append(row)
    assert max_invar<1e-10 and maxperm<1e-10 and len(output)==54 and n==54
    return output,dict(checkpoints=n,max_reversal=float(max_invar),max_random_permutation=float(maxperm),n_random_windows=nchecks,
                    checks={key:len(v) for key,v in gaps.items()},max_gaps={key:max(v) for key,v in gaps.items()})

if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    t=time.perf_counter();rows=[];audit={};panel=sys.argv[1:] or PANEL
    cohorts=sorted({META[k]['cohort'] for k in panel})
    for c in cohorts:loadlog(c)
    with ProcessPoolExecutor(max_workers=min(5,len(panel))) as pool:
        for code,(data_rows,r) in zip(panel,pool.map(check,panel)):
            print(code,r,'%.1f s'%(time.perf_counter()-t),flush=True);audit[code]=r;rows+=data_rows
    target='audit' if panel==PANEL else 'sample'
    with open(target+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    result=dict(status='pass',entries=audit,wall_seconds=time.perf_counter()-t,sha256={c:sha(ARCHIVES[c].read_bytes()) for c in cohorts})
    Path(target+'.json').write_text(json.dumps(result,indent=2))
