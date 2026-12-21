"""Refit differences-only models on the two non-test replicas (primary panel)."""
from extra_train import (ROOT, NEW, data, get, scalepar, flat, tensor, np, stack,
    forward, record, write, SEEDS)
from train_revision import fit
from itertools import permutations
import sys


def refit(code):
    assert code in NEW
    out=ROOT/'runs'/'dual_delta'; out.mkdir(exist_ok=True)
    x,y,_=data(get(code));rows=[]
    for t in range(3):
        tr=[j for j in range(3) if j!=t]
        mu,sg=scalepar(flat(x[tr]));xx=tensor((x-mu)/sg);xx[:,:,11]=0
        u=xx[tr].flatten(0,1);v=tensor(y[tr].reshape(19958,9))
        for kind in ('M','P'):
            curves=[]
            for a,b in permutations(tr):
                role=f'{a+1}{b+1}{t+1}'
                with np.load(ROOT/'runs'/'primary'/f'{code}_{role}_{kind}.npz') as z:
                    curves.append(z['validation'].astype('float64'))
            # No test score or test-selected weight is read. As in legacy dual(),
            # one unit is ten minibatch updates, not a pass over the pooled data.
            ep=np.mean(curves,axis=0).argmin(0)+1
            w=stack([fit(u,v,kind,s,.003,[int(e)],10,60)[e][0] for e,s in zip(ep,SEEDS)])
            np.savez_compressed(out/f'{code}_{t+1}_{kind}.npz',**w,mu=mu,sg=sg,epochs=ep)
            record(rows,code,t+1,kind,y[t],forward(kind,w,xx[t]),(10,50,100))
    write(out/f'{code}.csv',rows)

if __name__=='__main__':
    for code in sys.argv[1:] or NEW:
        if not (ROOT/'runs'/'dual_delta'/f'{code}.csv').exists():
            refit(code);print('refitted',code,flush=True)
