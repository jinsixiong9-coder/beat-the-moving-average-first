"""Cross-fit over the same 4,979 eligible second-half windows and add forward holdout.
Zero-based indices refer to the FIRST of 12 input frames; target index = start+21.
"""
import sys, os
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT/'legacy');sys.path.insert(0,str(ROOT/'legacy'))
from util import PANEL, get, read, write, np, BASE
from audit import data


def evaluate(code,rep,split,fold,x,y,av,tr,te):
    assert not np.intersect1d(tr,te).size
    w,_,rank,_=np.linalg.lstsq(x[tr],y[tr],rcond=None);assert rank==37
    pred=x[te]@w
    seen=np.zeros(10000,dtype=bool);seen[tr[:,None]+np.arange(12)]=True
    target_seen=seen[te+21]; seen[tr+21]=True
    shared=seen[te[:,None]+np.r_[0:12,21]].any(1)
    if split in ['purged','forward']:assert not shared.any()
    return dict(id=code,rep=rep+1,design=split,fold=fold,ntrain=len(tr),ntest=len(te),
        target_reused=int(target_seen.sum()),any_shared=int(shared.sum()),
        ols=float(np.mean(abs(y[te]-pred))),mean12=float(np.mean(abs(y[te]-av[te]))))


def main():
    rows=[];starts=np.arange(5000,9979); blocks=np.array_split(starts,5)
    for j,code in enumerate(PANEL):
        xx,yy,aa=data(get(code))
        for t in range(3):
            x=np.c_[np.ones(9979),xx[t].reshape(9979,36)]; y=yy[t,:,2]; av=aa[t]
            rng=np.random.default_rng([BASE,73,j,t]);rand=np.array_split(rng.permutation(starts),5)
            for f,(r,b) in enumerate(zip(rand,blocks)):
                priority=rng.permutation(starts)
                for name,te in [('interleaved',r),('blocked',b),('purged',b)]:
                    valid=(~np.isin(priority,te)) if name!='purged' else ((priority<b[0]-21)|(priority>b[-1]+21))
                    tr=priority[valid][:2489];assert len(tr)==2489
                    rows.append(evaluate(code,t,name,f,x,y,av,tr,te))
            # Only this diagnostic forbids ALL future training inputs & targets.
            tr=starts[:2468];te=starts[-2490:]; assert te[0]-tr[-1]==22
            rows.append(evaluate(code,t,'forward',0,x,y,av,tr,te))
    write(ROOT/'tables/blocked_by_fold.csv',rows);results=[]
    for name in ['interleaved','blocked','purged','forward']:
        sub=[r for r in rows if r['design']==name];n=sum(r['ntest'] for r in sub)
        assert n==(2490 if name=='forward' else 4979)*96
        avg=lambda field:sum(r['ntest']*r[field] for r in sub)/n
        pct=lambda field:100*sum(r[field] for r in sub)/n
        results.append(dict(design=name,ntrain=sub[0]['ntrain'],ntest_per_replica=n//96,
            target_reused_pct=pct('target_reused'),any_shared_pct=pct('any_shared'),ols=avg('ols'),mean12=avg('mean12')))
        print(results[-1])
    assert np.ptp([r['mean12'] for r in results[:3]])<1e-12
    write(ROOT/'tables/blocked_summary.csv',results)
if __name__=='__main__':main()
