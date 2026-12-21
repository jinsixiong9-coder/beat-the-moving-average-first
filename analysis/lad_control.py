"""Post hoc loss-matched baseline for L1 networks. This does not fit neural nets.
Use a GPU bundle or the distributed analysis/ directory on a GPU. Fit all four
training sets before scoring tests. No hyperparameters selected on the tests.
"""
from pathlib import Path
import sys,os,zipfile,json,hashlib
from functools import lru_cache
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
ROOT=Path(__file__).resolve().parent; os.chdir(ROOT/'legacy');sys.path.insert(0,str(Path.cwd()))
import util as u, torch, scipy, numpy as np
from util import H, WIDTHS, partitions, long_data, flat, combine, write
from scipy.optimize import minimize
if (ROOT/'signals').exists():
    @lru_cache(None)
    def signals(k):return np.load(ROOT/f'signals/{k}.npy',allow_pickle=False)
    u.get=signals
EPS=1.e-6;TOL=3.e-6

def fit(x,y):
    X=torch.as_tensor(x,device='cuda',dtype=torch.float64);Y=torch.as_tensor(y,device='cuda',dtype=torch.float64)
    def fn(w):
        r=X@torch.as_tensor(w,device='cuda')-Y
        d=torch.sqrt(r.square()+EPS**2)
        return d.mean().item(),((r/d)@X/len(r)).cpu().numpy()
    con={'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones(9)}
    res=minimize(fn,np.ones(9)/9,method='SLSQP',jac=True,constraints=[con],bounds=[(0.,1.)]*9,options={'maxiter':1200,'ftol':1.e-14})
    w=np.maximum(0,res.x);w/=w.sum();f,g=fn(w);gap=max(0.,w@g-g.min());bound=EPS+gap
    # sqrt(r^2+eps^2) differs from |r| by at most eps. The linearization
    # on the simplex gives a lower bound to its smoothed training minimum.
    assert res.success and bound<TOL,(res.message,gap)
    return w,dict(train_mae=float(np.abs(x@w-y).mean()),smooth_objective=f,gap=gap,mae_bound=bound,iterations=res.nit)

def main():
    assert torch.cuda.is_available();device=torch.cuda.get_device_name();assert 'L4' in device or 'A100' in device
    weights=[];fits=[];rows=[];dest=ROOT/'tables';dest.mkdir(exist_ok=True)
    for q in range(4):
        tr,_,_=partitions(q);y,s=combine([tuple(flat(z) for z in long_data(k,10)[1:]) for k in tr]);X=s.reshape(-1,9);assert X.shape==(129600,9)
        ww=[]
        for j,h in enumerate(H):
            w,details=fit(X,y[:,j].reshape(-1));ww.append(w)
            fits.append(dict(fold=q,ps=h,**details,**{f'w{width}':v for width,v in zip(WIDTHS,w)}))
        weights.append(np.stack(ww,1));print('L1 simplex: training fold',q,flush=True)
    for q,W in enumerate(weights):
        for code in partitions(q)[2]:
            _,y,s=long_data(code);err=(s@W).transpose(0,1,3,2)-y
            for t in range(3):
                for j,h in enumerate(H):
                    e=err[t,:,j];rows.append(dict(id=code,role=t+1,model='Mix_L1',ps=h,mae=np.abs(e).mean(),mse=(e*e).mean()))
    write(dest/'lad_weights.csv',fits);write(dest/'lad_scores.csv',rows)
    meta={'device':device,'eps_A':EPS,'worst_training_bound_A':max(r['mae_bound'] for r in fits),'scipy':scipy.__version__,'torch':str(torch.__version__)}
    (dest/'lad.json').write_text(json.dumps(meta,indent=2));print(meta,flush=True)
if __name__=='__main__':main()
