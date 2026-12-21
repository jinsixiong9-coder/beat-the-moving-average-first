"""Direct forecasting baselines. All lagged quantities use the same origins; no test fitting."""
from util import *
from scipy.optimize import minimize
from scipy.cluster.vq import kmeans2
from scipy.spatial.distance import cdist
from concurrent.futures import ProcessPoolExecutor
import os

def build(k,rows,step=1):return [flat(a[rows]) for a in long_data(k,step)]
def widths(y,av):
    losses=np.array([np.abs(y-av[:,None,:,j]).mean((0,2)) for j in range(len(WIDTHS))]);return losses[:4].argmin(0),losses.argmin(0),losses

def blend(y,av):
    # Minimise empirical squared error on the simplex (one shared kernel for three channels).
    z=av.reshape(-1,av.shape[-1]);u=y.transpose(0,2,1).reshape(-1,3);g=z.T@z/len(z);p=z.T@u/len(z);out=[]
    for h in range(3):
        fun=lambda w:.5*w@g@w-w@p[:,h];jac=lambda w:g@w-p[:,h];fit=minimize(fun,np.ones(len(g))/len(g),method='SLSQP',jac=jac,bounds=[(0.,1.)]*len(g),constraints=[{'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones(len(w))}],options=dict(ftol=1e-14,maxiter=500));assert fit.success
        w=fit.x;assert abs(w.sum()-1)<1e-9 and w.min()>-1e-10;assert w@jac(w)-jac(w).min()<5e-6
        out.append(w)
    return np.stack(out,axis=1)
def dictionary(x):
    i,j=np.triu_indices(3);return np.column_stack([np.ones(len(x)),x,x[:,i]*x[:,j]])

def realdata(train,validation,targets,regime,fold):
    x,y,av=train;vy,vav=validation;short,long,losses=widths(vy,vav);wt=blend(y,av);pars=[];results=[]
    for i,h in enumerate(H):pars.append(dict(regime=regime,fold=fold,ps=h,short=WIDTHS[short[i]],long=WIDTHS[long[i]],**{'w'+str(w):wt[j,i] for j,w in enumerate(WIDTHS)},**{'validation_'+str(w):losses[j,i] for j,w in enumerate(WIDTHS)}))
    pars1=scalepar(x)
    def X(x):return np.c_[np.ones(len(x)),((x-pars1[0])/pars1[1]).reshape(len(x),-1)]
    def linear(x,y):
        b,_,r,_=np.linalg.lstsq(x,y.reshape(len(y),-1),rcond=None);assert r==x.shape[1];return b
    xx=X(x);vf=linear(xx,y);vd=linear(xx[:,:-3],y)
    if regime=='local':
        # Standardize with contemporaneous training moments throughout; no fit on future test distributions.
        c=x[:,-1];mu=c.mean(0);sig=c.std(0);u=(c-mu)/sig;v=(c[:,None,:]+y-mu)/sig
        alpha=np.clip(np.mean(u[:,None,:]*v,axis=0)/np.mean(u*u,axis=0),0,1)
        psi=dictionary(u);K=np.stack([linear(psi,dictionary(v[:,j])) for j in range(3)])
        cluster,lab=kmeans2(u,32,iter=40,minit='++',missing='raise',rng=np.random.default_rng(BASE))
        assign=lambda vals:cdist(vals,cluster,'sqeuclidean').argmin(1)
        left=assign(u);assert np.all(np.bincount(left,minlength=32)>0);maps=[]
        for j in range(3):
            right=assign(v[:,j]);counts=np.bincount(32*left+right,minlength=1024).reshape(32,32);tr=counts/counts.sum(1,keepdims=True);assert np.allclose(tr.sum(1),1);maps.append(tr@cluster)
        maps=np.stack(maps,1)
    for code,t,block in targets:
        a,b,s=block;z=X(a);c=a[:,-1];pr={'Hold':np.zeros((len(a),1,3)),'A':s[:,None,:,3],'Short':s[:,:,short].transpose(0,2,1),'Long':s[:,:,long].transpose(0,2,1),'Mix':(s@wt).transpose(0,2,1),'VAR':(z@vf).reshape(b.shape),'DVAR':(z[:,:-3]@vd).reshape(b.shape)}
        if regime=='local':
            a0=(c-mu)/sig;basis=dictionary(a0);back=lambda f:f*sig+mu-c[:,None];pr.update(OU=back(a0[:,None,:]*alpha),EDMD=back(np.stack([basis@k[:,1:4] for k in K],1)),MSM=back(maps[assign(a0)]))
        for name,f in pr.items():
            residual=b-f;assert np.isfinite(residual).all()
            for h,err in zip(H,abs(residual).mean((0,2))):results.append(dict(id=code,regime=regime,test=t+1,ps=h,model=name,mae=err))
    return results,pars

def local(code):
    rs=[];ps=[];full=long_data(code)
    for t in range(3):
        tr=[i for i in range(3) if i!=t];x,y,av=[flat(a[tr]) for a in full];test=tuple(a[t] for a in full)
        r,p=realdata((x,y,av),(y,av),[(code,t,test)],'local',code+'_'+str(t+1));rs+=r;ps+=p
    return rs,ps

def transfer_classic(q):
    tr,va,te=partitions(q);train=combine([build(k,slice(None),10) for k in tr]);_,v,s=combine([build(k,slice(None),10) for k in va]);
    def gen():
        for code in te:
            data=long_data(code)
            for t in range(3):yield code,t,[a[t] for a in data]
    return realdata(train,(v,s),gen(),'transfer',q)
if __name__=='__main__':
    t0=time.perf_counter();rs=[];ps=[]
    for q in range(4):
        r,p=transfer_classic(q);rs+=r;ps+=p
    with ProcessPoolExecutor(max_workers=int(os.getenv('NJOBS',3))) as pool:
        for k,(r,p) in zip(PANEL,pool.map(local,PANEL)):
            rs+=r;ps+=p;print(k,round(time.perf_counter()-t0,1),flush=True)
    assert len(rs)==(7+10)*3*32*3;write('classic_scores.csv',rs);write('smoothers.csv',ps)
