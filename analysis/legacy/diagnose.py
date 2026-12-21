"""Diagnostics on the archived 100 ps tasks. No neural retraining."""
from util import *
from audit import data,scale,predict
from concurrent.futures import ProcessPoolExecutor
import os
NAMES={'1puc_A','7rsa_A','2w9y_A','1cuo_A','3cyi_A'}
BASEMAP={ (r['id'],r['fold']):float(r['L']) for r in read('controls.csv') if r['ps']=='100'}

def ls(a,b,te):
    p,r,rank,_=np.linalg.lstsq(a,b,rcond=None);assert rank==a.shape[1];return a@p,te@p

def diagnostic(code):
    d=get(code);x,all_y,avg=data(d);y=all_y[:,:,2];n=y.shape[1];assert n==9979
    desc=[];inter=[];blocks=[];gn=[];errs=np.zeros((3,n));base=abs(y-avg).mean(-1);rng=np.random.default_rng(BASE+PANEL.index(code))
    for test in range(3):
        tr=[j for j in range(3) if j!=test]
        for train in ([tr[0]],[tr[1]],tr):
            u=flat(x[train]);mu,sg=scalepar(u);X=np.c_[np.ones(len(u)),((u-mu)/sg).reshape(len(u),-1)];Z=np.c_[np.ones(n),((x[test]-mu)/sg).reshape(n,-1)]
            b=flat(y[train]);bt=y[test];p=flat(avg[train]);q=avg[test]
            # Explicit Mean12 coefficients on the standardized design. Restriction holds even without the current 3 entries.
            coef=np.zeros((37,3));coef[0]=mu[:11].sum(0)/12
            for j in range(11):coef[1+3*j:4+3*j]=np.diag(sg[j]/12)
            assert np.max(abs(X@coef-p))<1.e-10 and np.max(abs(Z@coef-q))<1.e-10
            shift=np.sqrt(((Z[:,-3:].mean(0))**2).mean());a0=len(train);row=dict(id=code,ntrain=a0,train=''.join(str(i+1) for i in train),test=test+1,rms_shift=shift)
            for name,(e,f) in {'A':(p,q),'OLS':ls(X,b,Z),'Diff':ls(X[:,:-3],b,Z[:,:-3])}.items():
                for split,g,target in [('train',e,b),('test',f,bt)]:
                    row[split+'_'+name+'_mae']=np.mean(abs(g-target));row[split+'_'+name+'_mse']=np.mean((g-target)**2)
                if name!='A':
                    assert row['train_'+name+'_mse']<=row['train_A_mse']+1e-12
                    row[name+'_sq_correction']=np.mean((f-q)**2);row[name+'_cross_term']=2*np.mean((q-bt)*(f-q));assert abs(row[name+'_sq_correction']+row[name+'_cross_term']-row['test_'+name+'_mse']+row['test_A_mse'])<1e-10
                if name=='OLS' and a0==1:
                    fold=f'{train[0]+1}{tr[1-tr.index(train[0])]+1}{test+1}';assert abs(row['test_OLS_mae']-BASEMAP[code,fold])<1.e-9
            desc.append(row)
        # To avoid even use of test scaling in the split demo, fit unscaled raw OLS. Scale not needed for full-rank OLS.
        a=np.concatenate([np.ones((3,n,1)),x.reshape(3,n,36)],-1)
        perm=rng.permutation(np.arange(5000,9979));it=perm[:2490];il=perm[2490:];ib=rng.choice(4979,len(il),replace=False);assert min(it)-max(ib)>21
        seen=np.unique((il[:,None]+np.arange(12)).ravel());leak=np.isin(it+21,seen).mean()
        row=dict(id=code,test=test+1,ntrain=len(il),ntest=len(it),target_in_train_history=leak,Mean12=base[test,it].mean())
        for name,part,ix in [('random',[test],il),('past',[test],ib),('other',tr,il)]:
            ma=[]
            for r in part:
                e,f=ls(a[r,ix],y[r,ix],a[test,it]);ma.append(np.mean(abs(f-y[test,it])))
            row[name]=np.mean(ma)
        inter.append(row)
    with zipfile.ZipFile(which(code)) as z:
        log=json.loads(z.read('experiment.json'))['entries'][code]['scores']
        for a,v,t in itertools.permutations(range(3)):
            role=f'{a+1}{v+1}{t+1}';scaled=scale(x,a)
            for k in ('M','P'):
                with np.load(io.BytesIO(z.read(f'{code}/{role}_{k}.npz')),allow_pickle=False) as ar:w={key:val.astype('float64') for key,val in ar.items() if key!='validation'}
                def eval(z0):
                    pr=[]
                    for i in range(3):
                        model={key:val[i] for key,val in w.items()};pr.append(np.concatenate([predict(model,k,c)[:,6:9] for c in np.array_split(z0,8)]))
                    return np.mean(pr,axis=0)
                tr=eval(scaled[a]);p=eval(scaled[t]);err=np.abs(p-y[t]);assert abs(err.mean()-log[role][k]['mae'][2])<1.e-6
                if k=='M':errs[t]+=err.mean(1)*.5
                lower=np.minimum(x[t,:,:11].min(1),0);upper=np.maximum(x[t,:,:11].max(1),0)
                excess=np.maximum(0,np.maximum(lower-p,p-upper));gn.append(dict(id=code,fold=role,model=k,train_mae=abs(tr-y[a]).mean(),test_mae=err.mean(),mean12_train=base[a].mean(),mean12_test=base[t].mean(),test_outside_pct=100*np.mean(excess>0),test_excess=excess.mean(),true_outside_pct=100*np.mean((y[t]<lower)|(y[t]>upper)),mean_abs_correction=abs(p-avg[t]).mean()))
    for t in range(3):
        r=errs[t]-base[t]
        for w in [50,200,500]:
            g=r[:len(r)//w*w];means=g.reshape(-1,w).mean(1);iid=g.std(ddof=1)/np.sqrt(len(g));se=means.std(ddof=1)/np.sqrt(len(means));ratio=se/iid
            blocks.append(dict(id=code,test=t+1,block=w,n=len(g),batches=len(means),lag1=corr(g[:-1],g[1:]),iid_se=iid,block_se=se,ratio=ratio,variance_equiv_n=len(g)/ratio**2))
    return desc,inter,blocks,gn

def correlations():
    out=[];points=[];rep=[];bp={r['id']:r for r in read('by_protein.csv') if r['ps']=='100'};audit=read('audit.csv')
    bytest={(k,j,m):np.mean([float(r['mae' if m!='A' else 'mean12']) for r in audit if r['id']==k and r['ps']=='100' and r['fold'][-1]==str(j) and r['model']==('M' if m=='A' else m)]) for j in (1,2,3) for k in PANEL for m in 'MPA'}
    for label,keys in [('new',NEW),('old',OLD),('all',PANEL),('all-minus5',[k for k in PANEL if k not in NAMES]),('new-minus2',[k for k in NEW if k not in NAMES])]:
        m,p,a=[np.array([float(bp[k][mod+'_A']) for k in keys]) for mod in 'MPA']
        x=gain(a,m);y=gain(p,m);ix=bidx(len(keys));handle=lambda z:np.stack([np.delete(z,r) for r in range(len(z))]);xx=handle(x);yy=handle(y)
        if label=='all':points=[dict(id=k,x=xx1,y=yy1,named=int(k in NAMES)) for k,xx1,yy1 in zip(keys,x,y)]
        row=dict(panel=label,n=len(keys),r=corr(x,y),rho=spr(x,y),r_abs=corr(m-a,m-p),rho_abs=spr(m-a,m-p),loo_min=corr(xx,yy).min(),loo_max=corr(xx,yy).max())
        row['r_lo'],row['r_hi']=pct(corr(x[ix],y[ix]));row['rho_lo'],row['rho_hi']=pct(spr(x[ix],y[ix]));r0=[];r1=[]
        for i,j in itertools.permutations((1,2,3),2):
            f=lambda r,mod:np.array([bytest[k,r,mod] for k in keys]);x1=gain(f(i,'A'),f(i,'M'));y1=gain(f(j,'P'),f(j,'M'));r0.append(corr(x1,y1));r1.append(spr(x1,y1));rep.append(dict(panel=label,rep_x=i,rep_y=j,r=r0[-1],rho=r1[-1]))
        row.update(split_min=min(r0),split_max=max(r0),split_mean=np.mean(r0),split_rho_mean=np.mean(r1));out.append(row)
    write('association.csv',out);write('association_points.csv',points);write('split_correlations.csv',rep)
if __name__=='__main__':
    t0=time.perf_counter();correlations();print('Correlation summary done',flush=True);rows=[[] for _ in range(4)]
    with ProcessPoolExecutor(max_workers=int(os.getenv('NJOBS',3))) as pool:
        for k,res in zip(PANEL,pool.map(diagnostic,PANEL)):
            for target,results in zip(rows,res):target.extend(results)
            print(k,round(time.perf_counter()-t0,1),flush=True)
    for f,rs in zip(['linear','split_demo','batches','neural_gap'],rows):write(f+'.csv',rs)
