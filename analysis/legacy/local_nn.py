from train_revision import *
p=Path('local');p.mkdir(exist_ok=True)
def run(code):
    x,y=seq(code);a=x[:,:,:11].sum(2)[:,:,None]/12;rows=[]
    for t in range(3):
        tr=[j for j in range(3) if j!=t];u=flat(x[tr]);v=flat((y[tr]-a[tr]));mu,sg=scalepar(u);train=tensor((u-mu)/sg);target=tensor(v.reshape(len(v),9));assert len(train)==18000
        for k in ['M','P']:
            w=stack([fit(train,target,k,s,.001,[6],18,6)[6][0] for s in SEEDS]);np.savez_compressed(p/f'{code}_{t+1}_{k}.npz',**w,mu=mu,sg=sg)
            yh=forward(k,w,tensor((x[t]-mu)/sg))+a[t];err=mae(y[t],yh)
            for h,d in zip(H,err):rows.append(dict(id=code,test=t+1,ps=h,model=k,mae=d))
    dump(p/f'{code}.json',dict(scores=rows))
if __name__=='__main__':
    t0=time.perf_counter()
    for i,code in enumerate(PANEL):
        run(code);print(code,i+1,'elapsed',round(time.perf_counter()-t0,1),flush=True)
    dump(p/'runtime.json',dict(**env(),seconds=time.perf_counter()-t0,jobs=PANEL))
