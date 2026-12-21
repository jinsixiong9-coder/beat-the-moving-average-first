"""Supplemental fixed baselines: persistence and ordinary least squares. Offline only."""
from cohort import *
from audit import data,scale
from itertools import permutations

def controls(code):
    with zipfile.ZipFile(which(code)) as archive:
        D,meta=loadsignals(code,archive)
        record=json.loads(archive.read('experiment.json'))['entries'][code]
    x,y,avg=data(D);rows=[];n=y.shape[1]
    for a in range(3):
        xz=scale(x,a).reshape(3,n,36)
        design=np.concatenate([np.ones((3,n,1)),xz],-1)
        coeff,_,rank,_=np.linalg.lstsq(design[a],y[a].reshape(n,9),rcond=None)
        assert rank==37 and coeff.shape==(37,9)
        for b,t in permutations(i for i in range(3) if i!=a):
            fold=f'{a+1}{b+1}{t+1}'
            def score(u):return abs(y[t]-u).mean((0,2))
            hold=score(0);ols=score((design[t]@coeff).reshape(n,3,3));ma=score(avg[t,:,None])
            assert np.allclose(ma,record['scores'][fold]['A']['mae'],rtol=0,atol=1.e-10)
            for j,h in enumerate([10,50,100]):
                rows.append(dict(id=code,fold=fold,ps=h,H=hold[j],L=ols[j],A=ma[j]))
    return rows

if __name__=='__main__':
    rows=[r for code in PANEL for r in controls(code)]
    with open('controls.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(len(rows),'fold-horizon comparisons verified.')
