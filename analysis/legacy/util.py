from cohort import *
import itertools
import time
from functools import lru_cache
from scipy.stats import rankdata
BASE=20261221
H=(100,1000,5000)
WIDTHS=(1,3,6,12,24,50,100,200,501)
SEEDS=(11,29,47)

def read(path):
    with open(path,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(path,rows):
    rows=list(rows);assert rows
    with open(path,'w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def dump(path,d):Path(path).write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False,default=lambda x:x.tolist()))
@lru_cache(None)
def get(k):
    with zipfile.ZipFile(which(k)) as z:
        d,_=loadsignals(k,z);d.setflags(write=False);return d
SPLIT=read('split.csv');Q={r['id']:int(r['fold']) for r in SPLIT}
def partitions(q):
    group=lambda a:[k for k in PANEL if Q[k] in a]
    t=group([q]);v=group([(q+1)%4]);a=group([(q+2)%4,(q+3)%4]);assert (len(t),len(v),len(a))==(8,8,16) and len(set(a+v+t))==32
    for name in ['UniProt','CATH_topology']:
        fields=lambda p:{r[name] for r in SPLIT if r['id'] in p}-{ '-'}
        for x,y in itertools.combinations([t,v,a],2):assert fields(x).isdisjoint(fields(y))
    return a,v,t
def seq(k,step=1):
    d=get(k);t=np.arange(500,9500,step);c=d[:,t];x=d[:,t[:,None]+np.arange(-11,1)].copy();x[:,:,:11]-=c[:,:,None];y=d[:,t[:,None]+np.array(H)//10]-c[:,:,None];return x,y

def long_data(k,step=1):
    d=get(k);t=np.arange(500,9500,step);x,y=seq(k,step);c=d[:,t];s=np.pad(d.cumsum(1),((0,0),(1,0),(0,0)));av=np.stack([(s[:,t+1]-s[:,t+1-w])/w-c for w in WIDTHS],-1);av[:,:,:,0]=0.
    assert np.max(abs(av[:,:,:,3]-x[:,:,:11].sum(2)/12))<1e-8
    return x,y,av

def combine(ls):return [np.concatenate(v,axis=0) for v in zip(*ls)]
def flat(z):return z.reshape(-1,*z.shape[2:])
def scalepar(x):
    h=x[:,:11].reshape(-1,3);c=x[:,11];mu=np.stack([h.mean(0)]*11+[c.mean(0)]);sig=np.stack([h.std(0)]*11+[c.std(0)]);assert sig.min()>0;return mu,sig

def mae(y,pr):return np.abs(y-pr).mean((0,-1))

def corr(x,y):
    x=np.asarray(x);y=np.asarray(y);u=x-x.mean(-1,keepdims=True);v=y-y.mean(-1,keepdims=True);d=np.sqrt((u*u).sum(-1)*(v*v).sum(-1));return np.divide((u*v).sum(-1),d,out=np.full_like(d,np.nan,dtype=float),where=d>0)
def spr(x,y):return corr(rankdata(x,axis=-1),rankdata(y,axis=-1))
def gain(a,b):return 100*(1-np.asarray(a)/np.asarray(b))
@lru_cache(None)
def bidx(n):return np.random.default_rng(BASE).integers(n,size=(50000,n))
def pct(a):return np.nanpercentile(a,[2.5,97.5]).tolist()
def paired(a,b,keys=None):
    g=gain(a,b);lo,hi=pct(g[bidx(len(g))].mean(1));r=dict(n=len(g),error=np.mean(a),base=np.mean(b),gain=g.mean(),lo=lo,hi=hi,wins=int((g>0).sum()),median=np.median(g))
    if keys is not None:
        for q in range(4):r['fold'+str(q)]=np.mean([v for k,v in zip(keys,g) if Q[k]==q])
    return r
