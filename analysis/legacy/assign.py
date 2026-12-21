"""Deterministic grouped split. Requires only panel.csv and topology.csv (ATLAS metadata)."""
from cohort import *
import sys
if len(sys.argv)>1:
    src=Path(sys.argv[1]);assert sha(src.read_bytes())=='844c52cbc829fb3a47bf91ecaa4209cc00be689c7ea401c814091ca68fb6ebe6'
    table={r['PDB']:r for r in csv.DictReader(src.open(),delimiter='\t')}
    with open('topology.csv','w',newline='') as f:
        w=csv.writer(f); w.writerow(['id','CATH_ID','ECOD_ID']);w.writerows((k,table[k]['CATH_ID'],table[k]['ECOD_ID']) for k in PANEL)
trs=list(csv.DictReader(open('topology.csv')));assert [r['id'] for r in trs]==PANEL
st={r['id']:(r['CATH_ID'].rsplit('.',1)[0] if r['CATH_ID']!='-' else r['id']) for r in trs}
# 6 later + 2 earlier entries per fold. Group the repeated CATH topologies together.
rng=np.random.default_rng(20261221);best=np.inf
for i in range(30000):
    if i==0:
        groups={s:[k for k in PANEL if st[k]==s] for s in sorted(set(st.values()))};repeat=[g for g in groups.values() if len(g)>1];single=[g[0] for g in groups.values() if len(g)==1]
    folds=[[] for _ in range(4)]
    for g,j in zip(repeat,rng.permutation(4)):folds[j].extend(g)
    for subset,n in [(OLD,2),(NEW,6)]:
        pool=[v for v in single if v in subset];rng.shuffle(pool)
        for f in folds:
            a=n-sum(v in subset for v in f);assert a>=0
            f.extend(pool[:a]);pool=pool[a:]
        assert not pool
    length=np.array([[int(META[k]['length']) for k in g] for g in folds]);obj=np.var(length.mean(1))+.1*np.var(length.std(1))+.2*np.var(np.sort(length,axis=1),axis=0).mean()
    if obj<best:best=obj;chosen=folds
with open('split.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['id','fold','UniProt','CATH_topology','length']);
    for j,group in enumerate(chosen):
        for k in sorted(group):w.writerow([k,j,META[k]['UniProt'],st[k] if st[k]!=k else '-',META[k]['length']])
print(chosen)
