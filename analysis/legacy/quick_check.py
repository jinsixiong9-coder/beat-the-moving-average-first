"""Plain Python checks of saved test rows, without NumPy, PyTorch, or web access."""
import csv,json,hashlib,sys,math
from pathlib import Path
from statistics import mean

def read(p):
    with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
if Path('SHA256SUMS').is_file() and '--tables-only' not in sys.argv:
    for t in Path('SHA256SUMS').read_text().splitlines():
        h,name=t.split('  ',1);assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==h,name
    print('Manifest verified.')
ks=read('split.csv');names=set(r['id'] for r in ks);assert len(names)==len(ks)==32 and len(set(r['UniProt'] for r in ks))==32
for q in range(4):
    spec=json.loads(Path('transfer/%s.json'%q).read_text());a,b,c=map(set,[spec['train'],spec['valid'],spec['test']]);assert len(a)==16 and len(b)==len(c)==8 and a|b|c==names
    assert c=={r['id'] for r in ks if int(r['fold'])==q};top=lambda group:{r['CATH_topology'] for r in ks if r['id'] in group}-{'-'}
    assert not(top(a)&top(b) or top(a)&top(c) or top(b)&top(c))
print('Grouped splits: 4 x (16 train / 8 validation / 8 test) checked.')
matched=read('matched_replica.csv');pairs=read('matched_pairs.csv');tbl=read('ns_by_replica.csv');sp=read('split_demo.csv');assert len(sp)==96
print('100 ps split demo MAE:',{m:round(mean(float(r[m]) for r in sp),5) for m in ['random','past','other','Mean12']})
for h in [100,1000,5000]:
    rows=[r for r in matched if int(r['ps'])==h];assert len(rows)==576
    data={}
    for k in names:
        r0=[r for r in rows if r['id']==k];data[k]={}
        for m in ['A','Equal','Mix','M9','P9','Mix4']:
            tr=[r for r in r0 if r['model']==m];assert sorted(int(r['test']) for r in tr)==[1,2,3];data[k][m]=mean(float(r['mae']) for r in tr)
        for m in ['Mix','A']:
            assert abs(data[k][m]-mean(float(r[m]) for r in tbl if r['id']==k and int(r['ps'])==h and r['regime']=='transfer'))<1.e-8
    for m,b in [('Equal','A'),('Mix','A'),('Mix','Equal'),('M9','Mix'),('P9','Mix')]:
        g=[100*(1-t[m]/t[b]) for t in data.values()];wins=sum(v>0 for v in g);p=next(r for r in pairs if r['ps']==str(h) and r['model']==m and r['reference']==b and r['mode']=='mae');assert abs(mean(g)-float(p['gain']))<1e-10 and wins==int(p['wins'])
        print(f'{h:4} ps  {m:6} vs {b:6}   {mean(g):+6.2f}%   {wins:2}/32')
print('Saved test rows and reported means agree.')
