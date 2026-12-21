"""Build a portable, non-identifying Colab transfer from frozen numeric data and saved fits.
Only CPU-completed work in the handover inventory is admitted, even after merging.
No training or prediction is performed here. Run from analysis/ with an output path.
"""
from pathlib import Path
import hashlib,zipfile,sys,os,json,io,itertools
root=Path(__file__).resolve().parent
out=Path(sys.argv[1]).resolve();os.chdir(root/'legacy');sys.path.insert(0,str(Path.cwd()))
from util import NEW,PANEL,get,np,which,read
import csv
snap=root/'tables'/'handover_sha256.csv'
if not snap.exists():
    with snap.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['file','sha256'])
        for p in sorted((root/'runs').glob('*/*')):
            if p.suffix in ('.npz','.csv'):w.writerow([p.relative_to(root).as_posix(),hashlib.sha256(p.read_bytes()).hexdigest()])
inv={r['file']:r['sha256'] for r in read(snap)}
for key,sha in inv.items():assert hashlib.sha256((root/key).read_bytes()).hexdigest()==sha,key
with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
    for name in ('gpu_resume.py','legacy/cohort.py','legacy/util.py','legacy/models.py','legacy/audit.py','legacy/split.csv','legacy/panel.csv','tables/handover_sha256.csv'):
        z.write(root/name,name)
    for code in PANEL:
        buf=io.BytesIO();np.save(buf,get(code));z.writestr(f'signals/{code}.npy',buf.getvalue())
    # Transfer validation curves to select update counts, not test error summaries.
    for key in inv:
        if not key.endswith('.npz') or not key.startswith(('runs/primary/','runs/dual_delta/')):continue
        if key.rsplit('_',2)[0]+'.csv' not in inv:
            z.write(root/key,key)
        elif key.startswith('runs/primary/'):
            with np.load(root/key) as a:
                b=io.BytesIO();np.savez(b,validation=a['validation']);z.writestr(key,b.getvalue())
    # Frozen original nets for previously unreported squared error; no re-fitting.
    with zipfile.ZipFile(which(NEW[0])) as prev:
        for code in NEW:
            for role in map(''.join,itertools.permutations('123')):
                for k in 'MP':
                    name=f'{code}/{role}_{k}.npz';z.writestr('frozen/one/'+name,prev.read(name))
            for p in sorted(Path('dual').glob(code+'_*.npz')):z.write(p,'frozen/two/'+p.name)
print(out.stat().st_size,hashlib.sha256(out.read_bytes()).hexdigest())
