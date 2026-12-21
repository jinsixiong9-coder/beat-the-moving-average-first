"""Verify a Colab transfer and refuse any collision with frozen CPU results."""
from pathlib import Path
import hashlib, sys, io, zipfile, json
ROOT=Path(__file__).resolve().parent
blob=Path(sys.argv[1]).read_bytes()
assert hashlib.sha256(blob).hexdigest()==sys.argv[2]
with zipfile.ZipFile(io.BytesIO(blob)) as z:
    assert set(z.namelist())=={'lad_control.py','tables/lad_weights.csv','tables/lad_scores.csv','tables/lad.json','completion_GPU.zip'}
    files={k:z.read(k) for k in z.namelist()}
with zipfile.ZipFile(io.BytesIO(files.pop('completion_GPU.zip'))) as z:
    manifest=json.loads(z.read('tables/gpu.json'))['files']
    assert set(z.namelist())==set(manifest)|{'tables/gpu.json','tables/frozen_full_scores.csv'}
    for k in z.namelist():
        data=z.read(k)
        if k in manifest:assert k.startswith('runs/') and hashlib.sha256(data).hexdigest()==manifest[k]
        files[k]=data
for k in files:
    p=ROOT/k
    assert ROOT in p.resolve().parents and (not p.exists() or p.read_bytes()==files[k]), k
for k,content in files.items():
    p=ROOT/k;p.parent.mkdir(exist_ok=True,parents=True)
    if not p.exists():p.write_bytes(content)
print(len(files),'validated; no files overwritten')
