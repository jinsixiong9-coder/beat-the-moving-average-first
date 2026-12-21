"""Load the two immutable A100 exports and validate their correspondence with panel.csv."""
import json,csv,hashlib,zipfile,io
from pathlib import Path
import numpy as np
with open('panel.csv',encoding='utf-8') as f:META={r['PDB']:r for r in csv.DictReader(f)}
NEW=[k for k,r in META.items() if r['cohort']=='new']
OLD=[k for k,r in META.items() if r['cohort']=='old']
PANEL=NEW+OLD
assert len(NEW)==24 and len(OLD)==8 and len(set(r['UniProt'] for r in META.values()))==32
ARCHIVES={'new':Path('Expanded_ATLAS_A100.zip'),'old':Path('Temporal_ATLAS_A100.zip')}
def sha(b):return hashlib.sha256(b).hexdigest()
def which(code):return ARCHIVES[META[code]['cohort']]
def loadsignals(code,archive):
    def get(ext):
        name=code+'.'+ext
        return archive.read('signals/'+name) if code in NEW else (Path('original_signals')/name).read_bytes()
    info=json.loads(get('json'));raw=get('npz')
    assert info['series_sha256']==sha(raw) and info['PDB']==code and int(META[code]['length'])==info['length']
    assert len(info['replicas'])==3 and len({r['xtc_sha256'] for r in info['replicas']})==3
    for r in info['replicas']:
        assert r['frames']==10001 and r['used']==10000 and r['time_first']==0 and r['time_last']==100000
        assert 2.4<r['chain_min']<r['chain_max']<5
    with np.load(io.BytesIO(raw),allow_pickle=False) as d:D=d['D']
    assert D.shape==(3,10000,3) and np.isfinite(D).all() and D.min()>0
    assert (D.sum(2)>2*D.max(2)).all()
    return D,info

def loadlog(cohort):
    with zipfile.ZipFile(ARCHIVES[cohort]) as z:
        log=json.loads(z.read('experiment.json'))
    assert not log['failed'] and set(log['entries'])==set(NEW if cohort=='new' else OLD)
    assert log['seeds']==[11,29,47] and log['epochs']==60 and log['batch']==1024
    assert log['parameters']=={'M':5351,'U':5355,'P':5355}
    if cohort=='new':
        assert log['plan']==sha(b''.join(Path(s).read_bytes() for s in ('panel.csv','protocol.md','models.py')))
        assert log['panel']=={k:int(META[k]['length']) for k in NEW}
    else:assert sha(ARCHIVES[cohort].read_bytes())=='fda3bb26aa7b74b35440c35aa2caed987b96a22bcff1c5886d8852c5017e0cfa'
    for a in log['entries'].values():
        assert a['windows']==9979 and sorted(a['scores'])==['123','132','213','231','312','321']
        for s in a['scores'].values():
            assert sorted(s)==['A','M','P','U'] and all(min(s[k]['mae'])>0 for k in s)
    return log
