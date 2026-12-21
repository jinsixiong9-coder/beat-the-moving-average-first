"""Optional check against a second XTC reader on the shortest and longest new entries.
Usage: python3 crosscheck.py DIRECTORY_WITH_ATLAS_ZIPS (biotraj 1.2.2). No network.
"""
import sys, tempfile, shutil
from cohort import *
import biotraj

def reference(path,code):
    records=[]
    with zipfile.ZipFile(path) as z:
        atoms=[s for s in z.read(code+'.pdb').decode('ascii').splitlines() if s.startswith(('ATOM  ','HETATM'))]
        indices=np.array([i for i,s in enumerate(atoms) if s[12:16].strip()=='CA'],dtype=int)
        n=int(META[code]['length']); assert len(indices)==n
        m=np.zeros((n,3),dtype=np.float64)
        for j,g in enumerate(np.array_split(np.arange(n),3)):m[g,j]=1/len(g)
        matrix=m@np.array([[1.,0.,1.],[-1.,1.,0.],[0.,-1.,-1.]])
        for r in (1,2,3):
            with tempfile.TemporaryDirectory() as tmp:
                out=Path(tmp)/'read.xtc'
                with z.open(f'{code}_prod_R{r}_fit.xtc') as stream,out.open('wb') as fp:shutil.copyfileobj(stream,fp)
                with biotraj.XTCTrajectoryFile(str(out),'r') as reader:
                    xyz,t,_,_=reader.read(atom_indices=indices)
                assert np.array_equal(t,np.arange(0,100001,10))
                x=xyz[1:].astype(np.float64)*10.
                delta=np.einsum('fij,ik->fkj',x,matrix)
                records.append(np.sqrt((delta**2).sum(-1)))
    return np.array(records)

if __name__=='__main__':
    result={}
    for k in (NEW[0],NEW[-1]):
        p=Path(sys.argv[1])/(k+'.zip')
        with zipfile.ZipFile(which(k)) as z:d,info=loadsignals(k,z)
        assert sha(p.read_bytes())==info['zip_sha256']
        other=reference(p,k);err=abs(d-other)
        assert err.max()<1e-10 and err.shape==(3,10000,3)
        result[k]=dict(n_values=int(err.size),max_error_A=float(err.max()),zip_sha256=info['zip_sha256'])
        print(k,result[k])
    Path('crosscheck.json').write_text(json.dumps(result,indent=2))
