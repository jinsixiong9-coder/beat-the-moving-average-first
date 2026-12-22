"""Resume incomplete training fits only. No change to model, optimum or acceptance threshold."""
import influence as m
import experiment as e
from pathlib import Path
p=Path('solver_events.json')
log=m.read(p) if p.exists() else dict(start=m.stamp(),script=m.sha(Path(__file__).read_bytes()),events=[],already_done=sorted(a.stem for a in m.ROOT.glob('*.npz')))
base=e.minimize
# On a failed numerical certificate only, tighten SLSQP ftol, keeping the uniform start.
def solve(w,y,l1):
    for tol in [1e-14,1e-15,1e-16]:
        def exact(*args,**kw):
            kw['options']=dict(kw['options'],ftol=tol)
            return base(*args,**kw)
        e.minimize=exact
        try:
            ans=e.simplex(w,y,l1)
        except AssertionError as err:
            log['events'].append(dict(utc=m.stamp(),failed=str(err),ftol=tol,l1=l1,done=len(list(m.ROOT.glob('*.npz')))))
            print('RETRY',log['events'][-1],flush=True)
        else:
            if tol<1e-14:
                log['events'].append(dict(utc=m.stamp(),passed=ans[1],ftol=tol,l1=l1,done=len(list(m.ROOT.glob('*.npz')))))
                print('SOLVED',log['events'][-1],flush=True)
            return ans
        finally:e.minimize=base
    raise AssertionError('No certified solution; do not score')
m.simplex=solve
try: m.run()
finally: m.save(p,log)
