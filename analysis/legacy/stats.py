"""Create all comparison tables from logged GPU scores and CPU baselines.
Positive gain means the candidate has smaller MAE; units are percent, not fractions.
"""
from cohort import *
from itertools import permutations
H=(10,50,100);SEEDS=(11,29,47);MODELS='AMPULH'; FOLDS=[''.join(i) for i in permutations('123')]
PAIRS=('PM','PU','MA','PA','UM','UA','ML','PL','LA','MH','PH','AH','LH')

def write(name,rows):
    with open(name,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def summary(codes,records,baseline,tag):
    n=len(codes); fold={}; seed={}; rev={}; changes={};traj={}; by={};pairs=[]
    for m in MODELS:
        if m in 'HL':
            v=np.array([[[float(baseline[c,f,h][m]) for h in H] for f in FOLDS] for c in codes])
        else:
            def stack(key):return np.array([[records[c]['scores'][f][m][key] for f in FOLDS] for c in codes])
            v=stack('mae')
            if m!='A':
                seed[m]=stack('seed_mae').mean(axis=1)
                rev[m]=stack('reverse').mean(axis=1)
                changes[m]=stack('change').mean(axis=1)
            else:
                expected=np.array([[[float(baseline[c,f,h]['A']) for h in H] for f in FOLDS] for c in codes]);np.testing.assert_allclose(v,expected,atol=1.e-10,rtol=0.)
        assert v.shape==(n,6,3) and np.isfinite(v).all() and v.min()>0
        fold[m]=v;by[m]=v.mean(1);traj[m]=np.stack([v[:,[j for j,f in enumerate(FOLDS) if f[-1]==k]].mean(1) for k in '123'],axis=1)
    idx=np.random.default_rng(20261221).integers(0,n,(50000,n))
    out={};details=[]
    for k in PAIRS:
        c,b=k;d=100*(1-by[c]/by[b]);out[k]=d;diff=by[c]-by[b]
        # One matched resample for each draw. Do not resample windows, runs or predictions.
        for j,h in enumerate(H):
            v=d[:,j];vals=v[idx].mean(1);lo,hi=np.quantile(vals,[.025,.975]);leave=(v.sum()-v)/(n-1)
            s=dict(panel=tag,n=n,ps=h,candidate=c,reference=b,candidate_A=by[c][:,j].mean(),reference_A=by[b][:,j].mean(),delta_A=diff[:,j].mean(),gain_pct=v.mean(),median_pct=np.median(v),win=int((v>0).sum()),loss=int((v<0).sum()),tie=int((v==0).sum()),lo_pct=lo,hi_pct=hi,omit_min_pct=leave.min(),omit_max_pct=leave.max(),min_pct=v.min(),max_pct=v.max(),trajectory_wins=int((traj[c][:,:,j]<traj[b][:,:,j]).sum()))
            if k in ('PM','PU','UM'):
                for a,seed0 in enumerate(SEEDS):s['gain_'+str(seed0)]=100*(1-seed[c][:,a,j]/seed[b][:,a,j]).mean()
            else:
                for seed0 in SEEDS:s['gain_'+str(seed0)]=''
            pairs.append(s)
    for i,c in enumerate(codes):
        for j,h in enumerate(H):
            r=dict(id=c,cohort=META[c]['cohort'],UniProt=META[c]['UniProt'],length=META[c]['length'],ps=h)
            for m in MODELS:r[m+'_A']=by[m][i,j]
            for k in PAIRS:r[k+'_pct']=out[k][i,j]
            for m in 'MPU':
                r[m+'_reverse_A']=rev[m][i,j];r[m+'_change_A']=changes[m][i,j];r[m+'_reverse_penalty_pct']=100*(rev[m][i,j]/by[m][i,j]-1)
            r['winner_MAP']=min('MAP',key=lambda m:by[m][i,j]);r['winner_all']=min(MODELS,key=lambda m:by[m][i,j])
            details.append(r)
    macros=[]
    for j,h in enumerate(H):
        r=dict(panel=tag,n=n,ps=h)
        for m in MODELS:r[m+'_A']=by[m][:,j].mean()
        for m in 'MPU':
            r[m+'_reverse_penalty_pct']=100*(rev[m][:,j]/by[m][:,j]-1).mean();r[m+'_change_A']=changes[m][:,j].mean()
        for m in 'MAP':r['first_MAP_'+m]=sum(r0['winner_MAP']==m and r0['ps']==h for r0 in details)
        for m in MODELS:r['first_all_'+m]=sum(r0['winner_all']==m and r0['ps']==h for r0 in details)
        macros.append(r)
    return pairs,details,macros

def main():
    records={};logs={};groups={'new':NEW,'old':OLD,'all':PANEL}
    for c in ['new','old']:
        logs[c]=loadlog(c);records.update(logs[c]['entries'])
    assert len(records)==32
    for k in ('device','torch','batch','seeds','epochs','parameters'):assert logs['new'][k]==logs['old'][k]
    with open('controls.csv') as f:baseline={(a['id'],a['fold'],int(a['ps'])):a for a in csv.DictReader(f)}
    assert len(baseline)==32*6*3
    for band in dict.fromkeys(META[c]['bin'] for c in NEW):groups['new_'+band]=[k for k in NEW if META[k]['bin']==band]
    pairs=[];macros=[];details=[]
    for tag,codes in groups.items():
        ps,de,ma=summary(codes,records,baseline,tag);pairs+=ps;macros+=ma
        if tag=='all':details=de
        print(tag,'n =',len(codes),' MAE:  M   P   U   A    L    H')
        for r in ma:print(r['ps'],*(f"{r[m+'_A']:.6f}" for m in 'MPUALH'), 'M/P/A first:',*(r['first_MAP_'+m] for m in 'MPA'))
        keys=['PM','PU','MA','PA','ML','PL','LA','MH'] if tag in ('new','all') else ['PM']
        for s in ps:
            code=s['candidate']+s['reference']
            if code not in keys:continue
            print(code,s['ps'],'gain %.4f [%.4f, %.4f] median %.4f wins %d loss %d LOO %.4f %.4f delta %.6f traj %d'%(s['gain_pct'],s['lo_pct'],s['hi_pct'],s['median_pct'],s['win'],s['loss'],s['omit_min_pct'],s['omit_max_pct'],s['delta_A'],s['trajectory_wins']),*(round(s['gain_'+str(a)],4) for a in SEEDS if s['gain_'+str(a)]!=''))
    assert len(details)==96
    write('by_protein.csv',details);write('paired.csv',pairs);write('means.csv',macros)
    print('code| MAE M P U A L | PM PU MA PA')
    for r in details:
        if r['ps']==100:print(r['id'],*(f"{r[m+'_A']:.5f}" for m in 'MPUAL'),*(f"{r[k+'_pct']:+.3f}" for k in ('PM','PU','MA','PA')))
    print('Data verification:',logs['new']['device'],logs['new']['torch'],logs['new']['start'],logs['new']['finish'])
    print('Seconds (new):',sum(v['seconds'] for v in logs['new']['entries'].values()))
    print('Peak change U:',max(s['U']['peak_change'] for v in records.values() for s in v['scores'].values()))
if __name__=='__main__':main()
