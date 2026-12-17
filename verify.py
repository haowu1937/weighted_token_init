import json,sys,hashlib
from pathlib import Path
import numpy as np
from prepare import digest
from experiment import PILOT,ALL,STEPS
def verify(d,mode):
    cfg=json.loads((d/'config.json').read_text())
    q=np.load(d/'queries.npz')
    s=np.load(d/'sid.npz')
    C=s['C']
    assert (C.sum((1,2))==s['b']).all()
    for a in ('old','new'):
        assert len(np.unique(s[a]@(cfg['k']**np.arange(3,-1,-1))))==len(s['new'])
    summary={}
    for m in (ALL if mode=='full' else PILOT):
        steps=[7000] if m=='full' else [0,5] if mode=='smoke' else STEPS[:5] if mode=='pilot' else STEPS
        obj=json.loads((d/(m+'.json')).read_text())
        rank=np.load(d/(m+'.npz'))
        for step in steps:
            row=obj[str(step)]
            for split in ['val','future']:
                v=row[split]
                r=rank[split+'_rank'+str(step)]
                y=q[split+'_target']
                ok=y<=len(s['new'])
                assert len(r)==len(y)==v['queries'] and v['encodable']==ok.sum()
                assert np.all(r[~ok]==21) and r.min()>=1 and r.max()<=21
                assert len(v['ce'])==4 and np.isfinite(v['ce']).all()
                for k in (10,20):
                    for key,x in [('r',r<=k),('n',(r<=k)/np.log2(1+r.astype(float)))]:
                        assert abs(x.mean()-v[key+str(k)])<1e-10
                        assert abs(x[ok].mean()-v['common_'+key+str(k)])<1e-10
        summary[m]={t:obj[str(t)] for t in steps}
    return dict(config=cfg,base_items=int(s['b']),update_items=len(s['new']),metrics=summary)
if __name__=='__main__':
    mode=sys.argv[1]
    result={}
    files={}
    for p in sys.argv[2:]:
        d=Path(p)
        result[d.name]=verify(d,mode)
        for f in d.iterdir():
            if f.is_file() and f.suffix in ('.npz','.pt','.json'):
                files[str(f)]={'sha256':digest(f),'bytes':f.stat().st_size}
    (Path(__import__('os').environ.get('WTI_EXPORT','/tmp'))/'verified.json').write_text(json.dumps(result,allow_nan=False))
    (Path(__import__('os').environ.get('WTI_EXPORT','/tmp'))/'artifacts.json').write_text(json.dumps(files))
    print('verified',list(result))
