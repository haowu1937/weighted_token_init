import sys,json,torch,numpy as np
from pathlib import Path
from prepare import digest
summary,artifacts={},{}
for p in sys.argv[1:]:
    d=Path(p)
    x=torch.load(d/'base.pt',weights_only=False,map_location='cpu')
    assert x['step']==5000 and all(torch.isfinite(v).all() for v in x['model'].values())
    s=np.load(d/'sid.npz')
    assert np.all(s['C'].sum((1,2))==s['b'])
    summary[d.name]=dict(steps=x['step'],seconds=x['seconds'],base=int(s['b']),update=len(s['new']))
    for f in (d/'base.pt',d/'sid.npz',d/'config.json'):
        artifacts[str(f)]=dict(sha256=digest(f),bytes=f.stat().st_size)
print(summary)
Path('/tmp/basechecked.json').write_text(json.dumps(summary))
Path('/tmp/basefiles.json').write_text(json.dumps(artifacts))
