"""Descriptive caliper check with fixed purity bins. No extra model fitting."""
import numpy as np
from analyze import scores,save,DATA,SEEDS
from pathlib import Path

def matches(root=Path('outputs/study'),dest=Path('results')):
    result=[]
    for name in DATA:
        for seed in SEEDS:
            d=root/f'{name}-{seed}'
            s=np.load(d/'sid.npz')
            y=np.load(d/'queries.npz')['future_target']
            ok=y<=len(s['new'])
            for j,c in enumerate(s['C']):
                n=c.sum(0)
                p=c.max(0)/n.clip(min=1)
                tok=s['new'][y[ok]-1,j]
                eligible=(n>0)&(np.bincount(tok,minlength=len(n))>0)
                for hi,lo,comparison in [((p>=.6)&(p<.9),p<.6,'low-medium'),(p>=.9,(p>=.6)&(p<.9),'medium-high')]:
                    # Match each higher-purity token to nearest lower-purity token.
                    # Reuse allowed, ties by token index. Both must have Future queries.
                    a=np.flatnonzero(hi&eligible)
                    b=np.flatnonzero(lo&eligible)
                    pairs=[]
                    for x in a:
                        if not len(b): break
                        z=b[np.argmin(abs(n[b]-n[x]))]
                        if abs(n[z]-n[x])<=.1*n[x]:
                            pairs.append((x,z))
                    for step in (0,2000):
                        v={m:scores(np.load(d/(m+'.npz'))['future_rank'+str(step)])[ok,:2] for m in ['weighted','max','hungarian']}
                        info=dict(dataset=name,seed=seed,position=j+1,step=step,comparison=comparison,
                                  pairs=len(pairs),unique_lower=len(set(z for x,z in pairs)))
                        for m in ('max','hungarian'):
                            delta=v['weighted']-v[m]
                            for k,key in enumerate(['r10','n10']):
                                gaps=[delta[tok==z,k].mean()-delta[tok==x,k].mean() for x,z in pairs]
                                info['change_vs_'+m+'_'+key]=np.mean(gaps) if pairs else None
                        result.append(info)
    save(dest/'matched.csv',result)
if __name__=='__main__':
    matches()
