"""Recompute paired effects from private rank arrays, export only aggregates."""
from pathlib import Path
import csv, json, argparse
import torch
import numpy as np
from experiment import GR,STEPS,ALL
from sid import transfer
from verify import verify
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

METRICS=['r10','n10','r20','n20']
DATA={'beauty':'Amazon Beauty','vk':'VK-LSVD','yambda':'Yambda'}
LABELS={'old':'FT-old','new':'FT-new','hungarian':'Hungarian','max':'Max Overlap','uniform':'Uniform','weighted':'Weighted','norm':'Norm-preserving','full':'Full retraining'}
SEEDS=[2026,2027,2028]
PAIRS=[('weighted','hungarian'),('max','hungarian'),('weighted','max'),('weighted','uniform'),('norm','weighted'),('norm','hungarian'),('norm','max'),('weighted','old'),('weighted','new'),('weighted','full')]

def scores(r):
    n=1/np.log2(1+r.astype(float))
    return np.stack([r<=10,(r<=10)*n,r<=20,(r<=20)*n],axis=-1)

def bootstrap(x,users,reps=5000):
    # x: queries x contrasts. Share the same draws across contrasts and seeds.
    _,idx=np.unique(users,return_inverse=True)
    by_user=np.zeros((idx.max()+1,x.shape[1]))
    np.add.at(by_user,idx,x)
    n=np.bincount(idx)
    rng=np.random.default_rng(817)
    draws=[]
    for start in range(0,reps,64):
        sample=rng.integers(len(n),size=(min(64,reps-start),len(n)))
        draws.append(by_user[sample].sum(1)/n[sample].sum(1)[:,None])
    return np.quantile(np.vstack(draws),[.025,.975],axis=0)

def save(path,rows):
    with open(path,'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def auc(obj):
    s=STEPS[:-1]
    y=np.array([obj[t]['future']['r10'] for t in s])
    return float(((y[:-1]+y[1:])*.5*np.diff(s)).sum()/2000)

def groups(d,s,q,ms,seed,name,out):
    base=GR(s['C'].shape[-1])
    state=torch.load(d/'base.pt',weights_only=False,map_location='cpu')
    base.load_state_dict(state['model'])
    y=q['future_target']
    ok=y<=len(s['new'])
    for j,c in enumerate(s['C']):
        size=c.sum(0)
        purity=c.max(0)/size.clip(min=1)
        token=s['new'][y[ok]-1,j]
        level=np.select([size==0,purity>=.9,purity>=.6],['unsupported','high','medium'],'low')
        sizes=np.select([size==0,size<10,size<50,size<200],['0','1-9','10-49','50-199'],'200+')
        ev=dict(dataset=name,seed=seed,position=j+1,unsupported_tokens=int((size==0).sum()),vocab=len(c),
                unsupported_share=float((size==0).mean()),future_encodable=int(ok.sum()),out_of_catalog=int((~ok).sum()),
                future_fraction_all=float((size[token]==0).sum()/len(y)),future_fraction_encodable=float((size[token]==0).mean()))
        for split in ['val','future']:
            a=q[split+'_target']
            z=a[a<=len(s['new'])]
            ev[split+'_unsupported_events']=int((size[s['new'][z-1,j]]==0).sum())
        out['coverage'].append(ev)
        for group in ('unsupported','high','medium','low'):
            for band in ['all','1-9','10-49','50-199','200+']:
                use=(level==group)&((band=='all')|(sizes==band))
                if band!='all' and not use.any():
                    continue
                events=use[token]
                for step in (0,2000):
                    row=dict(dataset=name,seed=seed,position=j+1,purity=group,shared=band,step=step,
                             tokens=int(use.sum()),events=int(events.sum()))
                    for method in ('weighted','max','hungarian'):
                        z=ms[method,step][ok][events]
                        for col,metric in enumerate(METRICS[:2]):
                            row[method+'_'+metric]=float(z[:,col].mean()) if len(z) else None
                    for method in ('max','hungarian'):
                        for metric in METRICS[:2]:
                            row['delta_'+method+'_'+metric]=row['weighted_'+metric]-row[method+'_'+metric] if events.any() else None
                    out['purity'].append(row)
    for method in ('weighted','norm','max','hungarian','uniform'):
        model=GR(base.k)
        model.load_state_dict(base.state_dict())
        # Unsupported rows are deliberately excluded here.
        transfer(model,GR(base.k),s,method)
        from sid import mapping
        _,r=mapping(s['C'],method)
        for j,c in enumerate(s['C']):
            keep=c.sum(0)>0
            row=dict(dataset=name,seed=seed,method=method,position=j+1,supported=int(keep.sum()))
            for param in ('E','O'):
                n=getattr(model,param).detach()[j,r[j,keep]].norm(dim=-1).numpy()
                row[param+'_mean']=float(n.mean())
                row[param+'_median']=float(np.median(n))
            out['norms'].append(row)
    out['cost'].append(dict(dataset=name,seed=seed,method='base',steps=5000,seconds=state['seconds']))

def analyze(root,output):
    output.mkdir(exist_ok=True,parents=True)
    out={x:[] for x in ('coverage','purity','norms','cost','recovery','curves','effects','means','cohorts')}
    fig,axes=plt.subplots(3,2,figsize=(10,9),sharex=True)
    for line,(name,title) in enumerate(DATA.items()):
        vectors=[]
        common=[]
        runs=[]
        users=targets=None
        for seed in SEEDS:
            d=root/f'{name}-{seed}'
            info=verify(d,'full')
            s=dict(np.load(d/'sid.npz'))
            q=dict(np.load(d/'queries.npz'))
            if users is None:
                users,targets=q['future_user'],q['future_target']
                ok=targets<=len(s['new'])
                out['cohorts'].append(dict(dataset=name,queries=len(ok),users=len(np.unique(users)),encodable=int(ok.sum()),
                                           base_items=int(s['b']),update_items=len(s['new']),candidate_coverage=1.0))
            assert np.array_equal(users,q['future_user']) and np.array_equal(targets,q['future_target'])
            objs=info['metrics']
            ref=objs['hungarian'][2000]['val']['r10']
            ms={}
            for method,obj in objs.items():
                with np.load(d/(method+'.npz')) as ranks:
                    for step,v in obj.items():
                        ms[method,step]=scores(ranks['future_rank'+str(step)])
                        for split in ('val','future'):
                            st=v[split]
                            out['curves'].append(dict(dataset=name,seed=seed,method=method,step=step,split=split,
                              **{k:x for k,x in st.items() if k!='ce'},**{'ce'+str(j+1):x for j,x in enumerate(st['ce'])},
                              E_norm=v['E_norm'],O_norm=v['O_norm']))
                last=max(obj)
                out['cost'].append(dict(dataset=name,seed=seed,method=method,steps=last,seconds=obj[last]['seconds']))
                if method!='full':
                    first=next((step for step,v in obj.items() if v['val']['r10']>=ref),'unreached')
                    out['recovery'].append(dict(dataset=name,seed=seed,method=method,auc=auc(obj),val_threshold=ref,first_step=first))
            groups(d,s,q,ms,seed,name,out)
            runs.append(objs)
            diffs=[]
            for a,b in PAIRS:
                diffs.append(ms[a,2000]-ms[b,7000 if b=='full' else 2000])
            vectors.append(np.concatenate(diffs,axis=1))
            common.append(np.concatenate(diffs,axis=1)[ok])
        for denom,values,ids in [('all',vectors,users),('common',common,users[ok])]:
            lo,hi=bootstrap(np.mean(values,axis=0),ids)
            estimates=np.mean(values,axis=1)
            for i,(a,b) in enumerate(PAIRS):
                for j,metric in enumerate(METRICS):
                    idx=i*4+j
                    out['effects'].append(dict(dataset=name,denominator=denom,contrast=a+'-'+b,metric=metric,
                        **{str(s):x for s,x in zip(SEEDS,estimates[:,idx])},mean=estimates[:,idx].mean(),lo=lo[idx],hi=hi[idx]))
        for method in LABELS:
            steps=STEPS if method!='full' else [7000]
            vals=[]
            for step in steps:
                v={k:np.mean([o[method][step]['future'][k] for o in runs]) for k in METRICS+['common_'+m for m in METRICS]}
                vals.append(v)
                out['means'].append(dict(dataset=name,method=method,step=step,**v))
            if method=='full':
                continue
            for col,metric in enumerate(METRICS[:2]):
                ax=axes[line,col]
                ax.plot(steps,[100*v[metric] for v in vals],marker='o',ms=3,
                        lw=2.3 if method=='weighted' else 1.2,label=LABELS[method])
                ax.set_title(title+'  ·  '+['Recall@10','NDCG@10'][col]+' (%)',loc='left',size=11)
                ax.set_ylim(bottom=0)
                ax.spines[['right','top']].set_visible(False)
                ax.grid(axis='y',alpha=.2)
                if line==2:
                    ax.set_xlabel('Fine-tuning steps')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',ncol=4,frameon=False)
    fig.tight_layout(rect=(0,0,1,.93))
    matplotlib.rcParams['svg.fonttype']='none'
    fig.savefig(output/'curves.svg')
    plt.close(fig)
    for key,rows in out.items():
        save(output/(key+'.csv'),rows)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('outputs/study'))
    p.add_argument('--out',type=Path,default=Path('results'))
    a=p.parse_args()
    analyze(a.root,a.out)
