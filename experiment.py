import os, json, time, argparse, copy, hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sid import prepare,transfer,masks
from prepare import digest

PILOT=['hungarian','max','weighted','norm']
ALL=PILOT+['old','new','uniform','full']
STEPS=[0,100,500,1000,2000,5000]
K={'beauty':64,'vk':96,'yambda':192}
def atomic(path,obj):
    tmp=path.with_suffix('.partial')
    if path.suffix=='.json':
        tmp.write_text(json.dumps(obj,allow_nan=False))
    elif path.suffix=='.npz':
        with open(tmp,'wb') as f:
            np.savez(f,**obj)
    else:
        torch.save(obj,tmp)
    tmp.replace(path)

class GR(nn.Module):
    """Recency-weighted history encoder and autoregressive residual MLP decoder."""
    def __init__(self,k,h=32):
        super().__init__()
        self.k=k
        self.E=nn.Parameter(torch.randn(4,k,h)*.15)
        self.O=nn.Parameter(torch.randn(4,k,h)*.15)
        self.bias=nn.Parameter(torch.zeros(4,k))
        self.encoder=nn.Linear(h,h)
        self.decoder=nn.Linear(h,h)
        self.register_buffer('weights',torch.tensor([.8**j for j in range(10)])[:,None])
        self.register_buffer('pos',torch.arange(4))
    def history(self,x):
        tok=self.E[self.pos,x.clamp_min(0)].sum(2)
        return self.encoder((tok*self.weights*(x[:,:,:1]>=0)).sum(1))
    def forward(self,x,y):
        c=self.history(x)
        prefix=self.E[self.pos[:3],y[:,:3]].cumsum(1)
        z=F.pad(prefix,(0,0,1,0))+c[:,None,:]
        state=torch.tanh(self.decoder(z))
        return torch.bmm(state.transpose(0,1),self.O.transpose(1,2)).transpose(0,1)+self.bias
    def beam(self,x,trie,width=20):
        z=self.history(x)[:,None,:]
        score=z.new_zeros((len(x),1))
        key=score.long()
        batch=torch.arange(len(x),device=x.device)[:,None]
        for j in range(4):
            logits=torch.tanh(self.decoder(z))@self.O[j].T+self.bias[j]
            if j<3:
                valid=trie[j][key]
            else:
                leaf=trie[4][trie[3][key].long()]
                valid=leaf>0
            logp=logits.log_softmax(-1).masked_fill(~valid,-torch.inf)
            score,idx=(logp+score[:,:,None]).flatten(1).topk(width,1)
            parent,tok=idx//self.k,idx%self.k
            if j==3:
                return leaf[batch,parent,tok].masked_fill(~score.isfinite(),0)
            z=z[batch,parent]+self.E[j,tok]
            key=key[batch,parent]*self.k+tok

def rows(d,ids):
    r=np.arange(10)
    hist=np.where(r<d['length'][ids,None],d['i'][d['prev'][ids,None]-1-r],0)
    return np.column_stack((hist,d['i'][ids]))

def encode(a,sid,device):
    idx=torch.as_tensor(a.astype('int64'),device=device)
    lookup=torch.as_tensor(np.vstack((np.full((1,4),-1),sid)),device=device)
    idx[idx>len(sid)]=0
    return lookup[idx]

@torch.no_grad()
def evaluate(model,trie,ev,device):
    pred,ce=[],[]
    for b in ev.split(128):
        x,y=b[:,:-1],b[:,-1]
        pred.append(model.beam(x,trie).cpu().numpy())
        ce.append(F.cross_entropy(model(x,y).transpose(1,2),y,ignore_index=-1,reduction='none').cpu().numpy())
    return np.concatenate(pred),np.concatenate(ce)

def measure(model,sid,queries,device,k):
    trie=masks(sid,k,device)
    result={}
    for split,(a,uid) in queries.items():
        pred,ce=evaluate(model,trie,encode(a,sid,device),device)
        target=a[:,-1]
        ok=target<=len(sid)
        rank=np.where(pred==target[:,None],np.arange(1,21),21).min(1)
        stat=dict(queries=len(ok),encodable=int(ok.sum()),ce=ce[ok].mean(0).tolist())
        for cutoff in (10,20):
            hit=(rank<=cutoff)
            for name,m in [('r',hit),('n',hit/np.log2(1+rank))]:
                stat[name+str(cutoff)]=float(m.mean())
                stat['common_'+name+str(cutoff)]=float(m[ok].mean())
        result[split]=stat
        result[split+'_rank']=rank.astype(np.uint8)
    return result

def train(model,sid,d,train_ids,queries,seed,path,steps,device,method,bs):
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01,foreach=True)
    stats={}
    done=0
    elapsed=0.
    # Fixed local RNG per training phase. Resume by regenerating the same index stream.
    rng=np.random.default_rng(seed)
    stream=train_ids[rng.integers(len(train_ids),size=(max(steps),bs))]
    if path.exists():
        state=torch.load(path,map_location=device,weights_only=False)
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        done,stats,elapsed=state['step'],state['stats'],state['seconds']
        if done>=max(steps):
            return stats
    for end in steps:
        if end<done or end in stats:
            continue
        while done<end:
            stop=min(end,done+500)
            start=time.monotonic()
            data=encode(rows(d,stream[done:stop].ravel()),sid,device)
            for batch in data.split(bs):
                y=batch[:,-1]
                logits=model(batch[:,:-1],y)
                loss=F.cross_entropy(logits.flatten(0,1),y.flatten())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            elapsed+=time.monotonic()-start
            done=stop
            if stop<end:
                atomic(path,dict(model=model.state_dict(),optimizer=opt.state_dict(),step=done,stats=stats,seconds=elapsed))
        v=measure(model,sid,queries,device,model.k) if queries else {}
        v.update(seconds=elapsed,E_norm=float(model.E.detach().norm(dim=-1).mean()),O_norm=float(model.O.detach().norm(dim=-1).mean()))
        stats[end]=v
        print(path.parent.name,method,end,round(elapsed,2),v.get('future',{}).get('r10'),flush=True)
        atomic(path,dict(model=model.state_dict(),optimizer=opt.state_dict(),step=done,stats=stats,seconds=elapsed))
    return stats

def run(name,seed,root,out,mode,device,limit=4096,bs=32):
    dest=out/(name+'-'+str(seed))
    dest.mkdir(parents=True,exist_ok=True)
    smoke=mode=='smoke'
    k=K[name]
    torch.manual_seed(seed)
    d=dict(np.load(root/(name+'.npz')))
    valid=d['length']>0
    parts=[np.flatnonzero(valid&(d['part']==j)) for j in range(4)]
    queries={}
    for j,key in [(2,'val'),(3,'future')]:
        size=min(len(parts[j]),128 if smoke else (limit if j==3 else limit//2))
        ids=np.random.default_rng(117+j).choice(parts[j],size,replace=False)
        queries[key]=(rows(d,ids),d['u'][ids])
    cfg=dict(dataset=name,seed=seed,bs=bs,k=k,cuts=d['cuts'].tolist(),parts=list(map(len,parts)),limit=limit,
             smoke=smoke,data_sha=digest(root/(name+'.npz')),device=device)
    identity=dest/'config.json'
    if identity.exists():
        assert json.loads(identity.read_text())==cfg
    else:
        atomic(identity,cfg)
    sp=dest/'sid.npz'
    if not sp.exists():
        atomic(sp,prepare(d,k,seed))
    s=dict(np.load(sp))
    base=GR(k).to(device)
    train(base,s['old'][:int(s['b'])],d,parts[0],{},seed+1,dest/'base.pt',[10 if smoke else 5000],device,'base',bs)
    if mode=='base':
        return
    random_model=GR(k).to(device)
    atomic(dest/'queries.npz',{key+suffix:x for key,(a,u) in queries.items() for suffix,x in [('_target',a[:,-1]),('_user',u)]})
    for method in (ALL if mode=='full' else PILOT):
        m=copy.deepcopy(base if method!='full' else random_model)
        sid=transfer(m,random_model,s,method)
        steps=[0,5] if smoke else STEPS[:5] if mode=='pilot' else STEPS
        train_ids=parts[1]
        if method=='full':
            train_ids=np.concatenate(parts[:2])
            steps=[7000]
        stats=train(m,sid,d,train_ids,queries,seed+2,dest/(method+'.pt'),steps,device,method,bs)
        atomic(dest/(method+'.json'),{t:{k:v for k,v in x.items() if not k.endswith('_rank')} for t,x in stats.items()})
        atomic(dest/(method+'.npz'),{key+str(t):v for t,x in stats.items() for key,v in x.items() if key.endswith('_rank')})

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('data'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--mode',choices=['base','smoke','pilot','full'],required=True)
    p.add_argument('--names',nargs='+',choices=list(K),default=list(K))
    p.add_argument('--seeds',type=int,nargs='+',default=[2026])
    p.add_argument('--limit',type=int,default=4096)
    p.add_argument('--device',default='cpu')
    a=p.parse_args()
    torch.set_num_threads(1)
    for seed in a.seeds:
        for name in a.names:
            run(name,seed,a.root,a.out,a.mode,a.device,a.limit)
