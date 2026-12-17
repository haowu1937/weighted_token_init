import numpy as np
from scipy.sparse import csr_matrix
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import MiniBatchKMeans
import torch

def features(u,i,seed):
    # Fixed random projection of the binary item x user matrix.
    x=csr_matrix((np.ones(len(i),np.float32),(i-1,u)))
    x.sum_duplicates()
    x.data.fill(1)
    rng=np.random.default_rng(seed)
    v=x@rng.standard_normal((x.shape[1],32),dtype=np.float32)
    v/=np.linalg.norm(v,axis=1,keepdims=True).clip(min=1e-8)
    # Stable item component separates singletons from the same user.
    v+=.07*np.random.default_rng(seed+100).standard_normal(v.shape,dtype=np.float32)
    return v/np.linalg.norm(v,axis=1,keepdims=True).clip(min=1e-8)

def rq(x,k,seed,books=None):
    out=[]
    fitted=[]
    for j in range(3):
        model=MiniBatchKMeans(n_clusters=k,n_init=1,batch_size=2048,max_iter=12,
                              random_state=seed+j,compute_labels=False)
        if books is None:
            rng=np.random.default_rng(seed+j)
            model.fit(x if len(x)<80000 else x[rng.choice(len(x),80000,replace=False)])
            c=model.cluster_centers_
        else:
            c=books[j]
        fitted.append(c)
        idx=np.concatenate([(2*(z@c.T)-(c*c).sum(1)).argmax(1) for z in np.array_split(x,1+len(x)//8192)])
        x=x-c[idx]
        out.append(idx)
    return np.stack(out,1),np.stack(fitted)

def suffix(s,k):
    assert len(s)<=k**4
    key=s@np.array([k*k,k,1])
    ix=np.argsort(key,kind='stable')
    rank=np.arange(len(key))
    order=rank-np.maximum.accumulate(np.where(np.r_[True,np.diff(key[ix])!=0],rank,0))
    if order.max()>=k:
        # Append-only overflow. Keep every earlier address fixed, first try
        # the next third token under this prefix, then advance the prefix.
        occupied={}
        result=np.empty((len(s),4),np.int64)
        for i,v in enumerate(key.tolist()):
            while occupied.get(v,0)>=k:
                v=(v+1)%(k**3)
            n=occupied.get(v,0)
            result[i]=[v//(k*k),v//k%k,v%k,n]
            occupied[v]=n+1
        return result
    return np.column_stack((s,order[np.argsort(ix)]))

def prepare(d,k,seed):
    vs=[]
    for t in (0,1):
        m=d['part']<=t
        vs.append(features(d['u'][m],d['i'][m],seed))
    b=len(vs[0])
    base,cb=rq(vs[0],k,seed)
    add,_=rq(vs[1][b:],k,seed,cb) if len(vs[1])>b else (base[:0],None)
    new,cn=rq(vs[1],k,seed+1000)
    old=suffix(np.vstack((base,add)),k)
    new=suffix(new,k)
    counts=np.stack([np.bincount(a*k+c,minlength=k*k).reshape(k,k) for a,c in zip(old[:b].T,new[:b].T)])
    assert np.all(counts.sum((1,2))==b)
    return dict(old=old,new=new,b=b,C=counts,base_books=cb,new_books=cn)

def mapping(C,method):
    N=C.sum(1)
    W=C/N[:,None,:].clip(min=1)
    relabel=np.tile(np.arange(C.shape[-1]),(len(C),1))
    if method=='hungarian':
        for j,c in enumerate(C):
            a,b=linear_sum_assignment(-c)
            relabel[j,b]=a
    elif method=='max':
        W=np.eye(C.shape[-1])[C.argmax(1)].transpose(0,2,1)*(N[:,None,:]>0)
    elif method=='uniform':
        W=(C>0)/(C>0).sum(1,keepdims=True).clip(min=1)
    return W,relabel

@torch.no_grad()
def transfer(model,random_model,s,method):
    if method=='old':
        return s['old']
    if method in ('new','full'):
        return s['new']
    assert method in ('hungarian','max','uniform','weighted','norm')
    C=s['C']
    w,r=mapping(C,method)
    W=torch.as_tensor(w.transpose(0,2,1),dtype=model.E.dtype,device=model.E.device)
    missing=torch.as_tensor(C.sum(1)==0,device=W.device)
    idx=torch.as_tensor(r,device=W.device)
    levels=torch.arange(len(C),device=W.device)[:,None]
    seen=set()
    for name in ('E','O','bias'):
        p=getattr(model,name,None)
        if p is None or p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())
        src=p.reshape(*missing.shape,-1)
        if method=='hungarian':
            z=src[levels,idx]
        else:
            z=W@src
            if method=='norm' and name!='bias':
                target=W@src.norm(dim=-1,keepdim=True)
                n=z.norm(dim=-1,keepdim=True)
                z=torch.where(n>0,z*(target/n.clamp_min(1e-30)),z)
        z[missing]=getattr(random_model,name).reshape_as(src)[missing]
        src[levels,idx]=z
    return r[np.arange(len(C)),s['new']]

def masks(sid,k,device):
    key=sid@np.array([k*k,k,1,0])
    counts=np.bincount(key,minlength=k**3)
    def T(x):
        return torch.as_tensor(x,device=device)
    # Compact last layer: prefix -> occupied-row index -> suffix-to-item array.
    rows=np.flatnonzero(counts)
    node=np.zeros(len(counts),np.int32)
    node[rows]=np.arange(1,len(rows)+1)
    leaf=np.zeros((len(rows)+1,k),np.int32)
    leaf[node[key],sid[:,-1]]=np.arange(1,len(sid)+1)
    assert np.count_nonzero(leaf)==len(sid)
    occ=counts.reshape(k,k,k)>0
    return [T(occ.any((1,2))[None]),T(occ.any(2)),T(occ.reshape(-1,k)),T(node),T(leaf)]
