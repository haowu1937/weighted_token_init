"""Public inputs only. Never write event records to Git."""
import argparse, gzip, hashlib, json, os, urllib.request, shutil
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

def digest(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for buf in iter(lambda: f.read(2**20), b''):
            h.update(buf)
    return h.hexdigest()

def files(name, root, download=False):
    for line in Path(__file__).with_name('checksums.txt').read_text().splitlines():
        sha, file = line.split()
        rel = file[5:]
        if not rel.startswith(name):
            continue
        p = root / rel
        if not p.exists() and download:
            p.parent.mkdir(parents=True, exist_ok=True)
            url = dict(beauty='https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Beauty_5.json.gz',
                       vk='https://huggingface.co/datasets/deepvk/VK-LSVD/resolve/main/subsamples/ur0.01_ir0.01/train/week_'+p.name,
                       yambda='https://huggingface.co/datasets/yandex/yambda/resolve/main/flat/50m/listens.parquet')[name]
            tmp = p.with_suffix('.partial')
            with urllib.request.urlopen(url,timeout=180) as src, open(tmp,'wb') as dst:
                shutil.copyfileobj(src,dst)
            if digest(tmp)!=sha:
                raise ValueError('download checksum '+rel)
            tmp.replace(p)
        if digest(p)!=sha:
            raise ValueError('input checksum '+rel)
        yield p

def events(name,root):
    ps=list(files(name,root))
    if name=='beauty':
        ids,users={},{}
        rows=[]
        with gzip.open(ps[0],'rt') as f:
            for line in f:
                r=json.loads(line)
                rows.append((users.setdefault(r['reviewerID'],len(users)), ids.setdefault(r['asin'],len(ids)),r['unixReviewTime']))
        return np.asarray(rows,np.int32).T
    blocks=[]
    for week,p in enumerate(ps):
        for chunk in pq.ParquetFile(p).iter_batches(250000,columns=(['user_id','item_id','timespent'] if name=='vk' else ['uid','item_id','timestamp','played_ratio_pct'])):
            cols=[v.to_numpy() for v in chunk.columns]
            take=cols[-1]>(15 if name=='vk' else 49)
            t=np.full(take.sum(),week) if name=='vk' else cols[2][take]
            blocks.append(np.array([cols[0][take],cols[1][take],t],np.int32))
    return np.concatenate(blocks,axis=1)

def build(name,root):
    u,i,t=events(name,root)
    # Ties are indivisible. Source order only breaks ties in finished history blocks.
    cuts=np.array([14,18,19]) if name=='vk' else np.quantile(t,[.6,.78,.8],method='inverted_cdf')
    assert len(set(cuts))==3
    order=np.lexsort((t,u))
    u,i,t=[x[order] for x in (u,i,t)]
    del order
    u=np.unique(u,return_inverse=True)[1].astype(np.int32)
    # Use an append-only registry so unseen items cannot affect training coordinates.
    ids,first,inv=np.unique(i,return_index=True,return_inverse=True)
    earliest=np.full(len(ids),np.iinfo(np.int32).max,np.int32)
    np.minimum.at(earliest,inv,t)
    reg=np.argsort(earliest,kind='stable')
    i=(np.argsort(reg).astype(np.int32)[inv]+1)
    del inv,first,ids,reg
    a=np.arange(len(t),dtype=np.int32)
    starts=np.maximum.accumulate(np.where(np.r_[True,u[1:]!=u[:-1]],a,0))
    prev=np.maximum.accumulate(np.where(np.r_[True,(u[1:]!=u[:-1])|(t[1:]!=t[:-1])],a,0))
    length=np.minimum(prev-starts,10).astype(np.int8)
    del starts,a
    part=np.searchsorted(cuts,t).astype(np.int8)
    out=root/(name+'.npz')
    print(name,cuts, np.bincount(part),np.bincount(part[length>0]),[int((earliest<=x).sum()) for x in cuts],flush=True)
    with open(out.with_suffix('.tmp'),'wb') as f:
        np.savez(f,u=u,i=i,t=t,part=part,prev=prev,length=length,cuts=cuts)
    out.with_suffix('.tmp').replace(out)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('names',nargs='+',choices=['beauty','vk','yambda'])
    p.add_argument('--root',type=Path,default=Path('data'))
    p.add_argument('--download',action='store_true')
    a=p.parse_args()
    for name in a.names:
        if a.download:
            list(files(name,a.root,True))
        build(name,a.root)
