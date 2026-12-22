"""Beauty Weighted Initialization. Transfer three semantic positions and retain the suffix."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import beauty_run as base

WIDTH = 512
DEPTH = 4
SEMANTIC_DEPTH = 3
PRESERVE = False
HUNGARIAN = False
MAX_NUM = 0
ROUND_METRICS = ['hungarian3','max_num'] + [f'p{i}_sources_max' for i in range(1,4)]
SCORES = [f'{m}@{k}' for m in ['recall','ndcg'] for k in (10,100,500)]
METRICS = SCORES + ['seed','users','targets','catalog','training_steps','loss','shared_items',
                    'beam','delta_hungarian_r10','gpu_peak_mb','weighted_positions',
                    'p4_input_max_abs_change','p4_output_max_abs_change'] + [
    f'p{i}_{key}' for i in range(1,5)
    for key in ('unsupported','target_share','mixed','input_norm','output_norm')]
NORM_METRICS = ['norm_preserving'] + [
    f'p{i}_{name}_{key}' for i in range(1,4) for name in ('input','output')
    for key in ('raw_norm','target_norm','max_norm_error','zero_rows')]


def overlap(old, new, width=WIDTH):
    import numpy as np
    keys = sorted(old.keys() & new.keys())
    assert keys
    def rows(mapping):
        x = np.asarray([mapping[k] for k in keys])
        assert x.shape == (len(keys), DEPTH) and np.issubdtype(x.dtype, np.integer)
        assert np.all(x // width == np.arange(DEPTH))
        return x % width
    before, after = rows(old), rows(new)
    counts = np.zeros((DEPTH,width,width), dtype=np.int64)
    for i in range(DEPTH):
        np.add.at(counts[i], (after[:,i],before[:,i]), 1)
    assert (counts.sum(axis=(1,2)) == len(keys)).all()
    return counts


def truncate(count, k):
    """Keep up to k positive sources, breaking ties by ascending old ID."""
    import numpy as np
    assert 1 <= k <= count.shape[1]
    keep = np.argsort(-count, axis=1, kind='stable')[:, :k]
    result = np.zeros_like(count)
    np.put_along_axis(result, keep, np.take_along_axis(count, keep, axis=1), axis=1)
    return result


def permutation(counts):
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    width = counts.shape[1]
    perm = np.arange(DEPTH * width)
    for i in range(SEMANTIC_DEPTH):
        new, old = linear_sum_assignment(counts[i], maximize=True)
        perm[i*width + new] = i*width + old
    assert np.unique(perm).size == perm.size
    return perm.tolist()


def prepare_hungarian():
    # Compute on the same allowed catalog as weighted initialization.
    perm = permutation(overlap(catalog(8), catalog(9)))
    folder = ROOT/'temp_files/results_beauty/0-9TR_9-10TE/rqvae-collab'
    for name in ('all_clusters_colisionless.json','only_0-8TR_clusters_colisionless.json'):
        data = json.loads((folder/name).read_text())
        aligned = {key:[perm[x] for x in sid] for key,sid in data.items()}
        assert all(aligned[key][-1] == sid[-1] for key,sid in data.items())
        base.dump(folder/('hungarian_to_0-8TR_9-10TE_'+name),aligned)
    base.dump(OUT/'permutation.json',perm)


def mix(count, old, fresh):
    import numpy as np
    n = count.sum(axis=1)
    w = (count / np.maximum(1,n[:,None])).astype(np.float32)
    result = w @ old
    result[n==0] = fresh[n==0]
    assert np.isfinite(result).all()
    return result


def preserve_norm(count, old, averaged):
    """Scale nonzero supported rows to the weighted mean of source L2 norms."""
    import numpy as np
    mass = count.sum(axis=1)
    target = (count @ np.linalg.norm(old.astype(np.float64),axis=1)) / np.maximum(mass,1)
    raw = np.linalg.norm(averaged.astype(np.float64),axis=1)
    active = (mass>0) & (raw>0)
    result = averaged.copy()
    result[active] = averaged[active] * (target[active]/raw[active])[:,None]
    achieved = np.linalg.norm(result.astype(np.float64),axis=1)
    assert np.isfinite(result).all() and np.array_equal(result[~active],averaged[~active])
    assert np.allclose(achieved[active],target[active],rtol=1e-6,atol=1e-8)
    assert np.all((result[active]*averaged[active]).sum(axis=1)>0)
    return result, dict(raw_norm=float(raw.mean()),
                        target_norm=float(np.where(active,target,raw).mean()),
                        max_norm_error=float(np.abs(achieved[active]-target[active]).max(initial=0)),
                        zero_rows=int(((mass>0)&(raw==0)).sum()))


def semantic_rows(counts, source, fresh, preserve=False, report=None, name='input'):
    """Only these slices are written. No averaging or fallback on the suffix."""
    width = counts.shape[1]
    assert counts.shape == (DEPTH,width,width)
    for i in range(SEMANTIC_DEPTH):
        s = slice(i*width,(i+1)*width)
        values = mix(counts[i],source[s],fresh[s])
        if preserve and name!='bias':
            values, audit = preserve_norm(counts[i],source[s],values)
            if report is not None:
                report.update({f'p{i+1}_{name}_{k}':v for k,v in audit.items()})
        yield s, values


def initialize(model, state, data):
    import numpy as np
    import torch
    old, new = catalog(8), catalog(9)
    assert old.keys()==new.keys() and len(old)==11775
    counts = overlap(old,new)
    np.save(OUT/'counts_new_by_old.npy', counts)
    labels = [str(x) for r in data.eval_samples for x in r['label.ids']]
    codes = np.array([new[x] for x in labels]) % WIDTH
    report = dict(shared_items=len(old),weighted_positions=SEMANTIC_DEPTH)
    if MAX_NUM or HUNGARIAN:
        report.update(max_num=MAX_NUM,hungarian3=int(HUNGARIAN),
                      weighted_positions=0 if HUNGARIAN else SEMANTIC_DEPTH)
    if PRESERVE:
        report['norm_preserving']=1
    for i, count in enumerate(counts):
        unsupported = count.sum(axis=1)==0
        report[f'p{i+1}_unsupported'] = float(unsupported.mean())
        report[f'p{i+1}_target_share'] = float(unsupported[codes[:,i]].mean())
        report[f'p{i+1}_mixed'] = int(((count>0).sum(axis=1)>1).sum())
        if i < SEMANTIC_DEPTH and (MAX_NUM or HUNGARIAN):
            if MAX_NUM:
                counts[i] = truncate(count,MAX_NUM)
            report[f'p{i+1}_sources_max'] = 1 if HUNGARIAN else int((counts[i]>0).sum(axis=1).max())
    if MAX_NUM:
        np.save(OUT/'selected_counts.npy', counts[:SEMANTIC_DEPTH])
    inp, head = model.model.get_input_embeddings(), model.model.get_output_embeddings()
    params = [('input',inp.weight),('output',head.weight)]
    if head.bias is not None:
        params.append(('bias',head.bias))
    size = SEMANTIC_DEPTH*WIDTH
    fresh = {id(p):p[:size].detach().cpu().clone().numpy() for _,p in params}
    model.load_state_dict(state,strict=True)
    suffix = slice(size,DEPTH*WIDTH)
    original = {id(p):p[suffix].detach().clone() for _,p in params}
    updated = set()
    with torch.no_grad():
        for name,p in params:
            if HUNGARIAN:
                # The data loader already applied the bijection. Reuse all rows.
                updated.add(id(p))
            elif id(p) not in updated:
                source = p[:size].detach().cpu().numpy().copy()
                for s,values in semantic_rows(counts,source,fresh[id(p)],PRESERVE,report,name):
                    p[s].copy_(torch.from_numpy(values))
                    assert np.array_equal(p[s].cpu().numpy(),values)
                assert not np.array_equal(p[:size].cpu().numpy(),source) or name=='bias'
                updated.add(id(p))
            elif PRESERVE and name=='output':
                for i in range(1,4):
                    for key in ('raw_norm','target_norm','max_norm_error','zero_rows'):
                        report[f'p{i}_output_{key}']=report[f'p{i}_input_{key}']
            assert p.requires_grad and torch.equal(p[suffix],original[id(p)])
            if name!='bias':
                report[f'p4_{name}_max_abs_change']=(p[suffix]-original[id(p)]).abs().max().item()
                for i in range(DEPTH):
                    block=p[i*WIDTH:(i+1)*WIDTH]
                    report[f'p{i+1}_{name}_norm']=block.norm(dim=1).mean().item()
    assert len(updated)>=1 and report['p1_mixed']>0
    if PRESERVE:
        assert set(NORM_METRICS)<=report.keys()
        for i in range(1,4):
            for name in ('input','output'):
                prefix=f'p{i}_{name}_'
                assert abs(report[prefix+'norm']-report[prefix+'target_norm'])<1e-5
    base.dump(OUT/'init.json',report)


def catalog(n):
    path = ROOT/f'temp_files/results_beauty/0-{n}TR_9-10TE/rqvae-collab'
    return json.loads((path/'only_0-8TR_clusters_colisionless.json').read_text())


def patch_loop(script, smoke):
    base.change(script,'    model.load_state_dict(state_dict)',
                '    from weighted_adapter import initialize\n    initialize(model, state_dict, data)')
    base.change(script,'            losses.append(outputs["loss"].item())',
                '''            losses.append(outputs["loss"].item())
            if batch_idx % 5 == 0:
                from weighted_adapter import record
                record(epoch, batch_idx, len(train_dataloader), losses[-1])''' +
                ('\n            break' if smoke else ''))


def record(epoch, batch, length, loss):
    assert length==26
    base.dump(OUT/'progress.json',dict(epoch=epoch+1,step=epoch*length+batch+1,loss=loss))


def main():
    global ROOT, OUT, PRESERVE, HUNGARIAN, MAX_NUM
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True,choices=range(42,52))
    p.add_argument('--mode',choices=['smoke','study'],required=True)
    p.add_argument('--init',choices=['weighted','norm','hungarian3'],default='weighted')
    p.add_argument('--max_num',type=int,choices=range(WIDTH+1),default=0)
    args=p.parse_args()
    PRESERVE=args.init=='norm'
    HUNGARIAN=args.init=='hungarian3'
    MAX_NUM=args.max_num
    if HUNGARIAN and MAX_NUM:
        p.error('Hungarian matching does not use max_num')
    seed=args.seed
    smoke=args.mode=='smoke'
    assert not smoke or seed==42
    OUT=Path(os.environ['WTI_OUTPUT']).resolve()
    ROOT=OUT/'work'
    ROOT.mkdir()
    state=OUT.parents[2]
    assert state==Path('/home/shared/hao/wti-beauty/state')
    source=state/'jobs'/f'beauty-letter-s{seed}-02'
    pin=json.loads(Path(__file__).with_name('beauty_sources.json').read_text())[str(seed)]
    assert (source/'sha').read_text().strip()==pin['result']
    assert json.loads((source/'worker.json').read_text())['execution']=='COMPLETED'
    for name,digest in pin['files'].items():
        src=source/name
        assert src.resolve()==src and base.digest(src)==digest
        dst=OUT/name
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,dst)
    # Same Beauty package overlay as v2, without changing the environment.
    lib=state/'env/lib'/f'python{sys.version_info.major}.{sys.version_info.minor}'/'site-packages'
    assert lib.is_dir()
    sys.path.insert(0,str(lib))
    os.environ.update(POLARS_MAX_THREADS='2',TOKENIZERS_PARALLELISM='false',
        WTI_EXPORT=str(OUT),BEAUTY_STAGE='weighted',BEAUTY_OLD='8',BEAUTY_TEST='9',
        BEAUTY_EPOCHS='[1]' if smoke else '[16]',BEAUTY_LIMIT='8' if smoke else '0')
    import torch, transformers
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    assert transformers.__version__=='4.48.3'
    with subprocess.Popen(['git','-C',str(state/'official'),'archive',base.plan.UPSTREAM,
                           'modeling','scripts'],stdout=subprocess.PIPE) as archive:
        subprocess.run(['tar','-x','-C',str(ROOT)],stdin=archive.stdout,check=True)
        assert archive.wait()==0
    base.adapt(ROOT)
    base.prepare(Path(os.environ['WTI_INPUT_BEAUTY']),ROOT)
    scripts=ROOT/'scripts'
    sid=scripts/'sid-retriever'
    patch_loop(sid/'finetune_gap.py',smoke)
    sys.path[:0]=[str(sid),str(ROOT)]
    os.chdir(scripts)
    from finetune_gap import train_tiger_finetune, OmegaConf
    cfg=OmegaConf.load(sid/'configs/config.yaml')
    cfg.dataset.name='beauty'
    cfg.training.seed_value=seed
    cfg.training.num_epochs=1 if smoke else 16
    cfg.training.valid_batch_size=4
    cfg.model.num_beams=cfg.model.top_k=500
    if HUNGARIAN:
        prepare_hungarian()
    cfg.finetune.matching_method='hungarian' if HUNGARIAN else 'none'
    cfg.finetune.rqvae_train_parts=[0,9]
    assert cfg.training.train_batch_size==256 and float(cfg.training.lr)==1e-4
    assert list(cfg.finetune.allowed_items_parts)==[0,8] and list(cfg.finetune.sid_retriever_gap_parts)==[8,9]
    train_tiger_finetune(cfg)
    row=json.loads((OUT/'weighted.json').read_text())[str(cfg.training.num_epochs)]
    if smoke:
        assert row['users']==8 and row['training_steps']==1
    else:
        assert row['fingerprint']==pin['fingerprint'] and row['training_steps']==416
        assert row['users']==4722 and row['targets']==10952
    model,=list((ROOT/'temp_files/checkpoints_beauty').glob('finetuned_*.pth'))
    model.rename(OUT/'checkpoint.pt')
    metrics=json.loads((OUT/'init.json').read_text())
    metrics.update({k:row[k] for k in SCORES+['users','targets','catalog','training_steps','loss']})
    metrics.update(seed=seed,beam=500,gpu_peak_mb=torch.cuda.max_memory_allocated()/2**20,
                   delta_hungarian_r10=0 if smoke else row['recall@10']-pin['hungarian'])
    assert set(metrics)==set(METRICS+(NORM_METRICS if PRESERVE else [])+
                             (ROUND_METRICS if MAX_NUM or HUNGARIAN else []))
    base.dump(OUT/'summary.json',metrics)


if __name__=='__main__':
    sys.modules['weighted_adapter']=sys.modules[__name__]
    main()
