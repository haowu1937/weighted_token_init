"""Read-only import of the specific failed seed-42 attempt."""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import beauty_plan as plan
from beauty_collision import assign


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_source(source):
    status = read(source/'worker.json')
    if (source.name!=plan.PARENT or status['job']!=plan.PARENT or
        status['execution']!='FAILED' or status['actual_sha']!=plan.ORIGINAL or
        status['last_update']['stage']!='letter-7' or
        status['last_update']['completed']!=['sasrec-8','letter-8','select-base','sasrec-7'] or
        status['exit_code']!=1 or sha(source/'request.json')!=plan.ORIGINAL_REQUEST or
        (source/'sha').read_text().strip()!=plan.FAILED_RESULT or
        read(source/'delivered.json')['headRefOid']!=plan.FAILED_RESULT or
        read(source/'environment.json')['upstream']!=plan.UPSTREAM):
        raise ValueError('Unrecognized recovery source')
    val=read(source/'select-base.json')
    if (list(val)!=['5','10','15','20','25','30'] or
        len({(v['users'],v['targets'],v['fingerprint']) for v in val.values()})!=1):
        raise ValueError('Missing or inconsistent validation grid')
    for epoch,v in val.items():
        if (v['users']<=8 or v['targets']<v['users'] or v['training_steps']!=78*int(epoch)
                or not math.isfinite(v['loss']) or
                not all(0<=v[f'{m}@{k}']<=1.000001 for m in ['recall','ndcg'] for k in [10,100,500])):
            raise ValueError('Invalid Base validation results')
    return val


def inputs(source):
    temp=source/'work/temp_files'
    paths={'validation':source/'select-base.json'}
    for n in (7,8):
        directory=temp/f'results_beauty/0-{n}TR_9-10TE/rqvae-collab'
        paths[f'raw{n}']=directory/'all_clusters.json'
    paths['all8']=directory/'all_clusters_colisionless.json'
    paths['only8']=directory/'only_0-8TR_clusters_colisionless.json'
    files=list((temp/'checkpoints_beauty').glob('rqvae-collab_beauty_0-7TR_9-10TE_*.pth'))
    if len(files)!=1:
        raise ValueError('Expected exactly one trained LETTER-7 checkpoint')
    paths['letter7']=files[0]
    for path in paths.values():
        if not path.is_file() or path.stat().st_size==0 or not path.resolve().is_relative_to(source.resolve()):
            raise ValueError('Missing or unsafe source: '+path.name)
    return paths


def restore(out, root, stats):
    import torch
    import polars as pl
    source=out.parent/plan.PARENT
    val=validate_source(source)
    paths=inputs(source)
    evidence={k:dict(sha256=sha(p),bytes=p.stat().st_size) for k,p in paths.items()}
    frame=pl.read_parquet(root/'data/beauty/all_data_interactions_with_groups.parquet')
    reports={}
    for n in (8,7):
        seen=set(frame.filter(pl.col('part')<n)['item_id'].to_list())
        rows=read(paths[f'raw{n}'])
        state={}
        if n==7:
            state=torch.load(paths['letter7'],map_location='cpu',weights_only=True)
            if any(tuple(state[f'codebooks.{j}'].shape)!=(512,64) for j in range(3)) or state['cf_embeddings'].shape!=(12101,64):
                raise ValueError('Unexpected LETTER dimensions')
            if not all(torch.isfinite(t).all() for t in state.values()):
                raise ValueError('Nonfinite checkpoint')
            group=[r['item_id'] for r in rows if r['clusters']==[139,397,477]]
            if (len(group),len(set(group)&seen))!=(531,8):
                raise ValueError('Source overflow does not match the diagnosed attempt')
        mapping,report=assign(rows,seen,state,42)
        if set(mapping)!=set(range(12101)):
            raise ValueError('Incorrect catalog')
        all_codes={str(k):v for k,v in mapping.items()}
        subset={str(k):mapping[k] for k in sorted(seen)}
        if n==8:
            if all_codes!=read(paths['all8']) or subset!=read(paths['only8']):
                raise ValueError('Existing LETTER-8 mappings changed')
            # Preserve file order in both original mappings.
            all_codes,subset=read(paths['all8']),read(paths['only8'])
        elif (len(seen),report['overflow_groups'],report['unique_triples'],report['moved_unseen'])!=(11477,1,10323,19):
            raise ValueError('Unexpected collision repair')
        directory=root/f'temp_files/results_beauty/0-{n}TR_9-10TE/rqvae-collab'
        directory.mkdir(parents=True,exist_ok=False)
        (directory/'all_clusters_colisionless.json').write_text(json.dumps(all_codes))
        (directory/f'only_0-{n}TR_clusters_colisionless.json').write_text(json.dumps(subset))
        reports[str(n)]=report
        print('Imported',n,report,flush=True)
    (out/'select-base.json').write_text(json.dumps(val,allow_nan=False))
    stats['recovery']=dict(source=plan.PARENT,source_sha=plan.ORIGINAL,inputs=evidence,
                           validation_decoder='original',mapping_reports=reports)
    (out/'recovery.json').write_text(json.dumps(stats['recovery'],allow_nan=False))
    return val


def parity(root):
    # Run in a separate process, without affecting the training RNG.
    subprocess.run([sys.executable,'-m','unittest','beauty_beam_test'],check=True,
                   env={**os.environ,'OFFICIAL_FIXTURE':str(root),'BEAUTY_CHECK_CATALOG':'1'})
