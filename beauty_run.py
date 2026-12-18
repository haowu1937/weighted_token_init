"""Run the pinned authors' code in a job-local copy. Never edit the original checkout."""
import gzip, hashlib, json, os, shutil, socket, subprocess as sp, sys, time
from pathlib import Path
import beauty_plan as plan

def dump(p, obj):
    tmp=p.with_suffix('.partial')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    tmp.replace(p)

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for buf in iter(lambda:f.read(2**20),b''):
            h.update(buf)
    return h.hexdigest()

def prepare(raw,root):
    import polars as pl
    if digest(raw)!=plan.RAW_SHA:
        raise ValueError('Beauty archive SHA256 mismatch')
    with gzip.open(raw,'rt') as f:
        rows=[(x['reviewerID'],x['asin'],x['unixReviewTime']) for x in map(json.loads,f)]
    users={v:i for i,v in enumerate(sorted(set(u for u,_,_ in rows)))}
    items={v:i for i,v in enumerate(sorted(set(i for _,i,_ in rows)))}
    assert (len(rows),len(users),len(items))==(198502,22363,12101)
    # AmazonBeautyDownload.ipynb uses file order to resolve timestamp ties.
    rows.sort(key=lambda x:x[2])
    df=pl.DataFrame(dict(user_id=[users[u] for u,_,_ in rows],item_id=[items[i] for _,i,_ in rows],
                         timestamp=[t for _,_,t in rows],original_order=list(range(len(rows))),
                         part=[j//(len(rows)//10+1) for j in range(len(rows))]))
    dest=root/'data/beauty'
    dest.mkdir(parents=True)
    df.write_parquet(dest/'all_data_interactions_with_groups.parquet')
    # The released collaborative Letter.forward and codebook initializer index cf_embeddings
    # directly. Metadata is required only by the parquet reader, never used as features.
    pl.DataFrame(dict(item_id=list(range(len(items))),embedding=[[0.]]*len(items))).write_parquet(
        dest/'items_metadata_remapped.parquet')
    dump(dest/'global_item_mapping.json',items)
    return dict(raw_sha=plan.RAW_SHA,users=len(users),items=len(items),events=len(rows),
                split_sizes=df.group_by('part').len().sort('part')['len'].to_list())

def align(root,old,new):
    from scipy.optimize import linear_sum_assignment
    import numpy as np
    def directory(n):
        return root/f'temp_files/results_beauty/0-{n}TR_9-10TE/rqvae-collab'
    allfile='all_clusters_colisionless.json'
    source=json.loads((directory(old)/allfile).read_text())
    target=json.loads((directory(new)/allfile).read_text())
    common=sorted(source.keys() & target.keys())
    assert len(common)==12101
    def matrix(mapping):
        x=np.array([mapping[i] for i in common])
        assert x.shape==(len(common),4) and (x//512==np.arange(4)).all()
        assert len(np.unique(x,axis=0))==len(x)
        return x
    a,b=matrix(source),matrix(target)
    # Notebook overlap on all shared assignments. Solve each position separately,
    # including zero-support rows, so ties cannot map across disjoint vocabularies.
    perm={}
    for pos in range(4):
        counts=np.zeros((512,512),dtype=np.int64)
        np.add.at(counts,(b[:,pos]%512,a[:,pos]%512),1)
        ii,jj=linear_sum_assignment(counts,maximize=True)
        perm.update({512*pos+int(i):512*pos+int(j) for i,j in zip(ii,jj)})
    assert len(set(perm.values()))==2048
    for name in [allfile,f'only_0-{old}TR_clusters_colisionless.json']:
        data=json.loads((directory(new)/name).read_text())
        dump(directory(new)/f'hungarian_to_0-{old}TR_9-10TE_{name}',
             {i:[perm[x] for x in s] for i,s in data.items()})
    return sum(int(perm[int(x)]==int(y)) for x,y in zip(b.flat,a.flat))

def change(p,before,after):
    src=p.read_text()
    if src.count(before)!=1:
        raise ValueError('Unexpected upstream source '+str(p))
    p.write_text(src.replace(before,after))

def adapt(root):
    scripts=root/'scripts'
    for component in ['dense-retriever','rqvae-collab']:
        p=scripts/component/'train.py'
        # No intermediate access to block 10 for checkpoint/epoch selection.
        line=next(l for l in p.read_text().splitlines() if 'eval_metrics = run_evaluation(' in l)
        change(p,line,'        eval_metrics = {}')
    # Keep the author's quantizer and training loop. Only replace the suffix allocator.
    shutil.copyfile(Path(__file__).with_name('beauty_collision.py'),p.parent/'beauty_collision.py')
    s=p.read_text()
    start=s.index('    all_mapping = {}')
    end=s.index('    with open(consts["ALL_MAPPING_PATH"]',start)
    p.write_text(s[:start]+'''    from beauty_collision import assign
    all_mapping, report = assign(mappings, set(train_dataset.item_ids), model.state_dict(),
                                 cfg.training.seed_value, cfg.model.codebook_size)
    consts["ALL_MAPPING_PATH"].with_name("collision.json").write_text(json.dumps(report))
    print("SID allocation", report, flush=True)

'''+s[end:])
    sid=scripts/'sid-retriever'
    shutil.copyfile(Path(__file__).with_name('beauty_beam.py'),sid/'beauty_beam.py')
    change(sid/'models.py','for k in [1, 5, 10, 20]:','for k in [10, 100, 500]:')
    for name in ('train.py','finetune_gap.py'):
        p=sid/name
        change(p,'from models import CorrectItemsLogitsProcessorGPT, TigerGptModel',
               'from models import TigerGptModel\nfrom beauty_beam import PrefixLogitsProcessor')
        change(p,'logits_processor=CorrectItemsLogitsProcessorGPT(',
               'logits_processor=PrefixLogitsProcessor(')
        change(p,'torch._inductor.config.triton.cudagraph_skip_dynamic_graphs = True',
               'from beauty_hooks import restrict, evaluate_epoch')
        change(p,'    eval_dataset = TigerEvalDataset(','''    restrict(data)
    eval_dataset = TigerEvalDataset(''')
        s=p.read_text()
        start=s.index('        if (epoch + 1) % 4 == 0:')
        end=s.index('    tensorboard_logger.close()',start)
        p.write_text(s[:start]+'''        tensorboard_logger.add_metrics((epoch+1)*(batch_idx+1),all_metrics)
        evaluate_epoch(model,eval_dataloader,epoch+1,all_metrics["train/loss"],batch_idx+1)

'''+s[end:])
    shutil.copyfile(Path(__file__).with_name('beauty_hooks.py'),sid/'beauty_hooks.py')
    for file in scripts.rglob('*.py'):
        if file.parent.name in ['sid-retriever','rqvae-collab','dense-retriever']:
            compile(file.read_text(),str(file),'exec')

def run(job,out,root,seed,smoke,stats):
    scripts=root/'scripts'
    def launch(label,script,opts,epochs=(),allowed=8,evaluation=9):
        print('STAGE',label,flush=True)
        env=dict(os.environ,BEAUTY_STAGE=label,BEAUTY_EPOCHS=json.dumps(epochs),
                 BEAUTY_OLD=str(allowed),BEAUTY_TEST=str(evaluation),BEAUTY_LIMIT='8' if smoke else '0',
                 HYDRA_FULL_ERROR='1',TOKENIZERS_PARALLELISM='false')
        cmd=[sys.executable,'-u',script+'.py','dataset.name=beauty','training.seed_value='+str(seed),
             'hydra.job.chdir=false',*opts]
        dump(out/'progress.json',dict(stage=label,completed=list(stats['stages']),time=time.time()))
        sp.run(cmd,cwd=scripts,env=env,check=True)
        stats['stages'].append(label)
        print('DONE',label,flush=True)
        if epochs:
            result=json.loads((out/(label+'.json')).read_text())
            assert list(map(int,result))==list(epochs)
            return result
    def build(n):
        span=f'[0,{n}]'
        launch(f'sasrec-{n}','dense-retriever/train',['dataset.train_parts='+span,
               'training.num_epochs='+str(1 if smoke else 150)])
        launch(f'letter-{n}','rqvae-collab/train',['train.rqvae_train_parts='+span,
               'training.num_epochs='+str(1 if smoke else 100)])
    def sid(label,n,epochs,grid=(),ft=None,test=9):
        cfg=[f'train.sid_retriever_train_parts=[0,{n}]',f'train.allowed_items_parts=[0,{n}]',
             f'train.rqvae_train_parts=[0,{n}]','model.num_beams=500','model.top_k=500',
             'training.valid_batch_size=4',f'training.num_epochs={epochs}']
        if ft:
            m=n if ft=='ft-old' else n+1
            cfg.extend([f'finetune.sid_retriever_train_parts=[0,{n}]',f'finetune.sid_retriever_gap_parts=[{n},{n+1}]',
                        f'finetune.rqvae_train_parts=[0,{m}]',f'finetune.allowed_items_parts=[0,{n}]',
                        'finetune.matching_method='+('hungarian' if ft=='hungarian' else 'none')])
        return launch(label,'sid-retriever/'+('finetune_gap' if ft else 'train'),cfg,grid,
                      n if label!='full' else n-1,test)
    old=7 if smoke else 8
    new=old+1
    if job!=plan.FIRST:
        build(old)
    if smoke:
        base_epochs=ft_epochs=1
    elif job==plan.FIRST:
        def best(curve):
            return int(max(curve,key=lambda e:(curve[e]['recall@500'],-int(e))))
        import beauty_restore
        dump(out/'progress.json',dict(stage='verify-recovery',time=time.time()))
        val=beauty_restore.restore(out,root,stats)
        stats['stages'].append('restore-base-and-repair-letter-7')
        beauty_restore.parity(root)
        stats['stages'].append('beam-parity')
        stats['beam_parity']='passed'
        base_epochs=best(val)
        sid('pilot-base',7,base_epochs,test=8)
        ft_grid=[1,2,4,8,12,16,20,24,30]
        pilot=sid('select-ft',7,30,ft_grid,'ft-old',8)
        ft_epochs=best(pilot)
        stats['validation']={'base':val,'ft':pilot}
    else:
        lead=out.parent/plan.FIRST
        assert json.loads((lead/'worker.json').read_text())['execution']=='COMPLETED'
        assert json.loads((lead/'request.json').read_text())['code_sha']==json.loads((out/'request.json').read_text())['code_sha']
        budgets=json.loads((lead/'verified.json').read_text())['epochs']
        base_epochs,ft_epochs=budgets['base'],budgets['ft']
    stats['epochs']=dict(base=base_epochs,ft=ft_epochs,full=base_epochs)
    sid('base',old,base_epochs,test=new)
    build(new)
    launch('subset','rqvae-collab/inference',[f'train.rqvae_train_parts=[0,{new}]',f'inference.allowed_items_parts=[0,{old}]'])
    stats['aligned_shared_tokens']=align(root,old,new)
    scores={}
    for method in ('ft-old','ft-new','hungarian'):
        scores[method]=sid(method,old,ft_epochs,[ft_epochs],method,new)[str(ft_epochs)]
    scores['full']=sid('full',new,base_epochs,[base_epochs],test=new)[str(base_epochs)]
    assert len({v['fingerprint'] for v in scores.values()})==1
    assert all(v['users']==8 if smoke else v['users']>8 for v in scores.values())
    stats['metrics']=scores
    if not smoke:
        stats['delta_pp']={k:[100*(scores[k]['recall@'+str(c)]-v) for c,v in zip([10,100,500],ref)]
                           for k,ref in plan.REFERENCE.items()}

def main(job):
    assert job in plan.JOBS and socket.gethostname().split('.')[0]==plan.TARGET
    out=Path(os.environ['WTI_EXPORT']).resolve()
    smoke=job==plan.SMOKE
    seed=plan.STUDIES.get(job,42)
    import torch, transformers, torchdata, polars, hydra, scipy, murmurhash, tensorboard, loguru
    from transformers import GPT2LMHeadModel
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    assert torch.cuda.mem_get_info()[0]>20*2**30
    info=dict(beam_constraint="prefix_table_v1",host=plan.TARGET,torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
              transformers=transformers.__version__,python=sys.version.split()[0],upstream=plan.UPSTREAM)
    dump(out/'environment.json',info)
    repo=out.parent.parent/'official'
    root=out/'work'
    root.mkdir()
    # Export tracked files only from the immutable commit.
    with sp.Popen(['git','-C',str(repo),'archive',plan.UPSTREAM,'modeling','scripts'],stdout=sp.PIPE) as archive:
        sp.run(['tar','-x','-C',str(root)],stdin=archive.stdout,check=True)
        assert archive.wait()==0
    adapt(root)
    stats=dict(job=job,smoke=smoke,seed=seed,upstream=plan.UPSTREAM,stages=[],beam=500,
               data=prepare(Path(os.environ['BEAUTY_RAW']),root))
    run(job,out,root,seed,smoke,stats)
    stats['beam_constraint']=info['beam_constraint']
    stats['allocation']={p.parent.parent.name:json.loads(p.read_text())
                         for p in (root/'temp_files/results_beauty').glob('*/rqvae-collab/collision.json')}
    assert len(stats['allocation'])==(1 if job==plan.FIRST else 2)
    assert all(v['items']==12101 and not v['moved_seen'] for v in stats['allocation'].values())
    checks={str(p.relative_to(out)):dict(bytes=p.stat().st_size,sha256=digest(p))
            for p in (root/'temp_files').rglob('*') if p.suffix in ('.pt','.pth','.json')}
    assert len([p for p in checks if p.endswith('.pth') and 'sid-retriever-' in p])>=5
    dump(out/'artifacts.json',checks)
    if job==list(plan.STUDIES)[-1]:
        import statistics
        records=[]
        for key in plan.STUDIES:
            if key==job:
                records.append(stats)
            else:
                prev=out.parent/key
                if not (prev/'verified.json').is_file():
                    break
                records.append(json.loads((prev/'verified.json').read_text()))
        if len(records)==len(plan.SEEDS):
            assert [r['seed'] for r in records]==plan.SEEDS
            assert all(r['epochs']==stats['epochs'] for r in records)
            assert len({r['metrics']['full']['fingerprint'] for r in records})==1
            stats['ten_seed_means']={k:{m:statistics.mean(r['metrics'][k][m] for r in records)
                for m in scores if m.startswith(('recall@','ndcg@'))} for k,scores in stats['metrics'].items()}
    dump(out/'verified.json',stats)

if __name__=='__main__':
    main(sys.argv[1])
