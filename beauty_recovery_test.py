"""Small deterministic tests, including a simulated copy of the reported distribution."""
import json, tempfile, os, shutil, unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
import torch
import polars as pl
import beauty_plan as p
import beauty_restore as recovery
import beauty_run
import runner
from beauty_collision import assign


def checkpoint(n=12101):
    rng=torch.Generator().manual_seed(7)
    state={f'codebooks.{j}':torch.randn(512,64,generator=rng) for j in range(3)}
    state['cf_embeddings']=torch.randn(n,64,generator=rng)
    return state


def original(rows):
    groups={}
    for row in rows:
        groups.setdefault(tuple(row['clusters']),[]).append(row['item_id'])
    rng=np.random.default_rng(42)
    result={}
    for k,items in groups.items():
        for i,v in zip(items,rng.permutation(512)):
            result[str(i)]=[k[0],k[1]+512,k[2]+1024,int(v)+1536]
    return result


class Recovery(unittest.TestCase):
    def test_scanner_claims_only_recovery_once(self):
        sha='e'*40
        policy=dict(target=p.TARGET,trusted_sha=[sha],environment='frec-gpu+beauty-venv')
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner,'STATE',Path(tmp)):
            jobs=Path(tmp)/'jobs'
            failed=jobs/p.PARENT
            failed.mkdir(parents=True)
            runner.write(failed/'request.json',dict(job_id=p.PARENT))
            runner.write(failed/'worker.json',dict(execution='FAILED'))
            runner.write(failed/'delivered.json',dict(headRefOid=p.FAILED_RESULT))
            files={'jobs/'+name+'.json':json.dumps(p.request(name,sha)) for name in p.JOBS}
            files['jobs/'+p.PARENT+'.json']='{}'
            files['jobs/beauty-letter-s43-01.json']='{}'
            def fake_git(command,*args):
                if command=='ls-tree': return '\n'.join(files)
                if command=='show': return files[args[-1].split(':')[1]]
                self.assertIn(command,('fetch','merge-base'))
            with patch.object(runner,'git',side_effect=fake_git), patch.object(runner,'accepted',return_value=True), \
                    patch.object(runner,'available',return_value=True), patch.object(runner.sp,'Popen') as launch:
                runner.reconcile(policy)
                runner.reconcile(policy)
                self.assertEqual(launch.call_count,1)
                self.assertEqual(launch.call_args.args[0][-1],p.FIRST)
                self.assertEqual({d.name for d in jobs.iterdir()},{p.PARENT,p.FIRST})
                first=jobs/p.FIRST
                runner.write(first/'worker.json',dict(execution='FAILED'))
                runner.write(first/'delivered.json',{})
                runner.reconcile(policy)
                self.assertEqual(launch.call_count,1)
                runner.write(first/'worker.json',dict(execution='COMPLETED'))
                runner.write(first/'verified.json',dict(epochs={'base':5,'ft':2}))
                runner.reconcile(policy)
                self.assertEqual(launch.call_args.args[0][-1],p.JOBS[1])

    def test_move_cheapest_without_overwriting(self):
        rows=[dict(item_id=i,clusters=[0,0,int(i==4)]) for i in range(5)]
        state={f'codebooks.{j}':torch.zeros(3,1) for j in range(3)}
        state['codebooks.2']=torch.tensor([[0.],[2.],[10.]])
        state['cf_embeddings']=torch.tensor([[0.],[.9],[.1],[.99],[2.]])
        result,counts=assign(rows,{0,3,4},state,42,width=3)
        self.assertEqual([result[i][2] for i in range(5)],[6,7,6,6,7])
        self.assertEqual(counts['moved_unseen'],1)
        self.assertEqual(len(set(map(tuple,result.values()))),5)
        with self.assertRaises(ValueError):
            assign(rows,set(range(5)),state,42,width=3)

    def test_no_overflow(self):
        rows=[dict(item_id=i,clusters=[i%4,0,1]) for i in range(1000)]
        result,counts=assign(rows,{1,2,3},{},42)
        self.assertEqual({str(i):v for i,v in result.items()},original(rows))
        self.assertEqual(counts['moved_unseen'],0)

    def test_restore(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/p.FIRST
            root=out/'work'
            source=out.parent/p.PARENT
            old=source/'work/temp_files'
            data=root/'data/beauty'
            data.mkdir(parents=True)
            pl.DataFrame({'item_id':range(12101),'part':[0]*11477+[7]*300+[8]*324}).write_parquet(data/'all_data_interactions_with_groups.parquet')
            codes=[[i%512,(i//512)%512,3] for i in range(12101)]
            rows=[dict(item_id=i,clusters=k) for i,k in enumerate(codes)]
            d=old/'results_beauty/0-8TR_9-10TE/rqvae-collab'
            d.mkdir(parents=True)
            beauty_run.dump(d/'all_clusters.json',rows)
            ref=original(rows)
            beauty_run.dump(d/'all_clusters_colisionless.json',ref)
            beauty_run.dump(d/'only_0-8TR_clusters_colisionless.json',{i:v for i,v in ref.items() if int(i)<11777})
            overflow=set(range(8))|set(range(11477,12000))
            for i,row in enumerate(r for r in rows if r['item_id'] not in overflow):
                row['clusters']=codes[i%10322]
            for i in overflow:
                rows[i]['clusters']=[139,397,477]
            d=old/'results_beauty/0-7TR_9-10TE/rqvae-collab'
            d.mkdir(parents=True)
            beauty_run.dump(d/'all_clusters.json',rows)
            cp=old/'checkpoints_beauty'
            cp.mkdir()
            torch.save(checkpoint(),cp/'rqvae-collab_beauty_0-7TR_9-10TE_local.pth')
            beauty_run.dump(source/'worker.json',dict(job=p.PARENT,execution='FAILED',actual_sha=p.ORIGINAL,
                last_update=dict(stage='letter-7',completed=['sasrec-8','letter-8','select-base','sasrec-7']),exit_code=1))
            (source/'sha').write_text(p.FAILED_RESULT)
            beauty_run.dump(source/'delivered.json',dict(headRefOid=p.FAILED_RESULT))
            beauty_run.dump(source/'environment.json',dict(upstream=p.UPSTREAM))
            beauty_run.dump(source/'request.json',dict(code_sha=p.ORIGINAL))
            val={str(i):dict(users=5800,targets=13000,fingerprint='x',training_steps=78*i,loss=3.0,
                            **{f'{m}@{k}':.1 for m in ['recall','ndcg'] for k in (10,100,500)}) for i in range(5,31,5)}
            beauty_run.dump(source/'select-base.json',val)
            stats={}
            with patch.object(p,'ORIGINAL_REQUEST',recovery.sha(source/'request.json')):
                self.assertEqual(recovery.restore(out,root,stats),val)
            result=recovery.read(root/'temp_files/results_beauty/0-7TR_9-10TE/rqvae-collab/all_clusters_colisionless.json')
            moved=[i for i in range(12101) if result[str(i)][2]-1024!=rows[i]['clusters'][2]]
            self.assertEqual(len(moved),19)
            self.assertTrue(all(i>=11477 for i in moved))
            self.assertEqual(len(set(map(tuple,result.values()))),12101)
            self.assertFalse((d/'all_clusters_colisionless.json').exists())
            if os.environ.get('OFFICIAL_FIXTURE'):
                shutil.copytree(Path(os.environ['OFFICIAL_FIXTURE'])/'scripts',root/'scripts')
                beauty_run.adapt(root)
                recovery.parity(root)

if __name__=='__main__': unittest.main()
