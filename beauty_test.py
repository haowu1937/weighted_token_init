import json, tempfile, shutil, unittest, os
from pathlib import Path
from unittest.mock import patch
import beauty_plan as p, beauty_run as br, runner

class Beauty(unittest.TestCase):
    def test_policy(self):
        sha='e'*40
        policy=dict(target=p.TARGET,trusted_sha=[sha],environment='frec-gpu+beauty-venv')
        for job in p.JOBS:
            req=p.request(job,sha)
            runner.check(req,policy)
            self.assertEqual(req['dependencies'],[] if job==p.SMOKE else [p.SMOKE])
            with self.assertRaises((ValueError,AssertionError)):
                runner.check(dict(req,argv=['python','experiment.py']),policy)
        with tempfile.TemporaryDirectory() as d:
            self.assertFalse(p.allowed(p.JOBS[-1],Path(d),runner.read))
            self.assertTrue(p.allowed(p.FIRST,Path(d),runner.read))

    def test_alignment(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            table={str(i):[i%512,512+i//512,1024+i%15,1536+i%3] for i in range(12101)}
            moved={k:[(v[0]+5)%512,*v[1:]] for k,v in table.items()}
            for n,obj in [(8,table),(9,moved)]:
                folder=root/f'temp_files/results_beauty/0-{n}TR_9-10TE/rqvae-collab'
                folder.mkdir(parents=True)
                for name in ['all','only_0-8TR']:
                    br.dump(folder/(name+'_clusters_colisionless.json'),obj)
            self.assertEqual(br.align(root,8,9),12101*4)
            self.assertEqual(json.loads((folder/'hungarian_to_0-8TR_9-10TE_all_clusters_colisionless.json').read_text()),table)

    def test_commands(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for job in [p.SMOKE,p.FIRST,p.JOBS[1]]:
                out=root/job
                out.mkdir()
                br.dump(out/'request.json',dict(code_sha='e'*40))
                smoke=job==p.SMOKE
                commands={}
                def fake(cmd,cwd,env,check):
                    label=env['BEAUTY_STAGE']
                    self.assertNotIn(label,commands)
                    commands[label]=cmd
                    if label=='select-base':
                        (out/'temp_files/checkpoints_beauty').mkdir(parents=True)
                    if cmd[2].startswith('sid-retriever/'):
                        self.assertIn('model.num_beams=500',cmd)
                        self.assertIn('model.top_k=500',cmd)
                        self.assertEqual(env['BEAUTY_TEST'],'8' if smoke or label.startswith(('select','pilot')) else '9')
                    if 'OFFICIAL_FIXTURE' in os.environ:
                        import yaml
                        cfg=yaml.safe_load((Path(os.environ['OFFICIAL_FIXTURE'])/'scripts'/Path(cmd[2]).parent/'configs/config.yaml').read_text())
                        for opt in cmd[3:]:
                            name=opt.split('=')[0]
                            if name.startswith('hydra.'): continue
                            node=cfg
                            for field in name.split('.'):
                                node=node[field]
                    br.dump(out/(label+'.json'),{str(e):dict(fingerprint='cohort',users=8 if smoke else 100,
                        **{'recall@10':.01,'recall@100':.02,'recall@500':.03}) for e in json.loads(env['BEAUTY_EPOCHS'])})
                stats=dict(stages=[])
                with patch.object(br.sp,'run',side_effect=fake), patch.object(br,'align',return_value=1), \
                        patch('beauty_restore.restore',return_value={'5':{'recall@500':0.1}}), \
                        patch('beauty_restore.parity') as parity:
                    br.run(job,out,out,p.STUDIES.get(job,42),smoke,stats)
                if job==p.FIRST:
                    parity.assert_called_once()
                    self.assertFalse(set(commands)&{'sasrec-7','letter-7','sasrec-8','letter-8','select-base'})
                    self.assertEqual(stats['epochs'],dict(base=5,ft=1,full=5))
                self.assertEqual(set(stats['metrics']),set(p.REFERENCE))
                self.assertIn('finetune.matching_method=hungarian',commands['hungarian'])
                self.assertIn('train.allowed_items_parts=[0,8]' if smoke else 'train.allowed_items_parts=[0,9]',commands['full'])
                br.dump(out/'worker.json',dict(execution='COMPLETED'))
                br.dump(out/'verified.json',stats)

    @unittest.skipUnless('OFFICIAL_FIXTURE' in os.environ,'set OFFICIAL_FIXTURE to an upstream checkout')
    def test_sources(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'paper'
            shutil.copytree(Path(os.environ['OFFICIAL_FIXTURE'])/'scripts',root/'scripts')
            br.adapt(root)
            sid=root/'scripts/sid-retriever'
            self.assertIn('[10, 100, 500]',(sid/'models.py').read_text())
            self.assertEqual((sid/'beauty_beam.py').read_bytes(),
                             Path(__file__).with_name('beauty_beam.py').read_bytes())
            for name in ('train.py','finetune_gap.py'):
                self.assertIn('logits_processor=PrefixLogitsProcessor(', (sid/name).read_text())
if __name__=='__main__':
    unittest.main()
