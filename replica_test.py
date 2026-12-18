"""Offline checks for the deployment. Never contact an external repository."""
import json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import replica as p, runner as r

class Replication(unittest.TestCase):
    def test_locked_plan(self):
        sha='a'*40
        policy=dict(target=p.TARGET,trusted_sha=[sha],environment='wti-cpu-py312')
        for job in [p.SMOKE,p.STUDY]:
            m=p.request(job,sha)
            r.check(m,policy)
            self.assertEqual([k for k,_ in p.stages(m)],m['stages'][2:])
            for k,value in [('argv',['python','other.py']),('job_id','../../elsewhere'),
                            ('resources',dict(gpu_count=1)),('code_sha','b'*40)]:
                with self.assertRaises((ValueError,AssertionError)):
                    r.check(dict(m,**{k:value}),policy)
        self.assertEqual(m['dependencies'],[p.SMOKE])
        self.assertEqual(m['seeds'],[2026,2027,2028])
        with self.assertRaises(ValueError):
            r.check(dict(m,dependencies=[]),policy)

    def test_receipt_requires_success_and_matching_archive(self):
        dep=p.SMOKE
        with tempfile.TemporaryDirectory() as name, patch.object(r,'STATE',Path(name)):
            d=r.STATE/'jobs'/dep
            d.mkdir(parents=True)
            self.assertFalse(r.accepted(dep,'ref',set()))
            r.write(d/'worker.json',dict(execution='COMPLETED',actual_sha='a'*40))
            r.write(d/'delivered.json',dict(state='OPEN'))
            (d/'sha').write_text('b'*40)
            entries={'receipts/'+dep+'.json'}
            rec=dict(job_id=dep,decision='accepted',code_sha='a'*40,result_sha='b'*40)
            for received,archive,ok in [(rec,'same',True),(rec,'other',False),
                    (dict(rec,result_sha='x'),None,False),(dict(rec,decision='rejected'),None,False)]:
                with patch.object(r,'git',side_effect=[json.dumps(received),archive,'same']):
                    self.assertEqual(r.accepted(dep,'ref',entries),ok)
            r.write(d/'worker.json',dict(execution='FAILED',actual_sha='a'*40))
            with patch.object(r,'git',return_value=json.dumps(rec)):
                self.assertFalse(r.accepted(dep,'ref',entries))

    def test_reference_comparison(self):
        with tempfile.TemporaryDirectory() as name:
            out=Path(name)
            (out/'artifacts.json').write_text('{}')
            p.compare(Path('results'),Path('results'),out)
            result=r.read(out/'comparison.json')
            self.assertEqual(len(result['primary']),24)
            self.assertEqual(result['checkpoints'],774)
            self.assertEqual(result['changes']['r10']['max_abs'],0)
            self.assertEqual(len(r.read(out/'artifacts.json')),11)

if __name__=='__main__': unittest.main()
