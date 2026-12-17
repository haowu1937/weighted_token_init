"""Network-free recovery tests. Exercise real temporary Git repositories only."""
import os,tempfile,unittest,subprocess
from pathlib import Path
from unittest.mock import patch
import runner as r
class TestRunner(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        os.environ.update(GIT_AUTHOR_NAME='test',GIT_COMMITTER_NAME='test',GIT_AUTHOR_EMAIL='test@example.invalid',GIT_COMMITTER_EMAIL='test@example.invalid')
        self.git=lambda *a:r.run('git',*a,cwd=self.root)
        self.git('init','-q','-b','main')
        self.git('commit','--allow-empty','-m','start')
        self.git('branch','lab-results')
        self.git('remote','add','origin',str(self.root))
        self.git('fetch','origin','lab-results')
        self.d=self.root/'jobs'/'trial'
        self.d.mkdir(parents=True)
        self.req={'export_max_bytes':1800000}
        r.write(self.d/'request.json',self.req)
        self.state={'execution':'COMPLETED'}
        original=r.git
        p=patch.object(r,'git',side_effect=lambda *a,cwd=self.root:original(*a,cwd=cwd))
        p.start()
        self.addCleanup(p.stop)
    def test_delivery_recovers(self):
        # A failed PR creation must leave a durable commit. Retry sees the same SHA.
        r.write(self.d/'verified.json',{'bounded':'a'*1200000})
        real=r.run
        def fail(*a,**kw):
            if a[0]=='gh':
                if 'list' in a: return '[]'
                raise TimeoutError()
            return real(*a,**kw)
        with patch.object(r,'run',side_effect=fail),self.assertRaises(TimeoutError):
            r.publish(self.d,self.req,self.state)
        sha=(self.d/'sha').read_text()
        self.assertEqual(self.git('rev-parse','result/trial'),sha)
        def ok(*a,**kw):
            if a[0]=='gh':
                return r.json.dumps([dict(state='OPEN',headRefOid=sha)])
            return real(*a,**kw)
        with patch.object(r,'run',side_effect=ok):
            r.publish(self.d,self.req,self.state)
        self.assertEqual(r.read(self.d/'delivered.json')['headRefOid'],sha)
    def test_preflight_failure(self):
        r.write(self.d/'request.json',dict(code_sha=self.git('rev-parse','HEAD'),argv=['python'],timeout_seconds=30))
        with patch.object(r,'STATE',self.root):
            r.write(self.root/'policy.json',{'data':str(self.root)})
            r.worker(self.d)
        status=r.read(self.d/'worker.json')
        self.assertEqual(status['execution'],'FAILED')
        self.assertEqual(status['stage'],'tests')
        self.assertNotEqual(status['exit_code'],0)
        self.assertEqual(status['steps'],0)
    def test_fetch_failure_keeps_claim(self):
        r.write(self.root/'policy.json',{})
        r.write(self.d/'worker.json',{'execution':'RUNNING','pid':os.getpid(),'start_id':r.identity(os.getpid())})
        with patch.object(r,'STATE',self.root),self.assertRaises(subprocess.CalledProcessError):
            r.scan()
        self.assertEqual(r.read(self.d/'worker.json')['execution'],'RUNNING')
    def test_live_scan(self):
        self.git('branch','lab-requests')
        r.write(self.root/'policy.json',{})
        r.write(self.d/'worker.json',{'execution':'RUNNING','pid':os.getpid(),'start_id':r.identity(os.getpid())})
        with patch.object(r,'STATE',self.root),patch.object(r,'publish') as publish:
            r.scan()
            publish.assert_not_called()
if __name__=='__main__': unittest.main()
