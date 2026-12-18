"""Loopback Git, real detached Python workers, simulated GPUs and GitHub API."""
import copy
import json
import os
from pathlib import Path
import signal
import subprocess as sp
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import permanent as p
import runner as r
from ops import admin

p.LOG.addHandler(p.logging.NullHandler())

HERE=Path(__file__).parent.resolve()
SAMPLE=json.loads((HERE/'ops/job.template.json').read_text())


def manifest(name,sha):
    m=copy.deepcopy(SAMPLE)
    m.update(job_id=name,code_sha=sha,inputs=[],metrics=['checks_passed','training_steps'],
             argv=['python','-u','experiments/link_smoke.py'],timeout_seconds=60,
             resources=dict(cpu=1,ram_gb=1,disk_gb=1,gpu_count=0,gpu_memory_gb=0))
    if name==p.SMOKE:
        m.update(dependencies=[],experiment_id='link_smoke',
                 acceptance_criteria=['Verify exact SHA, matching request digest and heartbeat',
                                      'Exactly one check, zero training steps, no GPU'])
    return m


class Resident(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.repo=self.root/'release'
        self.state=self.root/'state'
        self.jobs=self.state/'jobs'
        self.jobs.mkdir(parents=True)
        self.repo.mkdir()
        self.remote=str(self.root/'remote.git')
        self.git=lambda *a:r.run('git',*a,cwd=self.repo)
        def mock(*args,**kwargs):
            m=patch(*args,**kwargs)
            self.addCleanup(m.stop)
            return m.start()
        e=patch.dict(os.environ,WTI_STATE=str(self.state),WTI_DELIVERY='branch',
                     GIT_AUTHOR_NAME='test',GIT_COMMITTER_NAME='test',
                     GIT_AUTHOR_EMAIL='t@example.invalid',GIT_COMMITTER_EMAIL='t@example.invalid')
        e.start()
        self.addCleanup(e.stop)
        self.git('init','--bare','-q',self.remote)
        self.git('init','-q','-b','main')
        self.git('remote','add','origin',self.remote)
        for file in ['runner.py','permanent.py','beauty_plan.py','replica.py','ops/execute.py','experiments/link_smoke.py']:
            dest=self.repo/file
            dest.parent.mkdir(exist_ok=True)
            dest.write_bytes((HERE/file).read_bytes())
            if file=='permanent.py':
                # The ephemeral Git fixture uses this test machine as its assigned host.
                dest.write_text(dest.read_text().replace("socket.gethostname().split('.')[0]==HOST",
                    "socket.gethostname().split('.')[0]=="+repr(p.socket.gethostname().split('.')[0])))
        self.git('add','.')
        self.git('commit','-qm','initial')
        self.sha=self.git('rev-parse','HEAD')
        self.git('push','-q','origin','main','HEAD:lab-results','HEAD:lab-requests')
        self.policy=dict(version=self.sha,anchor=self.sha,smoke_sha=self.sha,devices=['0'],parallel=1,
                         limits=dict(cpu=4,ram_gb=32,disk_gb=64),inputs={})
        original=r.git
        mock('runner.git',side_effect=lambda *a,cwd=self.repo:original(*a,cwd=cwd))
        mock('runner.ROOT',new=self.repo)
        mock('runner.STATE',new=self.state)
        mock('permanent.ORIGINS',new={self.remote})
        mock('permanent.gpu_info',return_value={'0':30000})
        mock('permanent.capacity',return_value=(sorted(os.sched_getaffinity(0)),64*p.GiB,90*p.GiB))
        self.children=[]
        self.addCleanup(self.reap)

    def reap(self):
        for d in self.jobs.glob('prm-*'):
            if d.is_dir(): r.write(d/'action.json',{'action':'cancel'})
        for child in self.children: child.wait(timeout=15)

    def queue(self,*items):
        self.git('checkout','-q','-B','queue','origin/lab-requests')
        for path,v in items:
            dest=self.repo/path
            dest.parent.mkdir(exist_ok=True)
            r.write(dest,v)
            self.git('add',path)
        self.git('commit','-qm','dispatch')
        self.git('push','-q','origin','HEAD:lab-requests')
        self.git('checkout','-q','main')

    def request(self,m):
        self.queue(('jobs/'+m['job_id']+'.json',m))

    def scan(self):
        entries=p.fetch(self.policy)
        popen=sp.Popen
        def start(*args,**kwargs):
            proc=popen(*args,**kwargs)
            if kwargs.get('start_new_session'): self.children.append(proc)
            return proc
        with patch.object(sp,'Popen',side_effect=start):
            return p.reconcile(self.policy,entries)

    def wait(self,name):
        d=self.jobs/name
        for _ in range(160):
            if (d/'worker.json').exists():
                s=r.read(d/'worker.json')
                if s['execution'] in p.END: return s
            time.sleep(.075)
        self.fail((d/'supervisor.log').read_text())

    def seed_smoke(self):
        self.request(manifest(p.SMOKE,self.sha))
        self.scan()
        s=self.wait(p.SMOKE)
        self.assertEqual(s['execution'],'COMPLETED',s)
        self.scan()
        d=self.jobs/p.SMOKE
        result=(d/'sha').read_text()
        self.git('push','origin',result+':refs/heads/lab-results')
        self.queue(('receipts/'+p.SMOKE+'.json',dict(job_id=p.SMOKE,decision='accepted',code_sha=self.sha,
                    result_sha=result,request_sha256=s['request_sha256'])))
        return d

    def legacy(self):
        for n in range(42,52):
            name=f'beauty-letter-s{n}-02'
            d=self.jobs/name
            d.mkdir()
            r.write(d/'worker.json',dict(job=name,execution='COMPLETED',exit_code=0,
                    actual_sha='0fafc68b7ba10a6f6d5c88966fb97b276f87b5bf'))
            r.write(d/'verified.json',dict(job=name,beam_constraint='prefix_table_v1',metrics=r.beauty.REFERENCE,
                    ten_seed_means=r.beauty.REFERENCE,smoke=False,seed=n))
            (d/'sha').write_text(self.sha)
            if n==51:
                with self.assertRaises(FileNotFoundError): p.migration_gate()
            r.write(d/'delivered.json',dict(headRefOid=self.sha))
        p.migration_gate()

    def test_isolated_nohup_install_stop_rollback(self):
        # No writes to the real host, home, crontab, service manager or GPU.
        envroot=self.root/'frec-gpu'
        sp.run([sys.executable,'-m','venv','--without-pip',str(envroot)],check=True)
        for binary,body in {'crontab':'exit 1','loginctl':'exit 1','systemctl':'exit 1',
                            'gh':'exit 1','nvidia-smi':'case "$*" in *uuid*) echo GPU-abc;; *memory*) echo 30000;; esac'}.items():
            f=envroot/'bin'/binary
            f.write_text('#!/bin/bash\n'+body+'\n')
            f.chmod(0o700)
        for file in ['ops/manage.sh','ops/admin.py','permanent.py','.gitignore']:
            text=(HERE/file).read_text().replace('/home/shared/hao/wti-beauty',str(self.root))
            text=text.replace('aistar-server2',p.socket.gethostname().split('.')[0])
            if file=='permanent.py':
                text=text.replace('STOP = False','ORIGINS = {'+repr(self.remote)+'}\nSTOP = False')
            (self.repo/file).write_text(text)
        self.git('add','.')
        self.git('commit','-qm','test installation')
        self.git('push','origin','main')
        sha=self.git('rev-parse','HEAD')
        m=manifest(p.SMOKE,sha)
        m['target_server']=p.socket.gethostname().split('.')[0]
        self.request(m)
        legacy=self.state/'beauty-policy-v2.json'
        r.write(legacy,dict(target=m['target_server'],device='0',data=str(legacy)))
        checkout=self.root/'releases'/sha
        self.git('clone','-q','-b','main',self.remote,str(checkout))
        env=dict(os.environ,HOME=str(self.root),CONDA_DEFAULT_ENV='frec-gpu',CONDA_PREFIX=str(envroot))
        def manage(cmd,path=self.state/'runnerctl'):
            return sp.run(['/bin/bash',str(path),cmd],env=env,capture_output=True,text=True,timeout=25)
        script=checkout/'ops/manage.sh'
        self.assertEqual(manage('install',script).returncode,3)
        self.legacy()
        result=manage('install',script)
        self.assertEqual(result.returncode,0,result.stderr)
        try:
            self.assertEqual((self.state/'permanent-mode').read_text().strip(),'nohup')
            self.assertEqual(self.wait(p.SMOKE)['execution'],'COMPLETED')
            self.assertIn('Scanner running',manage('status').stdout)
        finally:
            result=manage('rollback')
            self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('Scanner stopped',manage('status').stdout)
        self.assertEqual((self.state/'permanent-mode').read_text().strip(),'none')

    def test_idle_heartbeat_legacy_and_gate(self):
        self.queue(('jobs/beauty-letter-s51-02.json',dict(target_server=p.HOST)))
        self.legacy()
        p.tick(self.policy)
        branch='progress/runner-'+p.HOST
        head=self.git('ls-remote','origin','refs/heads/'+branch)
        self.assertTrue(head)
        p.tick(self.policy)
        self.assertEqual(head,self.git('ls-remote','origin','refs/heads/'+branch))
        self.assertEqual(r.read(self.state/'permanent-status.json')['status'],'ONLINE')
        self.assertEqual(len(list(self.jobs.iterdir())),10)
        stamp=self.state/'observations'/('runner-'+p.HOST+'.json')
        r.write(stamp,dict(r.read(stamp),time=time.time()-601))
        p.tick(self.policy)
        self.assertNotEqual(head,self.git('ls-remote','origin','refs/heads/'+branch))

    def test_remote_claim_with_lost_local_state(self):
        self.request(manifest(p.SMOKE,self.sha))
        branch='progress/'+p.SMOKE
        self.git('push','origin','HEAD:refs/heads/'+branch)
        for i in range(2):
            self.assertEqual(self.scan()['status'],'ATTENTION')
        self.assertEqual(self.git('ls-remote','origin','refs/heads/'+branch).split()[0],self.sha)
        self.assertFalse((self.jobs/p.SMOKE).exists())

    def test_migration_configuration(self):
        self.legacy()
        self.request(manifest(p.SMOKE,self.sha))
        legacy=self.state/'beauty-policy-v2.json'
        cfg=self.state/'permanent-policy.json'
        (self.root/self.sha).symlink_to(self.repo)
        r.write(legacy,dict(target=p.HOST,device='1',data=str(legacy)))
        with patch.object(admin,'legacy',legacy),patch.object(admin,'policy_file',cfg), \
                patch.object(admin,'gpu_ids',return_value=['GPU-abc']) as device, \
                patch.object(sys,'prefix','/tmp/frec-gpu'),patch.object(r,'ROOT',self.root/self.sha):
            with p.locked(),self.assertRaises(BlockingIOError): admin.configure()
            admin.configure()
            device.assert_called_once_with(['1'])
        self.assertEqual(r.read(cfg)['version'],self.sha)
        self.assertEqual(r.read(cfg)['parallel'],1)
        self.assertFalse(self.git('ls-remote','origin','refs/heads/progress/wti-access-check'))

    def test_resolve_only_after_confirmed_interruption(self):
        d=self.jobs/'prm-lost'
        d.mkdir()
        r.write(d/'request.json',manifest(d.name,self.sha))
        s=dict(job=d.name,started=0,execution='RUNNING',allocation={},boot=p.BOOT,
               request_sha256=p.file_hash(d/'request.json'),pid=os.getpid(),start_id=r.identity(os.getpid()))
        r.write(d/'claim.json',s)
        r.write(d/'worker.json',s)
        with patch.object(p.socket,'gethostname',return_value=p.HOST), \
                patch.object(sys,'argv',['admin','resolve',d.name,'--confirmed-idle']):
            with self.assertRaises(ValueError): admin.main()
            r.write(d/'worker.json',dict(s,boot='prior-boot'))
            admin.main()
            self.assertEqual(p.state_of(d)['execution'],'FAILED')
            self.assertTrue((d/'unknown-evidence.json').exists())
            with self.assertRaises(ValueError): admin.main()

    def test_trust_and_arguments(self):
        m=manifest('prm-new',self.sha)
        p.validate(m,m['job_id'],self.policy)
        for changes in [dict(argv=['sh','-c','id']),dict(argv=['python','-u','../bad.py']),
                        dict(argv=m['argv']+['--x=$(id)']),dict(dependencies=[]),dict(code_sha='HEAD'),
                        dict(environment='other'),dict(inputs=['passwd']),dict(expected_outputs=['/etc/passwd'])]:
            with self.assertRaises(ValueError): p.validate(dict(m,**changes),m['job_id'],self.policy)
        self.git('commit','--allow-empty','-qm','unpublished')
        m['code_sha']=self.git('rev-parse','HEAD')
        with self.assertRaises(sp.CalledProcessError): p.trusted(m,self.policy)
        self.git('push','origin','main')
        p.fetch(self.policy)
        p.trusted(m,self.policy)
        with patch.object(p,'ORIGINS',new=set()),self.assertRaises(ValueError): p.fetch(self.policy)

    def test_failure_isolation_fresh_sha_and_dependency(self):
        self.seed_smoke()
        (self.repo/'experiments/fail.py').write_text('raise RuntimeError("PRIVATE_RAW")')
        self.git('add','experiments/fail.py')
        self.git('commit','-qm','new entry')
        self.git('push','origin','main')
        sha=self.git('rev-parse','HEAD')
        a=manifest('prm-a',sha)
        a['argv'][2]='experiments/fail.py'
        b=manifest('prm-b',sha)
        b['dependencies'].append('prm-a')
        c=manifest('prm-c',sha)
        self.queue(*[('jobs/'+m['job_id']+'.json',m) for m in [a,b,c]])
        self.scan()
        self.assertEqual(self.wait('prm-a')['execution'],'FAILED')
        self.scan()
        self.assertEqual(self.wait('prm-c')['actual_sha'],sha)
        self.scan()
        self.assertFalse((self.jobs/'prm-b').exists())
        self.assertNotIn('PRIVATE_RAW',
                         self.git('show','origin/result/prm-a:results/prm-a/diagnostics.json'))
        self.assertEqual(len(self.scan()['current_job_ids']),0)

    def test_restart_unknown_paused_cancelled(self):
        d=self.jobs/'prm-test'
        d.mkdir()
        r.write(d/'claim.json',dict(job=d.name,started=0,execution='CLAIMED',allocation={}))
        self.assertEqual(p.state_of(d)['execution'],'STATE_UNKNOWN')
        r.write(d/'worker.json',dict(execution='RUNNING',pid=os.getpid(),start_id='wrong',boot=p.BOOT))
        self.assertEqual(p.state_of(d)['execution'],'STATE_UNKNOWN')
        self.assertTrue(p.alive(dict(pid=os.getpid(),start_id=r.identity(os.getpid()),boot=p.BOOT)))

    def test_worker_outlives_scanner_and_control(self):
        self.seed_smoke()
        self.legacy()
        (self.repo/'experiments/slow.py').write_text('import time\ntime.sleep(90)\n')
        self.git('add','experiments/slow.py')
        self.git('commit','-qm','slow')
        self.git('push','origin','main')
        m=manifest('prm-slow',self.git('rev-parse','HEAD'))
        m['argv'][2]='experiments/slow.py'
        self.request(m)
        d=self.jobs/'prm-slow'
        service="""import permanent as p, runner as r, json, sys
p.ORIGINS={sys.argv[1]}
p.gpu_info=lambda devices: {}
p.capacity=lambda:(sorted(p.os.sched_getaffinity(0)),64*p.GiB,90*p.GiB)
p.serve(json.loads(sys.argv[2]))"""
        policy=dict(self.policy,version=m['code_sha'])
        # Ignore only interpreter caches in this temporary repository.
        (self.repo/'.git/info/exclude').write_text('__pycache__/\n')
        for i in range(2):
            marker=self.state/'permanent-status.json'
            marker.unlink(missing_ok=True)
            scanner=sp.Popen([sys.executable,'-c',service,self.remote,json.dumps(policy)],cwd=self.repo)
            try:
                for _ in range(120):
                    if marker.exists() and (d/'worker.json').exists(): break
                    time.sleep(.1)
                self.assertEqual(r.read(marker)['current_job_ids'],['prm-slow'])
                if not i: original_pid=r.read(d/'worker.json')['pid']
                self.assertEqual(original_pid,r.read(d/'worker.json')['pid'])
            finally:
                scanner.terminate()
                scanner.wait(timeout=15)
        self.assertTrue(p.alive(r.read(d/'worker.json')))
        pid=r.read(d/'worker.json')['pid']
        with patch.object(p,'fetch',side_effect=TimeoutError):
            p.tick(self.policy)
        for act,want in [('pause','PAUSED'),('resume','RUNNING'),('cancel','CANCELLED')]:
            self.queue(('control/prm-slow.json',{'action':act}))
            with p.locked(): self.scan()
            time.sleep(1.3)
            state=r.read(d/'worker.json')
            self.assertEqual((state['execution'],state['pid']),(want,pid))
        self.scan()
        self.assertEqual(len(self.children),1)

    def test_delayed_smoke_and_preclaim_cancel(self):
        first=manifest('prm-a',self.sha)
        self.request(first)
        self.scan()
        self.assertFalse((self.jobs/'prm-a').exists())
        self.queue(('control/prm-a.json',{'action':'cancel'}))
        self.scan()
        self.assertTrue((self.state/'observations/prm-a.cancelled').exists())
        self.assertFalse((self.jobs/'prm-a').exists())

    def test_timeout_and_bad_summary(self):
        self.seed_smoke()
        (self.repo/'experiments/long.py').write_text('import time\ntime.sleep(90)\n')
        self.git('add','experiments/long.py')
        self.git('commit','-qm','timeout')
        self.git('push','origin','main')
        m=manifest('prm-timeout',self.git('rev-parse','HEAD'))
        m['argv'][2]='experiments/long.py'
        m['timeout_seconds']=1
        self.request(m)
        self.scan()
        self.assertEqual(self.wait(m['job_id'])['reason'],'timeout')
        m=manifest('prm-missing',self.sha)
        m['metrics']=['other_metric']
        self.request(m)
        self.scan()
        state=self.wait(m['job_id'])
        self.assertEqual((state['execution'],state['stage']),('FAILED','verify'))

    def test_delivery_retry_no_execution_replay(self):
        self.request(manifest(p.SMOKE,self.sha))
        self.scan()
        s=self.wait(p.SMOKE)
        d=self.jobs/p.SMOKE
        original=r.git
        def interrupted(*a,**kw):
            if a[0]=='push' and 'refs/heads/result/' in a[-1]: raise TimeoutError()
            return original(*a,**kw)
        with patch.object(r,'git',side_effect=interrupted):
            self.assertEqual(p.deliver(d,s),'DELIVERY_FAILED')
        saved=(d/'sha').read_text()
        r.write(d/'delivery-state.json',{'retry':0})
        self.scan()
        self.scan()
        self.assertEqual((d/'sha').read_text(),saved)
        self.assertEqual(r.read(d/'delivered.json')['headRefOid'],saved)
        self.assertEqual(len(self.children),1)

    def test_gpu_wait_assign_and_parallel(self):
        res=dict(cpu=1,gpu_count=1,gpu_memory_gb=22,ram_gb=8,disk_gb=6)
        policy=dict(self.policy,devices=['0','1'],parallel=2)
        self.assertIsNone(p.allocate(res,[],{'0':20000,'2':30000},policy))
        first=p.allocate(res,[],{'0':30000},policy)
        self.assertIsNone(p.allocate(res,[first],{'0':30000},policy))
        second=p.allocate(res,[first],{'0':31000,'1':31000},policy)
        self.assertEqual(second['device'],'1')
        self.assertFalse(set(first['cores'])&set(second['cores']))

    def test_backoff_recovery_and_exclusion(self):
        with p.locked():
            with self.assertRaises(BlockingIOError),p.locked(): pass
        with patch.object(p,'fetch',side_effect=TimeoutError()):
            self.assertEqual([p.tick(self.policy) for i in range(6)],[60,120,240,480,900,900])
        p.tick(self.policy)
        self.assertEqual(r.read(self.state/'permanent-status.json')['failures'],0)

    def test_no_sensitive_strings(self):
        for v in [{'k':'raw'},{'user_id':33},{'loss':float('nan')}]:
            with self.assertRaises(ValueError): p.safe_metrics(v)
        with self.assertRaises(ValueError): p.safe_metrics({'loss':0},['count'])

if __name__=='__main__': unittest.main()
