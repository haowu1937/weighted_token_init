"""One trusted Linux host per target. Use cron or a supervisor. No runtime self-update."""
import fcntl, hashlib, json, os, re, shutil, subprocess as sp, sys, time, signal
from pathlib import Path
import replica
import beauty_plan as beauty
REPO='haowu1937/weighted_token_init'
ROOT=Path(__file__).resolve().parent
STATE=Path(os.environ.get('WTI_STATE',str(Path.home()/'.local/state/wti'))).resolve()
os.environ.update(GIT_TERMINAL_PROMPT='0',GH_PROMPT_DISABLED='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
os.umask(0o077)
POLICY='beauty-policy-v2.json' if os.getenv('BEAUTY_RECOVERY')=='1' else 'policy.json'

def run(*a,cwd=ROOT):
    return sp.check_output(a,cwd=cwd,timeout=40,stderr=sp.PIPE,text=True).strip()
def git(*a,cwd=ROOT):
    return run('git',*a,cwd=cwd)
def read(p):
    return json.loads(p.read_text())
def write(p,x):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,indent=2)+'\n')
    tmp.replace(p)
def identity(pid):
    try:
        return Path('/proc/%d/stat'%pid).read_text().rsplit(')',1)[1].split()[19]
    except (OSError,IndexError):
        return None
def check(m,policy):
    name=m['job_id']
    assert re.fullmatch('[a-z0-9][a-z0-9-]{0,62}',name)
    assert m['target_server']==policy['target']
    assert m['code_sha'] in policy['trusted_sha'] and re.fullmatch('[0-9a-f]{40}',m['code_sha'])
    assert m['environment']==policy['environment']
    if policy['target']==beauty.TARGET:
        if not __debug__ or m!=beauty.request(name,m['code_sha']):
            raise ValueError('unexpected Beauty request')
        return
    if policy['target']==replica.TARGET:
        if not __debug__ or m!=replica.request(name,m['code_sha']):
            raise ValueError('request does not match the pinned replication plan')
        return
    assert m['resources']['gpu_count']==0 and m['resources']['cpu']==1
    assert 0<m['timeout_seconds']<=policy['timeout'] and m['export_max_bytes']<=1800000
    assert m['argv']==['python','-u','experiment.py','--out','outputs/smoke','--mode','smoke','--names','beauty','vk','yambda','--seeds','2026']
    assert not m['dependencies']
    if not __debug__:
        raise RuntimeError('disable optimized Python')
def worker(d):
    m=read(d/'request.json')
    code=d/'src'
    state={'job':d.name,'started':time.time(),'pid':os.getpid(),'start_id':identity(os.getpid()),'stage':'checkout','execution':'RUNNING','steps':0}
    progress=d/'worker.json'
    write(progress,state)
    try:
        git('worktree','add','--detach',str(code),m['code_sha'])
        state['actual_sha']=git('rev-parse','HEAD',cwd=code)
        assert state['actual_sha']==m['code_sha']
        inputs=Path(read(STATE/POLICY)['data']).resolve()
        os.symlink(inputs,code/'data',target_is_directory=True)
        plan=[('tests',[sys.executable,'test_wti.py']),('preflight',[sys.executable,'preflight.py'])]
        gpu_job=m.get('target_server')==beauty.TARGET
        gpu=''
        if gpu_job:
            policy=read(STATE/POLICY)
            check(m,policy)
            gpu=policy['device']
            if not beauty.gpu_ready(gpu):
                raise RuntimeError('GPU became busy')
            os.environ['BEAUTY_RAW']=policy['data']
            state.pop('steps',None)
            plan=[('beauty',[sys.executable,*m['argv'][1:]])]
        elif m.get('target_server')==replica.TARGET:
            check(m,read(STATE/POLICY))
            plan.extend(replica.stages(m))
            assert [x for x,_ in plan]==m['stages']
            os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='1')
        else:
            plan.extend([('experiment',[sys.executable,*m['argv'][1:]]),
                         ('verify',[sys.executable,'verify.py','smoke',*[f'outputs/smoke/{n}-2026' for n in ('beauty','vk','yambda')]])])
        for stage,cmd in plan:
            state.update(stage=stage,heartbeat=time.time())
            write(progress,state)
            with open(d/'log','ab') as log:
                p=sp.Popen(cmd,cwd=code,stdout=log,stderr=log,start_new_session=True,env={**os.environ,'WTI_EXPORT':str(d),'CUDA_VISIBLE_DEVICES':gpu})
                state.update(child=p.pid,child_start=identity(p.pid))
                paused=False
                while p.poll() is None:
                    action=(d/'action').read_text().strip() if (d/'action').exists() else 'run'
                    if action=='cancel' or time.time()-state['started']>m['timeout_seconds']:
                        if paused: os.killpg(p.pid,signal.SIGCONT)
                        os.killpg(p.pid,signal.SIGTERM)
                        try: p.wait(timeout=15)
                        except sp.TimeoutExpired:
                            os.killpg(p.pid,signal.SIGKILL)
                            p.wait()
                        state['stop_reason']='cancel' if action=='cancel' else 'timeout'
                        break
                    if (action=='pause')!=paused:
                        paused=not paused
                        os.killpg(p.pid,signal.SIGSTOP if paused else signal.SIGCONT)
                    state['execution']='PAUSED' if paused else 'RUNNING'
                    state['heartbeat']=time.time()
                    if gpu_job and (d/'progress.json').is_file():
                        progress_info=read(d/'progress.json')
                        state.update(last_update=progress_info,last_progress=progress_info['time'])
                    lines=[] if gpu_job else (d/'log').read_text(errors='replace').splitlines()
                    updates=[l for l in lines if re.fullmatch(r'(beauty|vk|yambda)-202[678] (base|hungarian|max|weighted|norm|old|new|uniform|full) [0-9]+ [0-9.]+ (None|[0-9.e+-]+)',l)]
                    if updates:
                        if state.get('last_update')!=updates[-1]:
                            state['last_progress']=time.time()
                        state.update(last_update=updates[-1],steps=sum({tuple(z.split()[:2]):int(z.split()[2]) for z in updates}.values()))
                    write(progress,state)
                    time.sleep(2)
                state['exit_code']=p.wait()
                if state['exit_code'] or 'stop_reason' in state:
                    raise RuntimeError(stage)
                if stage=='verify_pilot':
                    (d/'verified.json').replace(d/'pilot.json')
                state.setdefault('completed',[]).append(stage)
        state['execution']='COMPLETED'
        if gpu_job:
            summary=read(d/'verified.json')
            assert summary['job']==d.name and set(summary['metrics'])==set(beauty.REFERENCE)
            state.pop('steps',None)
            state['completed_stages']=summary['stages']
        else:
            state['steps']=423000 if d.name==replica.STUDY else 90
    except Exception as exc:
        state.update(execution='FAILED',error_type=type(exc).__name__)
        if hasattr(exc,'returncode'): state['exit_code']=exc.returncode
        import traceback
        with open(d/'log','a') as log: traceback.print_exc(file=log)
    state['ended']=time.time()
    write(progress,state)

def publish(d,m,s):
    branch='result/'+d.name
    path=d/'delivery'
    if not (d/'sha').exists():
        if not path.exists():
            git('worktree','add','--detach',str(path),'origin/lab-results')
        dest=path/'results'/d.name
        dest.mkdir(exist_ok=True,parents=True)
        if m.get('schema')==3:
            from permanent import export_bundle
            export_bundle(d,m,s,dest)
        else:
            public={k:v for k,v in s.items() if k not in ('pid','child','child_start','start_id')}
            public['request_sha256']=hashlib.sha256((d/'request.json').read_bytes()).hexdigest()
            write(dest/'status.json',public)
            for a,b in [('request','request'),('verified','summary'),('artifacts','artifacts'),
                        ('recovery','recovery'),('pilot','pilot'),('comparison','comparison'),('environment','environment')]:
                src=d/(a+'.json')
                if src.is_file(): shutil.copyfile(src,dest/(b+'.json'))
            if d.name==replica.STUDY and s['execution']=='COMPLETED':
                (dest/'tables').mkdir(exist_ok=True)
                for name in [x+'.csv' for x in replica.TABLES]+['curves.svg']:
                    shutil.copyfile(d/'src'/'outputs'/'tables'/name,dest/'tables'/name)
            if s['execution']=='FAILED':
                lines=(d/'log').read_text(errors='replace').splitlines()
                safe=[re.sub(r'File ".*?/([^/"]+\.py)"',r'File "\1"',l) for l in lines if re.match(r'^  File ".+\.py", line \d+|^\w+Error:',l)]
                (dest/'diagnostics.txt').write_text('\n'.join(l.split(':',1)[0] if not l.startswith('  File') else l[:140] for l in safe[-20:]))
        if sum(x.stat().st_size for x in dest.rglob('*') if x.is_file())>m['export_max_bytes']:
            raise ValueError('oversize')
        git('add','--','results/'+d.name,cwd=path)
        if git('status','--porcelain',cwd=path):
            git('commit','-m','Deliver '+d.name,cwd=path)
        tmp=d/'sha.tmp'
        tmp.write_text(git('rev-parse','HEAD',cwd=path))
        tmp.replace(d/'sha')
    sha=(d/'sha').read_text()
    remote=git('ls-remote','--heads','origin','refs/heads/'+branch)
    if ((m.get('schema')==3 and os.environ.get('WTI_DELIVERY')=='branch') or
        (m.get('schema')!=3 and m.get('target_server')==beauty.TARGET and os.environ.get('BEAUTY_DELIVERY')=='branch')):
        if remote and remote.split()[0]!=sha: raise ValueError('remote mismatch')
        if not remote: git('push','origin',sha+':refs/heads/'+branch)
        write(d/'delivered.json',dict(state='BRANCH',headRefOid=sha))
        return
    prs=json.loads(run('gh','pr','list','--repo',REPO,'--base','lab-results','--head',branch,'--state','all','--json','state,url,headRefOid'))
    if len(prs)>1 or (remote and remote.split()[0]!=sha): raise ValueError('remote mismatch')
    if not prs:
        if not remote: git('push','origin',sha+':refs/heads/'+branch)
        run('gh','pr','create','--repo',REPO,'--head',branch,'--base','lab-results','--title','Task result: '+d.name,'--body','Aggregate verification only. Review before accepting.')
        print(d.name,'PR created. Waiting for review.')
        return
    if prs[0]['headRefOid']!=sha or prs[0]['state']=='CLOSED': raise ValueError('inspect PR')
    write(d/'delivered.json',prs[0])
    print(d.name,prs[0].get('url'),s['execution'])

def accepted(dep,ref,entries):
    receipt='receipts/'+dep+'.json'
    d=STATE/'jobs'/dep
    if receipt not in entries or not (d/'delivered.json').exists():
        return False
    rec=json.loads(git('show',ref+':'+receipt))
    status=read(d/'worker.json')
    if not (rec.get('job_id')==dep and rec.get('decision')=='accepted'
            and status['execution']=='COMPLETED' and rec.get('code_sha')==status['actual_sha']
            and rec.get('result_sha')==(d/'sha').read_text()):
        return False
    path='results/'+dep
    return git('rev-parse','origin/lab-results:'+path)==git('rev-parse',rec['result_sha']+':'+path)

def available(m):
    r=m['resources']
    if shutil.disk_usage(STATE).free<r['disk_gb']*2**30:
        return False
    if m['target_server']==beauty.TARGET:
        if not beauty.gpu_ready(read(STATE/POLICY)['device']): return False
    elif m['target_server']!=replica.TARGET:
        return True
    kb=int(re.search(r'MemAvailable:\s+(\d+)',Path('/proc/meminfo').read_text())[1])
    mem=kb*1024
    cg=Path('/sys/fs/cgroup')
    if (cg/'memory.max').exists() and (cg/'memory.max').read_text().strip()!='max':
        mem=min(mem,int((cg/'memory.max').read_text())-int((cg/'memory.current').read_text()))
    return mem>=r['ram_gb']*2**30 and len(os.sched_getaffinity(0))>=r['cpu']

def scan():
    policy=read(STATE/POLICY)
    with open(STATE/'scan.lock','w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        reconcile(policy)

def reconcile(policy):
    git('fetch','--no-tags','origin',*[f'refs/heads/{b}:refs/remotes/origin/{b}' for b in ('main','lab-requests','lab-results')])
    ref='origin/lab-requests'
    entries=set(git('ls-tree','-r','--name-only',ref).splitlines())
    busy=False
    for d in (STATE/'jobs').iterdir():
        if not (d/'request.json').exists():
            busy=True
            continue
        if (d/'delivered.json').exists(): continue
        if not (d/'worker.json').exists():
            busy=True
            continue
        s=read(d/'worker.json')
        if s['execution'] in ('COMPLETED','FAILED'):
            publish(d,read(d/'request.json'),s)
            if not (d/'delivered.json').exists(): busy=True
        else:
            busy=True
            if identity(s['pid'])!=s['start_id']:
                print(d.name,'STATE_UNKNOWN')
                continue
            ctl='control/'+d.name+'.json'
            if ctl in entries:
                action=json.loads(git('show',ref+':'+ctl))['action']
                if action in ('pause','run','cancel'): (d/'action').write_text(action)
            print(d.name,s['execution'],s.get('last_update'))
            if policy.get('target')==beauty.TARGET and d.name in beauty.JOBS:
                try:
                    beauty.publish_progress(d,s,git)
                except Exception as exc:
                    print('progress publication failed',type(exc).__name__)
    if busy or (STATE/'PAUSE').exists(): return
    for job in sorted(entries):
        if not re.fullmatch(r'jobs/[a-z0-9-]+\.json',job): continue
        if policy['target']==replica.TARGET and Path(job).stem not in (replica.SMOKE,replica.STUDY): continue
        if policy['target']==beauty.TARGET and Path(job).stem not in beauty.JOBS: continue
        raw=git('show',ref+':'+job)+'\n'
        m=json.loads(raw)
        if m['target_server']!=policy['target']: continue
        check(m,policy)
        d=STATE/'jobs'/m['job_id']
        assert job=='jobs/'+d.name+'.json'
        if d.exists() or 'receipts/'+d.name+'.json' in entries: continue
        if policy['target']==beauty.TARGET:
            if not beauty.allowed(d.name,STATE,read): continue
            previous=STATE/'jobs'/beauty.PARENT
            if (not (previous/'delivered.json').exists() or
                read(previous/'delivered.json')['headRefOid']!=beauty.FAILED_RESULT or
                read(previous/'worker.json')['execution']!='FAILED'):
                raise ValueError('Missing original failed claim')
            if any(x!=previous and (x/'worker.json').exists() and read(x/'worker.json')['execution']=='FAILED' for x in (STATE/'jobs').iterdir()):
                print('Inspect failed Beauty job before starting more work')
                return
        if any(not accepted(dep,ref,entries) for dep in m['dependencies']):
            print(d.name,'WAITING_FOR_ACCEPTANCE',m['dependencies'])
            continue
        ctl='control/'+d.name+'.json'
        if ctl in entries and json.loads(git('show',ref+':'+ctl))['action']!='run': continue
        git('merge-base','--is-ancestor',m['code_sha'],'origin/main')
        if not available(m):
            print(d.name,'WAITING_FOR_RESOURCES',m['resources'])
            return
        d.mkdir()
        (d/'request.json').write_text(raw)
        print(d.name,'CLAIMED',m['code_sha'])
        with open(d/'supervisor.log','ab') as log:
            sp.Popen([sys.executable,__file__,'worker',d.name],start_new_session=True,close_fds=True,stdin=sp.DEVNULL,stdout=log,stderr=log)
        return
if __name__=='__main__':
    if not __debug__: raise RuntimeError('no optimized Python')
    (STATE/'jobs').mkdir(parents=True,exist_ok=True)
    if len(sys.argv)==3 and sys.argv[1]=='worker':
        worker(STATE/'jobs'/sys.argv[2])
    else:
        scan()
