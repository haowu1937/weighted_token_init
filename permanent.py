"""Resident mode of the WTI Git runner. Only pinned releases import this module."""
import contextlib
import fcntl
import hashlib
import json
import logging
from logging.handlers import RotatingFileHandler
import math
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess as sp
import sys
import time
import runner as r

HOST = 'aistar-server2'
PREFIX = 'prm-'
SMOKE = 'prm-smoke-001'
JOB = r'prm-[a-z0-9][a-z0-9-]{0,57}'
SHA = r'[0-9a-f]{40}'
KEY = r'[a-z][a-z0-9_-]{0,47}'
END = {'COMPLETED','FAILED','CANCELLED'}
BOOT = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
LOG = logging.getLogger('wti')
ORIGINS = {'git@github.com:'+r.REPO+'.git','https://github.com/'+r.REPO+'.git',
           'ssh://git@github.com/'+r.REPO+'.git'}
ORIGINS |= {url[:-4] for url in ORIGINS}
STOP = False
GiB = 2**30


def require(ok, reason='invalid'):
    if not ok:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def limited(path, limit=65536):
    require(not path.is_symlink() and path.is_file() and path.stat().st_size<=limit)
    return r.read(path)


def safe_metrics(data, allowed=None):
    require(type(data) is dict and 0<len(data)<=256)
    if allowed is not None:
        require(set(data)==set(allowed))
    for k,v in data.items():
        require(re.fullmatch(r'[a-z][a-z0-9_@.-]{0,47}', k))
        require(not re.search('password|secret|credential|api_key|user_id|item_id|access_token',k))
        require(type(v) in (float,int) and math.isfinite(v))
    return data


def verify_origin():
    for flags in ([], ['--push']):
        require(r.git('remote','get-url',*flags,'--all','origin') in ORIGINS,'wrong origin')


def validate(m, name, policy):
    require(set(m)==set('schema job_id experiment_id target_server code_sha environment argv resources dependencies timeout_seconds expected_outputs acceptance_criteria recovery inputs metrics export_max_bytes'.split()))
    require(m['schema']==3 and re.fullmatch(JOB,name) and name==m['job_id'])
    require(m['target_server']==HOST and m['environment']=='frec-gpu')
    require(re.fullmatch(KEY,m['experiment_id']) and re.fullmatch(SHA,m['code_sha']))
    args=m['argv']
    require(type(args) is list and 3<=len(args)<=67 and args[:2]==['python','-u'])
    require(re.fullmatch(r'experiments/[a-z][a-z0-9_]{0,60}\.py',args[2]))
    require(all(re.fullmatch(r'--[a-z][a-z0-9_-]{0,40}=[a-zA-Z0-9_.,+@-]{1,128}',x)
                and '..' not in x for x in args[3:]))
    require(len({a.split('=')[0] for a in args[3:]})==len(args)-3)
    for k in ('dependencies','inputs','metrics','acceptance_criteria'):
        v=m[k]
        require(type(v) is list and len(v)<=256 and len(set(v))==len(v))
    require(all(re.fullmatch(JOB,d) and name!=d for d in m['dependencies']))
    require(all(re.fullmatch(KEY,i) and i in policy['inputs'] for i in m['inputs']))
    require(m['expected_outputs']==['summary.json'])
    safe_metrics({key:0 for key in m['metrics']})
    require(m['acceptance_criteria'] and all(isinstance(s,str) and 1<=len(s)<=500 for s in m['acceptance_criteria']))
    rec=m['recovery']
    require(set(rec)=={'mode','parent'} and rec['mode']=='new_id_only')
    require(rec['parent'] is None or (re.fullmatch(JOB,rec['parent']) and rec['parent']!=name))
    require(type(m['timeout_seconds']) is int and 1<=m['timeout_seconds']<=86400)
    require(m['export_max_bytes']==128000)
    res=m['resources']
    require(set(res)=={'cpu','ram_gb','disk_gb','gpu_count','gpu_memory_gb'})
    require(all(type(v) is int for v in res.values()))
    for k in ('cpu','ram_gb','disk_gb'):
        require(1<=res[k]<=policy['limits'][k])
    require((res['gpu_count']==0 and res['gpu_memory_gb']==0) or
            (res['gpu_count']==1 and 1<=res['gpu_memory_gb']<=32))
    if name==SMOKE:
        require(args==['python','-u','experiments/link_smoke.py'] and not m['dependencies']
                and not res['gpu_count'] and not m['inputs'] and m['timeout_seconds']<=120)
    else:
        require(SMOKE in m['dependencies'],'missing smoke gate')


def trusted(m,policy):
    sha=m['code_sha']
    r.git('merge-base','--is-ancestor',policy['anchor'],sha)
    r.git('merge-base','--is-ancestor',sha,'origin/main')
    require(r.git('rev-parse',sha+'^{commit}')==sha)
    entry=m['argv'][2]
    blob=r.git('ls-tree',sha,'--',entry)
    require(re.fullmatch(r'100(644|755) blob [0-9a-f]{40}\t'+re.escape(entry),blob),'bad entrypoint')
    if m['job_id']==SMOKE:
        require(sha==policy['smoke_sha'])


def gpu_info(devices):
    available={}
    for device in devices:
        require(re.fullmatch(r'[0-9]+|GPU-[a-fA-F0-9-]+',device))
        def query(kind):
            return sp.check_output(['nvidia-smi','-i',device,'--query-'+kind,
                     '--format=csv,noheader,nounits'],timeout=10,text=True,stderr=sp.PIPE).strip()
        free=int(query('gpu=memory.free'))
        if not query('compute-apps=pid'):
            available[device]=free
    return available


def capacity():
    kb=int(re.search(r'MemAvailable:\s+(\d+)',Path('/proc/meminfo').read_text())[1])
    mem=kb*1024
    cpus=sorted(os.sched_getaffinity(0))
    cg=Path('/sys/fs/cgroup')
    rel=next((x[3:] for x in Path('/proc/self/cgroup').read_text().splitlines() if x.startswith('0::')), '')
    if '..' not in Path(rel).parts and (cg/rel.lstrip('/')).is_dir():
        cg=cg/rel.lstrip('/')
    for base in [cg,*cg.parents]:
        if not base.is_relative_to('/sys/fs/cgroup'): break
        if (base/'memory.max').is_file():
            limit=(base/'memory.max').read_text().strip()
            if limit!='max': mem=min(mem,int(limit)-int((base/'memory.current').read_text()))
        if (base/'cpu.max').is_file():
            quota,period=(base/'cpu.max').read_text().split()
            if quota!='max': cpus=cpus[:max(1,int(quota)//int(period))]
    return cpus,mem,shutil.disk_usage(r.STATE).free


def allocate(res,busy,free,policy):
    if len(busy)>=policy['parallel']: return None
    cpus,mem,disk=capacity()
    for b in busy:
        cpus=[c for c in cpus if c not in b['cores']]
        mem-=b['ram_gb']*GiB
        disk-=b['disk_gb']*GiB
    if len(cpus)<res['cpu'] or mem<res['ram_gb']*GiB or disk<res['disk_gb']*GiB: return None
    device=''
    if res['gpu_count']:
        device=next((x for x in policy['devices'] if free.get(x,0)>=1024*res['gpu_memory_gb']
                     and all(b['device']!=x for b in busy)),None)
        if not device: return None
    return dict(res,device=device,cores=cpus[:res['cpu']])


def alive(s):
    pid=s.get('pid')
    if not pid or s.get('boot')!=BOOT or not s.get('start_id'): return False
    try:
        return r.identity(pid)==s['start_id'] and Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
    except OSError:
        return False


def public(s):
    return {k:s[k] for k in ('job','actual_sha','request_sha256','stage','execution','started','ended',
        'heartbeat','last_progress','progress','exit_code','reason','last_completed','error_type','usage') if k in s}


def export_bundle(d,m,s,dest):
    # No arbitrary request fields, logs, attachments, paths, or strings supplied by experiments.
    r.write(dest/'status.json',public(s))
    r.write(dest/'request.json',{k:m[k] for k in ('job_id','code_sha','experiment_id','schema','resources','target_server','environment')})
    r.write(dest/'environment.json',dict(runner=s['version'],python=s['python'],gpu_count=m['resources']['gpu_count']))
    if s['execution']=='COMPLETED':
        metrics=safe_metrics(limited(d/'checked.json'),m['metrics'])
        r.write(dest/'summary.json',metrics)
    r.write(dest/'artifacts.json',s.get('artifacts',{}))
    if 'frames' in s:
        r.write(dest/'diagnostics.json',dict(frames=s['frames'],exception=s.get('exception','unknown')))


def child_env(m,a,policy,out):
    env={k:os.environ[k] for k in ('HOME','LANG','PATH','LD_LIBRARY_PATH','CONDA_PREFIX','CUDA_HOME') if k in os.environ}
    env.update(CUDA_VISIBLE_DEVICES=a['device'],CUDA_DEVICE_ORDER='PCI_BUS_ID',
               WTI_OUTPUT=str(out),PYTHONNOUSERSITE='1',OMP_NUM_THREADS=str(a['cpu']),
               OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS=str(a['cpu']))
    for alias in m['inputs']:
        path=Path(policy['inputs'][alias])
        require(path.is_absolute() and path.exists() and os.access(path,os.R_OK),'missing input')
        env['WTI_INPUT_'+alias.upper()]=str(path)
    return env


def diagnostics(d,s):
    if not (d/'log').is_file(): return
    with (d/'log').open('rb') as f:
        f.seek(max(0,os.fstat(f.fileno()).st_size-8192))
        tail=f.read().decode(errors='replace')
    s['frames']=[int(n) for n in re.findall(r'File "[^"]+\.py", line (\d{1,8})',tail)[-8:]]
    kinds=re.findall(r'^(ValueError|AssertionError|RuntimeError|FileNotFoundError|ImportError|ModuleNotFoundError|TypeError|MemoryError|OutOfMemoryError|KeyError|IndexError|OSError)\b',tail,re.M)
    if kinds: s['exception']=kinds[-1]


def terminate(p):
    if p.poll() is not None: return
    with contextlib.suppress(ProcessLookupError):
        os.killpg(p.pid,signal.SIGCONT)
        os.killpg(p.pid,signal.SIGTERM)
    try: p.wait(timeout=10)
    except sp.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError): os.killpg(p.pid,signal.SIGKILL)
        p.wait()


def worker(d):
    # A supervisor owns its child. Scanners never signal a PID reconstructed from disk.
    with (d/'started').open('x') as mark: mark.write(str(time.time()))
    s=r.read(d/'claim.json')
    s.update(pid=os.getpid(),start_id=r.identity(os.getpid()),boot=BOOT,execution='RUNNING',
             heartbeat=time.time(),stage='preflight',python=sys.version.split()[0])
    state=d/'worker.json'
    r.write(state,s)
    child=None
    try:
        policy=r.read(d/'policy.json')
        m=r.read(d/'request.json')
        require(file_hash(d/'request.json')==s['request_sha256'])
        validate(m,d.name,policy)
        a=s['allocation']
        os.sched_setaffinity(0,a['cores'])
        out=d/'output'
        out.mkdir()
        (out/'probe').touch()
        (out/'probe').unlink()
        env=child_env(m,a,policy,out)
        src=d/'src'
        r.git('worktree','add','--detach',str(src),m['code_sha'])
        s['actual_sha']=r.git('rev-parse','HEAD',cwd=src)
        require(s['actual_sha']==m['code_sha'])
        entry=src/m['argv'][2]
        require(entry.resolve()==entry and entry.is_file())
        if a['device']:
            require(gpu_info([a['device']]).get(a['device'],0)>=1024*a['gpu_memory_gb'],'busy GPU')
        s.update(stage='experiment',last_completed='preflight')
        with (d/'log').open('ab') as log:
            cmd=[sys.executable,'-I','-u',str(r.ROOT/'ops'/'execute.py'),*m['argv'][2:]]
            child=sp.Popen(cmd,cwd=src,stdin=sp.DEVNULL,stdout=log,stderr=log,
                           start_new_session=True,env=env,close_fds=True)
            s.update(child=child.pid,child_start=r.identity(child.pid))
            paused=False
            while child.poll() is None:
                now=time.time()
                action=r.read(d/'action.json')['action'] if (d/'action.json').exists() else 'run'
                if action=='cancel' or now-s['started']>m['timeout_seconds']:
                    s['reason']='cancel' if action=='cancel' else 'timeout'
                    terminate(child)
                    break
                if paused!=(action=='pause'):
                    paused=not paused
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(child.pid,signal.SIGSTOP if paused else signal.SIGCONT)
                s.update(execution='PAUSED' if paused else 'RUNNING',heartbeat=now)
                try:
                    v=safe_metrics(limited(out/'progress.json',2048))
                    require(set(v)<={'epoch','step','loss','users_scored','checkpoint_step'})
                    if v!=s.get('progress'): s.update(progress=v,last_progress=now)
                except (OSError,ValueError,TypeError): pass
                try:
                    stat=Path(f'/proc/{child.pid}/stat').read_text().rsplit(')',1)[1].split()
                    s['usage']=dict(rss_kib=int(stat[21])*os.sysconf('SC_PAGE_SIZE')//1024,
                                   cpu_seconds=(int(stat[11])+int(stat[12]))/os.sysconf('SC_CLK_TCK'))
                except (OSError,IndexError): pass
                r.write(state,s)
                time.sleep(1)
            s['exit_code']=child.wait()
        if s['exit_code'] or s.get('reason'): raise RuntimeError('experiment')
        s.update(stage='verify',last_completed='experiment')
        summary=out/'summary.json'
        metrics=safe_metrics(limited(summary),m['metrics'])
        r.write(d/'checked.json',metrics)
        s['artifacts']={'output/summary.json':dict(sha256=file_hash(summary),bytes=summary.stat().st_size)}
        checkpoint=out/'checkpoint.pt'
        if checkpoint.is_file() and not checkpoint.is_symlink():
            s['artifacts']['output/checkpoint.pt']=dict(sha256=file_hash(checkpoint),bytes=checkpoint.stat().st_size)
        s.update(execution='COMPLETED',last_completed='verify')
    except Exception as exc:
        if child: terminate(child)
        s.update(execution='CANCELLED' if s.get('reason')=='cancel' else 'FAILED',
                 error_type=type(exc).__name__)
        if hasattr(exc,'returncode'): s['exit_code']=exc.returncode
        diagnostics(d,s)
        import traceback
        with (d/'supervisor.log').open('a') as log: traceback.print_exc(file=log)
    s.update(ended=time.time(),heartbeat=time.time())
    r.write(state,s)


def snapshot(branch,obj):
    """Single compact JSON, append-only. A racing writer loses a normal fast-forward push."""
    ref='refs/heads/progress/'+branch
    remote=r.git('ls-remote','--heads','origin',ref)
    parents=[]
    if remote:
        parent=remote.split()[0]
        r.git('fetch','--no-tags','origin',ref)
        parents=['-p',parent]
    body=json.dumps(obj,indent=2,allow_nan=False)+'\n'
    require(len(body)<64000)
    def pipe(args,data):
        return sp.check_output(['git',*args],cwd=r.ROOT,input=data,text=True,timeout=30,stderr=sp.PIPE).strip()
    blob=pipe(['hash-object','-w','--stdin'],body)
    tree=pipe(['mktree'],'100644 blob '+blob+'\tprogress.json\n')
    commit=r.git('commit-tree',tree,*parents,'-m','Observe '+branch)
    r.git('push','origin',commit+':'+ref)


def observe(folder,name,record,force=False):
    path=folder/(name+'.json')
    prev=r.read(path) if path.exists() else {}
    sig=[record.get(k) for k in ('execution','delivery','acceptance','reason')]
    now=time.time()
    if force or sig!=prev.get('sig') or (record.get('execution') not in END and now-prev.get('time',0)>=600):
        snapshot(name,dict(record,timestamp=now))
        r.write(path,dict(time=now,sig=sig))


def action(entries,name):
    key='control/'+name+'.json'
    if key not in entries: return 'run'
    ctrl=json.loads(r.git('show','origin/lab-requests:'+key))
    require(ctrl.get('job_id',name)==name)
    act=ctrl['action']
    require(act in ('pause','run','resume','cancel'))
    return 'run' if act=='resume' else act


def backoff(failures):
    return min(900,60*2**min(4,max(0,failures-1)))


def state_of(d):
    claim=r.read(d/'claim.json')
    if not (d/'worker.json').exists():
        if time.time()-claim['started']>60:
            claim.update(execution='STATE_UNKNOWN',reason='missing_supervisor')
        return claim
    s=r.read(d/'worker.json')
    if s['execution'] not in END and not alive(s):
        s.update(execution='STATE_UNKNOWN',reason='check_worker_and_child')
    return s


def request(path):
    ref='origin/lab-requests:'+path
    require(int(r.git('cat-file','-s',ref))<=16384)
    raw=sp.check_output(['git','show',ref],cwd=r.ROOT,timeout=20,stderr=sp.PIPE)
    return raw,json.loads(raw)


def claim(d,raw,a,policy):
    d.mkdir(mode=0o700)
    (d/'request.json').write_bytes(raw)
    r.write(d/'policy.json',policy)
    s=dict(job=d.name,started=time.time(),execution='CLAIMED',allocation=a,
           request_sha256=digest(raw),version=policy['version'])
    r.write(d/'claim.json',s)
    with (d/'supervisor.log').open('ab') as log:
        proc=sp.Popen([sys.executable,str(r.ROOT/'permanent.py'),'worker',d.name],
                      cwd=r.ROOT,stdin=sp.DEVNULL,stdout=log,stderr=log,
                      start_new_session=True,close_fds=True)
    r.write(d/'launcher.json',dict(pid=proc.pid,start_id=r.identity(proc.pid),boot=BOOT))
    return s


def complete_dep(dep,entries):
    d=r.STATE/'jobs'/dep
    if not (d/'worker.json').exists() or not (d/'sha').exists(): return False
    if not r.accepted(dep,'origin/lab-requests',entries): return False
    receipt=json.loads(r.git('show',f'origin/lab-requests:receipts/{dep}.json'))
    return (receipt.get('request_sha256')==file_hash(d/'request.json') and
            'jobs/'+dep+'.json' in entries and
            digest(request('jobs/'+dep+'.json')[0])==receipt['request_sha256'])


def deliver(d,s):
    delivery=d/'delivery-state.json'
    if (d/'delivered.json').exists():
        return 'BRANCH' if r.read(d/'delivered.json')['state']=='BRANCH' else 'DELIVERED'
    prev=r.read(delivery) if delivery.exists() else {}
    if prev.get('retry',0)>time.time(): return 'DELIVERY_FAILED'
    try:
        require(file_hash(d/'request.json')==s['request_sha256'])
        r.publish(d,r.read(d/'request.json'),s)
        r.write(delivery,dict(at=time.time(),failures=0))
        if (d/'delivered.json').exists(): return deliver(d,s)
        return 'PUBLISHING'
    except Exception as exc:
        n=prev.get('failures',0)+1
        LOG.exception('delivery failed %s',d.name)
        r.write(delivery,dict(failures=n,error=type(exc).__name__,retry=time.time()+backoff(n)))
        return 'DELIVERY_FAILED'


def reconcile(policy,entries):
    jobs=r.STATE/'jobs'
    monitor=r.STATE/'observations'
    monitor.mkdir(exist_ok=True)
    busy=[]
    records={}
    errors=[]
    unknown=False
    for d in sorted(jobs.glob('prm-*')):
        if not re.fullmatch(JOB,d.name) or not d.is_dir(): continue
        try:
            s=state_of(d)
            rec=records[d.name]=public(s)
            if s['execution'] in END:
                rec['delivery']=deliver(d,s)
                if rec['delivery']=='DELIVERY_FAILED': errors.append('delivery')
                rec['acceptance']='NOT_REVIEWED'
                if 'receipts/'+d.name+'.json' in entries:
                    rec['acceptance']='ACCEPTED' if complete_dep(d.name,entries) else 'NOT_ACCEPTED'
            else:
                busy.append(s['allocation'])
                if s['execution']=='STATE_UNKNOWN': unknown=True
                act=action(entries,d.name)
                prev=d/'action.json'
                if not prev.exists() or r.read(prev)['action']!=act:
                    r.write(prev,dict(action=act))
        except Exception:
            LOG.exception('cannot reconcile %s',d.name)
            unknown=True
            records[d.name]=dict(job=d.name,execution='STATE_UNKNOWN')
            errors.append('state')
    try:
        free=gpu_info(policy['devices'])
    except Exception:
        LOG.exception('GPU query failed')
        free={}
        errors.append('gpu_query')
    pending=0
    remote_jobs=None
    for path in sorted(entries):
        if not re.fullmatch(r'jobs/'+JOB+r'\.json',path): continue
        name=Path(path).stem
        if name in records or 'receipts/'+name+'.json' in entries: continue
        rec=records[name]=dict(job=name,execution='PENDING')
        d=jobs/name
        if remote_jobs is None:
            remote_jobs={line.split()[1] for line in r.git('ls-remote','--heads','origin',
                'refs/heads/result/prm-*','refs/heads/progress/prm-*').splitlines()}
        conflict=monitor/(name+'.conflict')
        prior=monitor/(name+'.json')
        admitted=monitor/(name+'.admitted')
        if (admitted.exists() or 'refs/heads/result/'+name in remote_jobs or
                ('refs/heads/progress/'+name in remote_jobs and not prior.exists())):
            conflict.touch()
        if conflict.exists():
            rec.update(execution='STATE_UNKNOWN',reason='unreconciled_remote_work')
            errors.append('remote_conflict')
            unknown=True
            continue
        try:
            raw,m=request(path)
            if m.get('target_server')!=HOST:
                del records[name]
                continue
            validate(m,name,policy)
            rec['request_sha256']=digest(raw)
            frozen=monitor/(name+'.digest')
            if frozen.exists():
                require(frozen.read_text()==digest(raw),'changed manifest')
            else:
                with frozen.open('x') as out: out.write(digest(raw))
            act=action(entries,name)
            if act=='cancel' or (monitor/(name+'.cancelled')).exists():
                (monitor/(name+'.cancelled')).touch()
                rec.update(execution='CANCELLED',reason='cancel_before_claim')
                continue
            pending+=1
            if act=='pause' or (r.STATE/'PAUSE').exists():
                rec.update(execution='PAUSED',reason='admission_paused')
                continue
            if unknown:
                rec.update(execution='BLOCKED',reason='unknown_local_work')
                continue
            if not all(complete_dep(dep,entries) for dep in m['dependencies']):
                rec.update(execution='BLOCKED',reason='dependency_not_accepted')
                continue
            trusted(m,policy)
            a=allocate(m['resources'],busy,free,policy)
            if not a:
                rec['reason']='waiting_for_resources'
                continue
            if any(not Path(policy['inputs'][i]).exists() for i in m['inputs']):
                rec.update(execution='BLOCKED',reason='missing_input')
                continue
            with admitted.open('x') as marker: marker.write(digest(raw))
            s=claim(d,raw,a,policy)
            records[name]=public(s)
            busy.append(a)
            pending-=1
            LOG.info('Claimed %s at %s',name,m['code_sha'])
        except Exception as exc:
            LOG.exception('rejected or unavailable %s',name)
            if d.exists():
                unknown=True
                rec.update(execution='STATE_UNKNOWN',reason='inspect_claim')
            else:
                rec.update(execution='BLOCKED',reason='invalid_or_untrusted')
            errors.append(type(exc).__name__)
    for name,obj in records.items():
        if (monitor/(name+'.conflict')).exists(): continue
        try: observe(monitor,name,obj)
        except Exception:
            LOG.exception('progress failed %s',name)
            errors.append('progress')
    return dict(status='ATTENTION' if errors or unknown else 'ONLINE',
                runner_version=policy['version'],last_successful_scan=time.time(),
                current_job_ids=[k for k,v in records.items() if v['execution'] in
                                 ('CLAIMED','RUNNING','STATE_UNKNOWN') or
                                 (v['execution']=='PAUSED' and (jobs/k).exists())],
                pending_job_count=pending,
                available_assigned_gpus=sum(x not in {b['device'] for b in busy} for x in free),
                last_error=errors[-1] if errors else ('unknown_worker' if unknown else None),
                admission_paused=(r.STATE/'PAUSE').exists(),delivery_mode=os.environ.get('WTI_DELIVERY','pr'))


def fetch(policy):
    verify_origin()
    r.git('fetch','--atomic','--no-tags','origin',*[f'refs/heads/{b}:refs/remotes/origin/{b}'
          for b in ('main','lab-requests','lab-results')])
    r.git('merge-base','--is-ancestor',policy['anchor'],'origin/main')
    return set(r.git('ls-tree','-r','--name-only','origin/lab-requests').splitlines())


def tick(policy):
    path=r.STATE/'permanent-status.json'
    prev=r.read(path) if path.exists() else {}
    start=time.time()
    try:
        entries=fetch(policy)
        status=reconcile(policy,entries)
        failures=0
        observe(r.STATE/'observations','runner-'+HOST,status,
                force=prev.get('status')!=status['status'] or prev.get('failures',0)>0)
    except Exception as exc:
        LOG.exception('scan failed')
        failures=prev.get('failures',0)+1
        status=dict(prev,status='RETRY',last_error=type(exc).__name__,error_code=getattr(exc,'returncode',None))
    delay=backoff(failures) if failures else max(1,60-(time.time()-start))
    status.update(timestamp=time.time(),failures=failures,next_scan=time.time()+delay)
    r.write(path,status)
    LOG.info('scan %s active=%s pending=%s next=%.1fs',status['status'],
             status.get('current_job_ids'),status.get('pending_job_count'),delay)
    return delay


@contextlib.contextmanager
def locked():
    with (r.STATE/'service.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def migration_gate():
    # Match the immutable successful v2 study, including final aggregation.
    for seed in range(42,52):
        name=f'beauty-letter-s{seed}-02'
        d=r.STATE/'jobs'/name
        w=r.read(d/'worker.json')
        v=r.read(d/'verified.json')
        require(w['job']==v['job']==name and w['execution']=='COMPLETED' and w['exit_code']==0
                and w['actual_sha']=='0fafc68b7ba10a6f6d5c88966fb97b276f87b5bf' and
                v['seed']==seed and not v['smoke'] and v['beam_constraint']=='prefix_table_v1'
                and set(v['metrics'])=={'ft-old','ft-new','hungarian','full'}
                and r.read(d/'delivered.json')['headRefOid']==(d/'sha').read_text().strip(),
                'incomplete '+name)
    require(set(v['ten_seed_means'])==set(v['metrics']),'missing ten-seed summary')


def stop(*unused):
    global STOP
    STOP=True


def serve(policy):
    with locked():
        migration_gate()
        require(policy['version']==r.git('rev-parse','HEAD'))
        require(not r.git('status','--porcelain','--untracked-files=normal'),'modified runner')
        require(len(policy['devices']) in (1,2) and len(set(policy['devices']))==len(policy['devices']))
        require(1<=policy['parallel']<=2 and policy['parallel']<=len(policy['devices']))
        signal.signal(signal.SIGTERM,stop)
        signal.signal(signal.SIGINT,stop)
        r.write(r.STATE/'permanent-pid.json',dict(pid=os.getpid(),start_id=r.identity(os.getpid()),boot=BOOT))
        while not STOP and not (r.STATE/'permanent.disabled').exists():
            delay=tick(policy)
            until=time.monotonic()+delay
            while not STOP and time.monotonic()<until:
                time.sleep(min(1,max(0,until-time.monotonic())))


if __name__=='__main__':
    require(__debug__ and socket.gethostname().split('.')[0]==HOST and os.geteuid()!=0)
    if len(sys.argv)==3 and sys.argv[1]=='worker':
        require(re.fullmatch(JOB,sys.argv[2]))
        worker(r.STATE/'jobs'/sys.argv[2])
    elif sys.argv[1:]==['serve']:
        handler=RotatingFileHandler(r.STATE/'permanent.log',maxBytes=5*1024*1024,backupCount=5)
        handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        LOG.addHandler(handler)
        LOG.setLevel(logging.INFO)
        serve(r.read(r.STATE/'permanent-policy.json'))
    else:
        raise SystemExit('Expected serve or worker')
