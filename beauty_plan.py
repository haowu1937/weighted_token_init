"""AI*2 jobs. Only this fixed plan can use the Beauty GPU worker."""
import os, re, socket, subprocess
from pathlib import Path

TARGET = 'aistar-server2'
UPSTREAM = '133692ecd4ebf27f4d925a261952f8f6dec5d41c'
RAW_SHA = 'e5925ec99023f1dc9c7d3dff7ef34cfeacd40d1b981b5525e1e4ba9c8abc18fe'
SMOKE = 'beauty-letter-smoke-01'
SEEDS = list(range(42,52))
STUDIES = {f'beauty-letter-s{seed}-01':seed for seed in SEEDS}
FIRST = next(iter(STUDIES))
JOBS = [SMOKE,*STUDIES]
REFERENCE = {'ft-old':[.0150,.0757,.1645], 'ft-new':[.0151,.0876,.1573],
             'hungarian':[.0175,.0892,.1756], 'full':[.0254,.0910,.1992]}

def request(job, sha):
    assert job in JOBS and re.fullmatch('[a-f0-9]{40}',sha)
    smoke = job == SMOKE
    return dict(job_id=job, experiment_id='beauty-letter-table2-v1',
        purpose='Validation-only GPU pipeline check' if smoke else 'Reproduce Table 2 Beauty collaborative baselines',
        target_server=TARGET, code_sha=sha, environment='frec-gpu+beauty-venv',
        argv=['python','-u','beauty_run.py',job],
        resources=dict(gpu_count=1,gpu_memory_gb=22,cpu=2,ram_gb=8,disk_gb=6,
                       device='one operator-assigned GPU, no sharing'),
        timeout_seconds=7200 if smoke else 86400, export_max_bytes=128000,
        dependencies=[] if smoke else [SMOKE], budget_source=FIRST if not smoke else None,
        upstream='iskbaga/semantic-id-alignment@'+UPSTREAM, seeds=[STUDIES.get(job,42)],
        inputs=['BEAUTY_RAW (reviews_Beauty_5.json.gz)',RAW_SHA],
        methods=list(REFERENCE),beam=500,cutoffs=[10,100,500],
        blocks='1-7 / 8 / 9 (limited validation users)' if smoke else '1-8 / 9 / 10 (all eligible users)',
        expected_outputs=['summary.json','environment.json','artifacts.json','status.json'],
        recovery='Keep job state, stage logs and checkpoints. Never replay a claim. Use a linked recovery ID after inspecting failure.',
        acceptance_criteria=['Pinned official code, CUDA and 198502 interactions, 22363 users, 12101 items',
           'Four arms with identical eligible user and target fingerprint, finite Recall and nDCG at all three cutoffs',
           'Smoke is excluded from paper metrics. Review gaps against Table 2 without selecting by test recall.'])

def gpu_ready(device):
    if socket.gethostname().split('.')[0]!=TARGET or not re.fullmatch(r'[0-9]+|GPU-[0-9a-fA-F-]+',device):
        raise ValueError('check assigned host and device')
    def query(q):
        return subprocess.check_output(['nvidia-smi','-i',device,'--query-'+q,'--format=csv,noheader,nounits'],
                                       text=True,timeout=10).strip()
    return int(query('gpu=memory.free'))>=22528 and not query('compute-apps=pid')

def allowed(job, state, read):
    if job not in STUDIES or job==FIRST:
        return True
    lead=state/'jobs'/FIRST
    return (lead/'delivered.json').is_file() and read(lead/'worker.json')['execution']=='COMPLETED' and (lead/'verified.json').is_file()

def publish_progress(d,s,git):
    """One bounded status per stage, at most every 10 minutes. No logs or hardware IDs."""
    import hashlib,json,time
    last=d/'last_push'
    if last.exists() and time.time()-last.stat().st_mtime<600:
        return
    ref='refs/heads/progress/'+d.name
    remote=git('ls-remote','--heads','origin',ref)
    parent=remote.split()[0] if remote else git('rev-parse','origin/lab-results')
    if remote:
        git('fetch','--no-tags','origin',ref)
        previous=json.loads(git('show',parent+':progress.json'))
        if previous['started']!=s['started']:
            raise ValueError('different worker claim')
    status={k:s.get(k) for k in ('job','actual_sha','execution','started','heartbeat','last_update')}
    status['request_sha256']=hashlib.sha256((d/'request.json').read_bytes()).hexdigest()
    f=d/'progress-public.json'
    f.write_text(json.dumps(status,indent=2)+'\n')
    blob=git('hash-object','-w',str(f))
    tree=subprocess.check_output(['git','mktree'],cwd=d/'src',input='100644 blob '+blob+'\tprogress.json\n',
                                  timeout=15,text=True).strip()
    commit=git('commit-tree',tree,'-p',parent,'-m','Progress '+d.name)
    git('push','origin',commit+':'+ref)
    last.touch()
