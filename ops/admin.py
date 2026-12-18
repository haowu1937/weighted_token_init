"""Administrative commands only. Never invoked by a request."""
import os
from pathlib import Path
import re
import signal
import socket
import subprocess as sp
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import permanent as p
from permanent import r, require

policy_file=r.STATE/'permanent-policy.json'
legacy=r.STATE/'beauty-policy-v2.json'
pidfile=r.STATE/'permanent-pid.json'


def gpu_ids(devices):
    ids=[]
    for dev in devices:
        require(re.fullmatch(r'\d+|GPU-[a-fA-F0-9-]+',dev))
        uid=r.run('nvidia-smi','-i',dev,'--query-gpu=uuid','--format=csv,noheader')
        require(re.fullmatch(r'GPU-[a-fA-F0-9-]+',uid) and uid not in ids)
        ids.append(uid)
    require(1<=len(ids)<=2)
    return ids


def configure():
    with p.locked():
        p.migration_gate()
        p.verify_origin()
        require(Path(sys.prefix).name=='frec-gpu','wrong Python')
        require(not r.git('status','--porcelain','--untracked-files=normal'),'release modified')
        sha=r.git('rev-parse','HEAD')
        require(sha==r.ROOT.name,'use an immutable release checkout')
        old=r.read(legacy)
        require(old['target']==p.HOST and Path(old['data']).is_file())
        policy=dict(version=sha,anchor=sha,smoke_sha=sha,
                    devices=gpu_ids([old['device']]),parallel=1,
                    inputs={'beauty':old['data']},limits=dict(cpu=4,ram_gb=32,disk_gb=64))
        if policy_file.exists():
            policy=r.read(policy_file)
            if policy['version']!=sha:
                require(sys.argv[1:] == ['configure','--upgrade'],'explicit --upgrade required')
                require(not any(p.state_of(d)['execution'] not in p.END for d in (r.STATE/'jobs').glob('prm-*')))
                r.write(r.STATE/'previous-policy.json',policy)
                policy['version']=sha
        entries=p.fetch(policy)
        r.git('merge-base','--is-ancestor',sha,'origin/main')
        path='jobs/'+p.SMOKE+'.json'
        require(path in entries)
        raw,m=p.request(path)
        p.validate(m,p.SMOKE,policy)
        p.trusted(m,policy)
        r.git('push','--dry-run','origin','HEAD:refs/heads/progress/wti-access-check')
        r.write(policy_file,policy)
        print('Migration checks passed. Assigned GPU count',len(policy['devices']))


def main():
    require(socket.gethostname().split('.')[0]==p.HOST and os.geteuid()!=0)
    cmd=sys.argv[1]
    if cmd=='configure':
        configure()
    elif cmd=='ready':
        try:
            with p.locked(): p.migration_gate()
        except (FileNotFoundError, BlockingIOError, ValueError, KeyError):
            sys.exit(3)
    elif cmd=='pid':
        sys.exit(0 if pidfile.exists() and p.alive(r.read(pidfile)) else 1)
    elif cmd=='stop':
        if pidfile.exists():
            proc=r.read(pidfile)
            if p.alive(proc):
                require(hasattr(os,'pidfd_open'))
                fd=os.pidfd_open(proc['pid'])
                if p.alive(proc): signal.pidfd_send_signal(fd,signal.SIGTERM)
                for _ in range(40):
                    if not p.alive(proc): break
                    time.sleep(1)
                require(not p.alive(proc),'scanner still running')
    elif cmd=='resolve':
        with p.locked():
            require(len(sys.argv)==4 and sys.argv[3]=='--confirmed-idle' and re.fullmatch(p.JOB,sys.argv[2]))
            d=r.STATE/'jobs'/sys.argv[2]
            s=p.state_of(d)
            require(s['execution']=='STATE_UNKNOWN' and not p.alive(s))
            if (d/'launcher.json').exists():
                require(not p.alive(r.read(d/'launcher.json')))
            require(not p.alive(dict(pid=s.get('child'),start_id=s.get('child_start'),boot=s.get('boot'))))
            require(not (d/'sha').exists() and not (d/'delivered.json').exists())
            require(p.file_hash(d/'request.json')==s['request_sha256'])
            if (d/'worker.json').exists():
                with (d/'unknown-evidence.json').open('xb') as f:
                    f.write((d/'worker.json').read_bytes())
            s.update(execution='FAILED',ended=time.time(),reason='operator_confirmed_interruption')
            s.setdefault('python','unknown')
            s.setdefault('stage','launch')
            r.write(d/'worker.json',s)
    elif cmd=='devices':
        with p.locked():
            require(not any(p.state_of(d)['execution'] not in p.END for d in (r.STATE/'jobs').glob('prm-*')))
            cfg=r.read(policy_file)
            cfg['devices']=gpu_ids(sys.argv[2:])
            cfg['parallel']=len(cfg['devices'])
            r.write(policy_file,cfg)
    elif cmd=='restore':
        with p.locked():
            require(not any(p.state_of(d)['execution'] not in p.END for d in (r.STATE/'jobs').glob('prm-*')))
            prior=r.read(r.STATE/'previous-policy.json')
            require(re.fullmatch(p.SHA,prior['version']))
            r.write(policy_file,prior)
            print(prior['version'])
    else:
        raise SystemExit(2)

if __name__=='__main__': main()
