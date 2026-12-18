"""Fixed CPU replication plan. All training and scoring use the published scripts."""
import csv, hashlib, json, os, platform, sys
from importlib.metadata import version
from pathlib import Path

TARGET = 'wti-repro'
SMOKE = 'replica-smoke-02'
STUDY = 'replica-study-01'
DATA = ('beauty', 'vk', 'yambda')
SEEDS = (2026, 2027, 2028)
# data_sha in lab-results/results/cpu-full-01/summary.json
INPUT = dict(zip(DATA, (
    'ad42f538001bddfe43d6867264e573d1e3b1b5b68c147d832adcc2de3c9db18d',
    '81b4c6b0f64a6d6820d189235848125bd94b81efb0fcd7245420e03450533b23',
    '73fe54f55aad2f34481344ecbc8ff3de70a30cb91ffe20900144e323094b613f')))
PACKAGES = {'torch':'2.6.0+cpu','numpy':'2.3.5','scipy':'1.17.0','scikit-learn':'1.8.0',
            'pyarrow':'26.0.1','matplotlib':'3.10.8'}
TABLES = ('cohorts','means','cost','coverage','curves','effects','matched','norms','purity','recovery')

def request(job, sha):
    if job not in (SMOKE, STUDY):
        raise ValueError(job)
    smoke = job == SMOKE
    return dict(job_id=job, experiment_id='wti-01', target_server=TARGET, code_sha=sha,
        environment='wti-cpu-py312', resources=dict(cpu=2, gpu_count=0, ram_gb=8, disk_gb=4),
        timeout_seconds=3600 if smoke else 86400, export_max_bytes=1800000,
        purpose=('Replacement for replica-smoke-01 on a separate pinned CPU environment'
                 if smoke else 'Repeat pilot, extend to full study, verify ranks and reproduce published statistics'),
        dependencies=[] if smoke else [SMOKE], seeds=[2026] if smoke else list(SEEDS),
        inputs=['checksums.txt','data/{beauty,vk,yambda}.npz checked against cpu-full-01'],
        argv=['python','-u','experiment.py','--out','outputs/smoke','--mode','smoke',
              '--names',*DATA,'--seeds','2026'] if smoke else
             ['python','-u','experiment.py','--out','outputs/study','--mode','full',
              '--names',*DATA,'--seeds',*map(str, SEEDS)],
        stages=['tests','preflight','inputs'] + ([] if smoke else ['pilot','verify_pilot']) +
               ['experiment','verify'] + ([] if smoke else ['analyze','matched','compare']),
        expected_outputs=['summary.json','artifacts.json','environment.json'] +
            ([] if smoke else ['pilot.json','comparison.json','tables/*.csv','tables/curves.svg']),
        recovery='One host only. Preserve run after interruptions. Inspect process and checkpoints before explicit recovery. Retry delivery of saved commit only.',
        acceptance_criteria=['Exact SHA and processed data hashes, complete rank checks and finite CE',
            '3 datasets x 4 arms through step 5' if smoke else
            '3 verified pilots, 9 Base runs, 63 warm arms to 5000 and 9 fresh to 7000. Compare 774 curve rows to reference and report deviations.'])

def stages(m):
    py = sys.executable
    smoke = m['job_id'] == SMOKE
    dirs = [f'outputs/{"smoke" if smoke else "study"}/{n}-{s}' for s in m['seeds'] for n in DATA]
    seq = [('inputs',[py,'replica.py','inputs'])]
    if not smoke:
        seq += [('pilot',[py,'-u','experiment.py','--out','outputs/study','--mode','pilot','--seeds','2026']),
                ('verify_pilot',[py,'verify.py','pilot',*dirs[:3]])]
    seq += [('experiment',[py,*m['argv'][1:]]),
            ('verify',[py,'verify.py','smoke' if smoke else 'full',*dirs])]
    if not smoke:
        seq += [('analyze',[py,'analyze.py','--out','outputs/tables']),
                ('matched',[py,'replica.py','matched']), ('compare',[py,'replica.py','compare'])]
    return seq

def check_inputs():
    from prepare import digest
    versions = {k:version(k) for k in PACKAGES}
    hashes = {k:digest(Path('data')/(k+'.npz')) for k in DATA}
    info = dict(python=platform.python_version(), packages=versions, processed=hashes,
                device='cpu', omp=os.getenv('OMP_NUM_THREADS'), openblas=os.getenv('OPENBLAS_NUM_THREADS'))
    if 'WTI_EXPORT' in os.environ:
        (Path(os.environ['WTI_EXPORT'])/'environment.json').write_text(json.dumps(info, indent=2))
    if sys.version_info[:2] != (3,12) or versions != PACKAGES or hashes != INPUT:
        raise ValueError('Environment or data mismatch: '+json.dumps(info))
    print('Environment and processed inputs match', info)

def table(file):
    with open(file, newline='') as f:
        return list(csv.DictReader(f))

def compare(out, ref, export):
    if table(out/'cohorts.csv') != table(ref/'cohorts.csv'):
        raise ValueError('Different evaluation cohort')
    def index(path):
        rows = table(path/'curves.csv')
        result = {tuple(r[k] for k in ('dataset','seed','method','step','split')):r for r in rows}
        if len(result) != 774 or len(rows) != len(result):
            raise ValueError('Incomplete checkpoints')
        return result
    a, b = index(out), index(ref)
    if a.keys() != b.keys():
        raise ValueError('Unexpected runs')
    for key in a:
        if any(a[key][k]!=b[key][k] for k in ('queries','encodable')):
            raise ValueError('Incorrect denominator')
    import math
    diff = {}
    for col in ('r10','n10','r20','n20','common_r10','common_n10','common_r20','common_n20',
                'ce1','ce2','ce3','ce4','E_norm','O_norm'):
        values = [abs(float(a[k][col])-float(b[k][col])) for k in a]
        if not all(map(math.isfinite,values)):
            raise ValueError('Non-finite metric')
        diff[col] = dict(max_abs=max(values), changed_over_1e_10=sum(x>1e-10 for x in values))
    fields = ('dataset','method','step')
    def primary(path):
        return {tuple(row[k] for k in fields):float(row['r10']) for row in table(path/'means.csv')
                if row['step'] == ('7000' if row['method']=='full' else '2000')}
    run, base = primary(out), primary(ref)
    if len(run)!=24 or run.keys()!=base.keys():
        raise ValueError('Missing primary comparison')
    details = [dict(zip(fields,k),observed=run[k],reference=base[k],delta=run[k]-base[k]) for k in run]
    result = dict(checkpoints=len(a),changes=diff,primary=details)
    (export/'comparison.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    files = json.loads((export/'artifacts.json').read_text())
    for name in [x+'.csv' for x in TABLES]+['curves.svg']:
        p = out/name
        if not p.stat().st_size:
            raise ValueError(name)
        files[str(p)] = dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    (export/'artifacts.json').write_text(json.dumps(files))
    print('Checked 774 rows. Deviations from original:', diff)

if __name__ == '__main__':
    if sys.argv[1]=='inputs':
        check_inputs()
    elif sys.argv[1]=='matched':
        from matched import matches
        matches(dest=Path('outputs/tables'))
    elif sys.argv[1]=='compare':
        compare(Path('outputs/tables'),Path('results'),Path(os.environ['WTI_EXPORT']))
    else:
        raise SystemExit('bad stage')
