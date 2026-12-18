"""Paper evaluation hooks loaded inside the authors' training scripts."""
import hashlib, json, math, os, time
from pathlib import Path
import torch

OUT=Path(os.environ['WTI_EXPORT'])
STAGE=os.environ['BEAUTY_STAGE']
GRID=json.loads(os.environ['BEAUTY_EPOCHS'])
LIMIT=int(os.environ['BEAUTY_LIMIT'])
ROWS={}
COHORT={}

def restrict(data):
    if not GRID:
        data.eval_samples=[]
        return
    old=int(os.environ['BEAUTY_OLD'])
    test=int(os.environ['BEAUTY_TEST'])
    assert test in (8,9) and old<=test
    frame=data.all_interactions
    known=set(data._get_interactions_by_part(0,old)['item_id'].unique().to_list())
    # Filter before history truncation and the inner join. Keep Full's own
    # candidate catalog as specified by the authors' Full command.
    data.all_interactions=frame.filter(frame['item_id'].is_in(sorted(known)))
    data.eval_samples=data._create_eval_samples(test,test+1)
    data.all_interactions=frame
    if LIMIT:
        data.eval_samples=data.eval_samples[:LIMIT]
    assert data.eval_samples
    cohort=[(r['user.ids'],r['item.ids'],r['label.ids']) for r in data.eval_samples]
    COHORT.update(users=len(cohort),targets=sum(len(r[2]) for r in cohort),catalog=len(known),
                  fingerprint=hashlib.sha256(json.dumps(cohort).encode()).hexdigest())

def save(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,allow_nan=False))
    tmp.replace(path)

def evaluate_epoch(model,loader,epoch,loss,steps):
    assert math.isfinite(loss) and steps>0
    progress=dict(stage=STAGE,epoch=epoch,steps=steps*epoch,loss=loss,time=time.time())
    save(OUT/'progress.json',progress)
    if epoch not in GRID:
        return
    model.eval()
    totals={k+str(c):0.0 for k in ('recall@','ndcg@') for c in (10,100,500)}
    seen=0
    with torch.inference_mode():
        for i,batch in enumerate(loader):
            _,metrics=model(batch)
            size=len(batch['label.length'])
            seen+=size
            for key in totals:
                totals[key]+=float(metrics[key])*size
            if i%50==0:
                save(OUT/'progress.json',dict(progress,users_scored=seen,time=time.time()))
    assert seen==COHORT['users']
    scores={k:v/seen for k,v in totals.items()}
    assert all(0<=v<=1.000001 for v in scores.values())
    ROWS[epoch]=dict(COHORT,**scores,loss=loss,training_steps=steps*epoch)
    save(OUT/(STAGE+'.json'),ROWS)
    model.train()
