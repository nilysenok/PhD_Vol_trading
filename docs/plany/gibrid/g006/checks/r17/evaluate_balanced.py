"""Same frozen panels, exact balanced rational sums, sealed quarters retained."""
from pathlib import Path
import gzip,sys,subprocess,hashlib
from evaluate_run import load,restore_fit,restore_query
from timeline import blocks,evaluate_mask
from source import HERE
from engine import label
from storage import write
from ledger import score
from account_r17 import verdict
from reuse import internal_decision


def run():
    original=HERE/'own';out=HERE/'own_eval_balanced';out.mkdir(exist_ok=False)
    if not(original/'LOCK.jsonl.gz').exists():raise PermissionError('all18 freeze')
    import json
    if not json.loads((HERE/'EVALUATION_PERMISSION.json').read_text())['evaluate_own_frozen']:raise PermissionError('evaluation permission')
    allrows=[];decisions=[];dates=[];reused=[];done=0
    for branch,year in [('E2016',2016),('E2018',2018)]:
        for block,c,stop in blocks(year):
            tag=branch+'_'+block
            queries=[restore_query(r)for r in load(original/(tag+'_predictions.jsonl.gz'))]
            models={r['ticker']:restore_fit(r['fit'])for r in load(original/(tag+'_fits.jsonl.gz'))}
            rows=[r for r in label(queries,stop)if evaluate_mask(r,c,stop)]
            old=original/(tag+'_ledger.jsonl.gz')
            if branch=='E2016'and block in ('2015Q1','2015Q2','2015Q3','2015Q4'):
                ledger=list(load(old));assert len(ledger)==38
                dec=internal_decision(ledger,rows,models);dt=[]
                reused.append(dict(branch=branch,block=block,rows=38,sha256=hashlib.sha256(old.read_bytes()).hexdigest()))
                print('SEALED_BLOCK_REUSED',tag,flush=True)
            else:
                ledger,dec,dt=score(rows,queries,models,block==str(year))
                ledger=[dict(branch=branch,block=block,h=22,**r)for r in ledger]
                write(out/(tag+'_ledger.jsonl.gz'),ledger);done+=1
                print('BALANCED_BLOCK_SCORED',tag,'rows',len(ledger),flush=True)
            allrows.extend(ledger)
            decisions.append(dict(branch=branch,block=block,h=22,**dec))
            dates.extend(dict(branch=branch,block=block,h=22,**r)for r in dt)
    assert len(allrows)==900 and sum(r['attempts']for r in allrows)==108
    assert len(reused)==4 and done==14
    write(out/'ledger.jsonl.gz',allrows);write(out/'decision.jsonl.gz',decisions);write(out/'dates.jsonl.gz',dates)
    vv=[]
    for b,y,need in [('E2016',2016,3),('E2018',2018,9)]:
        rr=[r for r in decisions if r['branch']==b]
        outer=next(r['status']for r in rr if r['block']==str(y))
        vv.append(dict(branch=b,status=verdict([r['status']for r in rr if r['block']!=str(y)],outer,need)))
    order={'unavailable':0,'insufficient_support':1,'fail':2,'pass':3}
    vv.append(dict(branch='ALL',status=min((r['status']for r in vv),key=order.__getitem__)))
    write(out/'verdict.jsonl.gz',vv);write(out/'REUSED_QUARTERS.jsonl.gz',reused)
    write(out/'SCORED.jsonl.gz',[dict(stage='all900_own_frozen',attempts=108,full_openings=0,test2019_openings=0,
        sealed_blocks_reused=4,complete_blocks_repeated=0,incomplete_block_restarted=1,incomplete_block='E2016/2016',
        restarted_unpublished_loss_procedures=6,new_forecasts=0,additional_unique_attempts=0)])
    print('OWN_R17_RESULTS_FROZEN',flush=True)


def launch():
    with(HERE/'EVALUATE_BALANCED_INITIAL.txt.gz').open('xb')as raw:
        with gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0)as log:
            proc=subprocess.Popen([sys.executable,'-B','-W','error::RuntimeWarning','-u',str(Path(__file__)),'--child'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            for line in iter(proc.stdout.readline,b''):
                log.write(line);log.flush();sys.stdout.buffer.write(line);sys.stdout.buffer.flush()
            code=proc.wait();log.write(('EXIT_CODE '+str(code)+'\n').encode())
    raise SystemExit(code)

if __name__=='__main__':run()if'--child'in sys.argv else launch()
