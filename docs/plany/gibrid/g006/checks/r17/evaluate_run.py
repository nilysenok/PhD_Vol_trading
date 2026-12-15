"""Evaluate only independently frozen R17 panels after the explicit second signal."""
from pathlib import Path
from fractions import Fraction as Q
import json,gzip,sys,subprocess
from dataclasses import fields
from model import Fit
from timeline import blocks,evaluate_mask
from source import HERE
from engine import label
from storage import write
from ledger import score
from account_r17 import verdict


def load(path):
    with gzip.open(path,'rt')as f:
        for line in f:yield json.loads(line)


def restore_fit(data):
    data=dict(data)
    for key in ('C','yc','varb'):data[key]=Q(data[key])
    for key in ('avg','beta0','beta1','gamma'):data[key]=tuple(map(Q,data[key]))
    return Fit(**data)


def restore_query(row):
    row=dict(row);a=dict(row['answer'])
    for key in ('varb','eta','b','bhat'):
        if a[key]is not None:a[key]=Q(a[key])
    a['z']=list(map(Q,a['z']));row['answer']=a
    return row


def evaluate():
    permission=json.loads((HERE/'EVALUATION_PERMISSION.json').read_text())
    if permission.get('evaluate_own_frozen')is not True:raise PermissionError('evaluation permission')
    source=HERE/'own'
    if not(source/'LOCK.jsonl.gz').exists():raise PermissionError('all18 freeze first')
    if(source/'SCORED.jsonl.gz').exists():raise PermissionError('own result already sealed')
    allrows=[];decisions=[];dates=[]
    for branch,year in [('E2016',2016),('E2018',2018)]:
        for block,c,stop in blocks(year):
            tag=branch+'_'+block
            queries=[restore_query(r)for r in load(source/(tag+'_predictions.jsonl.gz'))]
            models={r['ticker']:restore_fit(r['fit'])for r in load(source/(tag+'_fits.jsonl.gz'))}
            rows=[r for r in label(queries,stop)if evaluate_mask(r,c,stop)]
            ledger,dec,dt=score(rows,queries,models,block==str(year))
            ledger=[dict(branch=branch,block=block,h=22,**r)for r in ledger]
            write(source/(tag+'_ledger.jsonl.gz'),ledger)
            allrows.extend(ledger)
            decisions.append(dict(branch=branch,block=block,h=22,**dec))
            dates.extend(dict(branch=branch,block=block,h=22,**r)for r in dt)
            print('OWN_BLOCK_SCORED',tag,'rows',len(ledger),flush=True)
    assert len(allrows)==900 and sum(r['attempts']for r in allrows)==108
    write(source/'ledger.jsonl.gz',allrows);write(source/'decision.jsonl.gz',decisions);write(source/'dates.jsonl.gz',dates)
    vv=[]
    for b,y,need in [('E2016',2016,3),('E2018',2018,9)]:
        rr=[r for r in decisions if r['branch']==b]
        outer=next(r['status']for r in rr if r['block']==str(y))
        vv.append(dict(branch=b,status=verdict([r['status']for r in rr if r['block']!=str(y)],outer,need)))
    order={'unavailable':0,'insufficient_support':1,'fail':2,'pass':3}
    vv.append(dict(branch='ALL',status=min((r['status']for r in vv),key=order.__getitem__)))
    write(source/'verdict.jsonl.gz',vv)
    write(source/'SCORED.jsonl.gz',[dict(stage='all900_own_frozen',attempts=108,full_openings=0,test2019_openings=0)])
    print('OWN_R17_RESULTS_FROZEN',flush=True)


def launch():
    with(HERE/'EVALUATE_INITIAL.txt.gz').open('xb')as raw:
        with gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0)as log:
            proc=subprocess.Popen([sys.executable,'-B','-W','error::RuntimeWarning','-u',str(Path(__file__)),'--child'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            for line in iter(proc.stdout.readline,b''):
                log.write(line);log.flush();sys.stdout.buffer.write(line);sys.stdout.buffer.flush()
            code=proc.wait();log.write(('EXIT_CODE '+str(code)+'\n').encode())
    raise SystemExit(code)

if __name__=='__main__':evaluate()if'--child'in sys.argv else launch()
