"""Explicit-gated R16 orchestration. No input reads at import or without gate."""
import argparse
import csv
import gzip
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path
from datetime import datetime
from model import KEY, METHODS, MENUS
from io16 import CARD_SHA, verify_inputs, read, keys, issue_inputs, freeze, write, digest
from causality import compare_repeated, physical
from report import aggregate
from legacy import metadata, old_registry

HERE = Path(__file__).resolve().parent
CARD = HERE.parent / 'R16.md'


def gate(token):
    if token != CARD_SHA:
        raise PermissionError('separate historical authorization required')
    cwd = Path.cwd().resolve()
    root = HERE.parents[5]
    if cwd != root or cwd.name != 'PhD_Vol_trading_gl3v_gibrid':
        raise PermissionError('wrong copy/cwd')
    branch = subprocess.check_output(['git','branch','--show-current'],text=True).strip()
    if branch != 'gl3-v-gibrid' or digest(CARD) != CARD_SHA:
        raise PermissionError('wrong branch/card')


def labels_after_freeze(output, masks, out):
    for name in ('forecasts','codes','frozen'):
        if not (out / (name+'.csv.gz')).is_file():
            raise ValueError('freeze required before decoding labels')
    labels, _ = read('labels', (*KEY,'tp','y','status','num','den'))
    if set(keys(labels)) != set(keys(output)):
        raise ValueError('label key set differs')
    lookup = {tuple(r[k] for k in KEY): r for r in labels}
    joined, coverage = [], []
    for r,m in zip(output,masks):
        label = lookup[tuple(r[k] for k in KEY)]
        row = dict(r,**{k:v for k,v in m.items() if k not in KEY})
        row.update({k:label[k] for k in ('tp','y','status','num','den')})
        # float(str) recovers the original binary64, not pandas' fast decimal path.
        if row['status']=='ok':
            row['y']=float(row['y'])
            if not (row['tp'] > row['date']):
                raise ValueError('target not after query')
            year = int(row['date'][:4])
            if row['tp'][:4] != str(year):
                raise ValueError('both ends must stay inside year')
            if row['block'] != row['branch'][1:]:
                if row['tp'][:7] > str(year)+'-'+str(((int(row['date'][5:7])-1)//3+1)*3).zfill(2):
                    raise ValueError('target beyond quarter')
        joined.append(row)
    counts = Counter((r['branch'],r['block'],r['status']) for r in joined)
    for (branch,block,status),n in counts.items():
        coverage.append(dict(branch=branch,block=block,h=22,status=status,n=n))
    return joined,coverage


def run(token):
    gate(token)
    out = HERE / 'out'
    if out.exists():
        raise FileExistsError('retain initial run; output directory already exists')
    verify_inputs()
    fs,_=read('forecasts',(*KEY,'E5','E22','E63',*METHODS,'CW','CL','CR','CA','CH'))
    ms,_=read('mu',(*KEY,*METHODS))
    cs,_=read('codes',(*KEY,'active','reason','g',*METHODS,
                      *('active'+m for m in METHODS)))
    if len(fs)!=25650:
        raise ValueError('expected 25650 queries')
    output,masks=issue_inputs(fs,ms,cs)
    repeated=compare_repeated(output,masks)
    audit=physical(fs,ms,cs,output)
    out.mkdir()
    frozen=freeze(output,masks,out)
    if sum(r['rows'] for r in frozen)!=384750:
        raise ValueError('384750 new issued values required')
    # This point is the immutable prediction seal; labels have not been decoded.
    with open(HERE/'PREDICTION_SEAL.json','x') as f:
        json.dump({name:digest(out/(name+'.csv.gz')) for name in
                   ('forecasts','codes','frozen')},f,indent=2)
    comparable=metadata(fs,ms,cs)
    joined,coverage=labels_after_freeze(output,masks,out)
    ledger,dates,decision,verdict,oldloss=aggregate(joined)
    for name,rows in (('coverage',coverage),('R16_EARLY_LEDGER',ledger),
                      ('dates',dates),('decision',decision),('verdict',verdict)):
        write(out/(name+'.csv.gz'),rows)
    # Own M0 metrics are frozen before the extra R16-A ledger may be decoded.
    own=json.dumps(oldloss,sort_keys=True,separators=(',',':')).encode()
    own_sha=hashlib.sha256(own).hexdigest()
    with gzip.open(HERE/'M0_OWN_FROZEN.json.gz','xb') as f:
        f.write(own)
    legacy_count=old_registry(oldloss,ledger)
    files=[dict(file=p.name,sha=digest(p),bytes=p.stat().st_size)
           for p in sorted(out.iterdir())]
    write(out/'manifest.csv.gz',files)
    log=dict(card_sha256=CARD_SHA,queries=len(fs),new_values=384750,
             repeated_2015=repeated,physical=audit,by_block=comparable,
             legacy_comparisons=legacy_count,m0_own_sha256=own_sha,
             ledger_rows=len(ledger),attempts=270,full_openings=0,test2019_openings=0)
    with gzip.open(HERE/'PROTOCOL.json.gz','xb') as f:
        f.write(json.dumps(log,indent=2).encode())
    print('PASS R16',len(fs),len(ledger),legacy_count,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--history-authorized',required=True)
    run(p.parse_args().history_authorized)
