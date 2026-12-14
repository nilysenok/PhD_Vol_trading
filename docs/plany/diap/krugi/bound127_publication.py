"""Verify the C127 publications and diagnose the two scaled totals."""
from decimal import Decimal as D, localcontext
from datetime import date
import hashlib
import json
import os
from pathlib import Path

base = Path(__file__).resolve().parent
s = base.parent/'state'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(role):
    p = s/f'bound127_{role}.json'
    start,end = [json.loads(r) for r in p.with_suffix('.jsonl').read_text().splitlines()]
    assert (start['status'],end['status'])==('START','SUCCESS')
    assert digest(p)==(end['sha256'] if role=='author' else end['outputs'][p.name])
    return json.loads(p.read_bytes())


def compare(a,b):
    report = {}
    for k in a:
        x,y = a[k],b[k]
        values = {j:x[i] for j,i in zip('dd floor dd_gap win ceiling win_need fraction income entries'.split(),
                                        'dd floor risk_gap win upper need share income n'.split())}
        delta = {j:abs(y[j]-v) for j,v in values.items()}
        for mode,z in [('target','goal'),('limit','measure')]:
            for field,f in [('sum','total'),('mean','per_entry')]:
                col = mode+'_'+field+'_bps'
                delta[col] = abs(y[col]-x[z][f+'_bp'])
        assert x['by'].keys()==y['tickers'].keys()
        for t,r in x['by'].items():
            for j,i in zip('dd floor active wins fixable entries'.split(),'dd bound active positive fixable entries'.split()):
                delta[t+'_'+j] = abs(r[i]*(100 if j in ['dd','floor'] else 1)-y['tickers'][t][j])
        report[k] = delta
    return report


def publish():
    source = base/'c126_evidence.json'
    author = read('author')
    assert author['hashes'][source.name]==digest(source)
    controls = json.loads(source.read_text())['metrics']['author']
    a,b = author['result'],read('check')
    r = compare(a,b)
    failed = {k+'/'+j:v for k,d in r.items() for j,v in d.items() if v>2e-12}
    assert set(failed)=={'S6/target_sum_bps','S6/limit_sum_bps'}
    assert a['S6']['income']==b['S6']['income']
    limit = 3.7*(1-controls['C126:CTRL-S6']['normalized_cut_fullraw']['mera'])
    assert limit==b['S6']['limit']
    days = (date(2021,12,30)-date(2015,1,1)).days+1
    with localcontext() as ctx:
        ctx.prec = 60
        income = D(str(a['S6']['income']))
        totals = {k:str((D(str(v))-income)*days*1700/D('365.25')) for k,v in [('goal',3.7),('measure',limit)]}
    return dict(count=sum(map(len,r.values())),failed=failed,original='FAIL',
                income=str(income),limit=str(limit),days=days,totals=totals,errors=r)


if __name__=='__main__':
    with (s/'bound127_publication.jsonl').open('x') as out:
        def emit(status,**data):
            print(json.dumps(dict(status=status,**data)),file=out,flush=True)
            os.fsync(out.fileno())
        emit('START',source=digest(Path(__file__)))
        try:
            emit('SUCCESS',**publish())
        except BaseException as exc:
            emit('ERROR',detail=str(exc))
            raise
