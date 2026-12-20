"""One pre-trade disclosure audit. No portfolio metrics or candidate registration."""
import os
import json
import sys
import subprocess
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from unittest.mock import patch
from payfields173 import (archive,service,KEYS,r,s,corr,S3,S2,X,HERE,digest,demand)
import pin3
import payout100
import money

ROOT = s.ROOT/'paycheck173'


def freeze():
    demand(pin3.check()==23,'prior chronology')
    fixed = {X/name for name in corr.freeze(3)}
    fixed.update(HERE.glob('*.py'))
    fixed.update(X.glob('log*.jsonl'))
    fixed.update(X.glob('out*.json'))
    fixed.update(HERE/t for t in ('PLAN.csv','ANALYSIS.md','RESULTS.csv','PAYOUT173.md',
                                 'EXPOSURE171.md','ALLOWPAY173.md','log171.jsonl','out171.json'))
    for args in (['ls-files','--error-unmatch','--'],['diff','--exit-code','HEAD','--']):
        subprocess.run(['git',*args,*map(str,sorted(fixed))],cwd=HERE,check=True,stdout=subprocess.DEVNULL)
    return {os.path.relpath(f,HERE):digest(f) for f in sorted(fixed)}


def confirmed(g,paid,known):
    for name,value in (('div',paid),('known',known)):
        np.testing.assert_array_equal(g[name],value)
    demand(np.isfinite(known).all() and (known>=0).all() and
           (known<=paid+1.e-12).all() and not (known[~np.isfinite(g['o'])]>0).any(),'known')
    return dict(g,div=known.copy())


def load(out,folder):
    demand(not out.closed and os.path.samefile(folder/'journal.jsonl',out.fileno()),'open log')
    rows = (folder/'journal.jsonl').read_text().splitlines()
    demand(len(rows)==1 and folder.parent==ROOT and folder.name.isdigit(),'new attempt')
    first = json.loads(rows[0])
    demand(first['event']=='START' and first['attempt']==folder.name and first['purpose']=='PAY173'
           and first['files']==freeze(),'signed attempt')
    return r.load()


def forbidden(*args,**kwargs):
    raise AssertionError('cash summary forbidden in service comparison')


def main(attempt):
    demand(attempt.isdigit() and len(attempt)==2 and __debug__,'attempt')
    files = freeze()
    folder = ROOT/attempt
    folder.mkdir(parents=True,exist_ok=False)
    seen = set()
    with (folder/'journal.jsonl').open('x') as out:
        def log(event,**fields):
            if event=='DELTA':
                ident = fields['rule'],fields['scenario']
                demand(ident not in seen,'duplicate evidence')
                seen.add(ident)
            row = dict(event=event,utc=datetime.now(timezone.utc).isoformat(),**fields)
            print(json.dumps(row,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        log('START',attempt=attempt,purpose='PAY173',files=files)
        try:
            f = load(out,folder)
            g = payout100.grid(f)
            with archive(130,'A') as z:
                flags = confirmed(g,z['main_paid'],z['main_known'])
            raw,known = g['div'],g['known']
            demand((raw>0).sum()==171 and (known>0).sum()==145,'events')
            log('PANEL',last=str(f.ds[-1].date()),control_error=f.error,
                raw=int((raw>0).sum()),known=int((known>0).sum()))
            with patch.object(r.stats70,'summarize',forbidden),patch.object(money,'ledger',forbidden), \
                 patch.object(money,'book',forbidden),patch.object(r,'book',forbidden):
                service(f,flags,log)
            expected = {(('X1' if n==1 else str(n))+k,l) for n,v in KEYS.items()
                        for k in v.split() for l in r.DELAYS if l=='main' or k in ('A','B','C')}
            demand(seen==expected and files==freeze(),'all fields')
            log('COMPLETE',count=len(seen),prefix=digest(folder/'journal.jsonl'))
        except BaseException as e:
            log('STOP',error=type(e).__name__,reason=str(e)[:280])
            raise
    print('Проверено полей книг и сроков',len(seen),digest(folder/'journal.jsonl'))


if __name__=='__main__':
    main(sys.argv[1])
