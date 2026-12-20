"""Signed position-only check. No returns, quotes, signal generation or simulations."""
from pathlib import Path
import json
import sys
import hashlib
from datetime import datetime,timezone
import os
import numpy as np

HERE = Path(__file__).resolve().parent
CASES = ('main','entry','exit','both')


def timeline(valid,right,state):
    used = np.zeros_like(valid)
    last = np.zeros_like(valid)
    prev = np.zeros(valid.shape[1],bool)
    mem = prev.copy()
    for t,seen in enumerate(valid):
        mem[seen] = prev[seen]
        used[t,seen] = mem[seen]
        last[t] = mem
        prev[seen] = right[t,seen]&state[t,seen]
    return used,last


def actual(valid,pos,fills):
    assert not fills[~valid].any()
    assert np.array_equal(pos,np.cumsum(fills,axis=0))
    assert np.isin(pos,(0,1)).all() and pos.sum(1).max()<=3


def common(pos):
    return pos.reshape(-1,9,pos.shape[1]).sum((1,2))/27


def check(record):
    from tables5 import load,capital4
    a,matrix = capital4.a,capital4.matrix
    manifest = json.loads((HERE/'../INPUT70.json').read_text())
    assert a.digest(a.RUN/'s3-70/u6.parquet')==manifest['local']['u6']
    days = a.read_dates()
    valid = matrix.observations(days)
    fields = ['rights','state','diagnostic_close','diagnostic_next']+[
        case+'_'+field for case in CASES for field in ('held','fills','P','rights')]
    books = load(251,fields=fields)
    reports = json.loads((HERE/'out251.json').read_text())['candidates']
    i = int(np.flatnonzero(days==np.datetime64('2015-11-18'))[0])+len(valid)//9-len(days)
    window = slice(i*9,i*9+9)
    def name(v):
        return [str(a.TICKERS[j]) for j in np.flatnonzero(v)]
    def at(t):
        return str(days[t//9-144])+' '+str(10+t%9)
    def overview(pos):
        return dict(peak=int(pos.sum(1).max()),hourly=pos[window].sum(1).tolist(),
                    axis=float(common(pos)[i]),max_day=float(common(pos).max()),
                    exceeds=[at(t) for t in np.flatnonzero(pos.sum(1)>3)])
    for k,b in books.items():
        principal = k in 'ABC'
        if principal:
            r,s = b['rights'],b['state']
            assert np.array_equal(r,b['main_rights'])
            used,last = timeline(valid,r,s)
            p,_,_,u,l = capital4.rebuild(s&r,valid)
            assert np.array_equal(used,u) and np.array_equal(last,l)
            totals = p.sum(1)/17
            for case in ('close','next'):
                a.equal(p,b['diagnostic_'+case],k+case)
                a.equal(totals.max(),reports[k]['daily_capital_peak'][case],k+case)
            record('DIAGNOSTIC',key=k,individual=float(totals[i]),observed=overview(used),
                   carried=overview(last),rights=overview(r),daily_peak=float(totals.max()),
                   above=[at(t*9)[:10] for t in np.flatnonzero(totals>1+1e-12)])
            for t in range(i*9-1,i*9+10):
                h,f = b['main_held'],b['main_fills']
                record('HOUR',key=k,time=at(t),missing=name(~valid[t]),right=name(r[t]),
                       state=name(s[t]),signal=name(r[t]&s[t]),observed=name(used[t]),
                       last=name(last[t]),lost=name(last[t-1]&~last[t]),
                       added=name(last[t]&~last[t-1]),sold=name(f[t]<0),bought=name(f[t]>0),
                       held=name(h[t]))
        for case in CASES:
            if case+'_held' not in b:
                assert not principal
                continue
            h,f = b[case+'_held'],b[case+'_fills']
            actual(valid,h,f)
            p = matrix.positions(h,valid)
            a.equal(p,b[case+'_P'],k+case)
            w = p.sum(1)/17
            if principal:
                a.equal(w.max(),reports[k]['daily_capital_peak'][case],k+case)
            diff = (w-common(h))[-len(days):]
            details = [dict(date=str(days[j]),gap=float(diff[j]))
                       for j in np.flatnonzero(abs(diff)>1.e-12)]
            record('ACTUAL',key=k,case=case,individual=float(w[i]),maximum=float(w.max()),
                   held=overview(h),different=details,changes=[
                       [at(t),name(f[t]<0),name(f[t]>0)] for t in range(i*9,i*9+9) if f[t].any()])


def run(out):
    def record(event,**values):
        payload = dict(event=event,utc=datetime.now(timezone.utc).isoformat(),**values)
        print(json.dumps(payload,ensure_ascii=False),file=out,flush=True)
        if out is not sys.stdout:
            os.fsync(out.fileno())
    sources = ['axis251.py','METHOD251.md','test_s3_axis251.py','log251.jsonl','out251.json',
               'tables5.py','../series04/read4.py','../series04/capital4.py','../series04/dev4.py',
               '../INPUT70.json','../matrix.py','../audit70.py','../cash70.py','../stats70.py']
    pins = {k:hashlib.sha256((HERE/k).read_bytes()).hexdigest() for k in sources}
    record('START',check='251 signed positions and calendar only',files=pins)
    try:
        check(record)
        record('COMPLETE')
    except BaseException as ex:
        record('STOP',message=str(ex),error=type(ex).__name__)
        raise


if __name__=='__main__':
    if '--write' in sys.argv:
        with (HERE/'logAXIS251.jsonl').open('x') as out:
            run(out)
    else:
        run(sys.stdout)
