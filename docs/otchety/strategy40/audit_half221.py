"""Cross-check published fractional S3 portfolios without prices or a new signal."""
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

from audit_trend import HERE, FIRST, RUN, S3, need, saved, signed


def dates():
    scope = json.loads(signed(S3/'INPUT70.json',FIRST))
    source = signed(RUN/'s3-70/u6.parquet',scope['local']['u6'])
    # Only use the index of the development reference.
    days = pd.read_parquet(BytesIO(source),columns=[]).index
    need(days.is_monotonic_increasing and days.is_unique and len(days)==1765 and
         str(days[0].date())=='2015-01-05' and str(days[-1].date())=='2021-12-30','calendar')
    return 144+sum(days.year<2019)


def check_positions(w,d,f,h):
    need(w.shape==f.shape==h.shape==d.shape and w.ndim==2 and len(w)%9==0,'dimensions')
    need(np.isin(w,[0,.5,1]).all() and np.array_equal(w>0,h) and
         (w>0).sum(axis=1).max()<=3,'sizes')
    units = (2*w).astype(int)
    before = np.zeros_like(units)
    before[1:] = units[:-1]
    delta = units-before
    need(np.array_equal(2*d,delta) and
         np.array_equal(f,(units>0).astype(int)-(before>0).astype(int)),'flow')
    def perday(x):
        return x.reshape(-1,9,w.shape[1]).sum(1)
    add = (f==0)&(delta>0)
    cut = (f==0)&(delta<0)
    # Opening and closing at half size save one unit each compared with a full slot.
    # A top-up or reduction always costs one unit, regardless of the binary tape.
    flow = dict(buy_half=perday((f>0)&(units==1)),sell_half=perday((f<0)&(before==1)),
                add=perday(add),cut=perday(cut))
    nominal = 2*perday(abs(f))
    actual = perday(abs(delta))
    need(np.array_equal(nominal-actual,flow['buy_half']+flow['sell_half']-flow['add']-flow['cut']),
         'changes in turnover')
    full = perday((before==2)|(units==2))>0
    half = perday((before==1)|(units==1))>0
    return flow, nominal, actual, full, half


def episodes(w,f,rows):
    need(rows.shape==((f>0).sum(),5) and np.isfinite(rows).all(),'trade list')
    expected = []
    for j in range(w.shape[1]):
        first = np.flatnonzero(f[:,j]>0)
        end = np.flatnonzero(f[:,j]<0)
        if w[-1,j]:
            end = np.append(end,len(w))
        need(len(first)==len(end),'unpaired')
        expected.extend((j,a,b,int(b==len(w))) for a,b in zip(first,end))
    need(sorted(expected)==sorted(map(tuple,rows[:,[0,1,2,4]])),'trade dates')


def account(book,mode,boundary):
    def get(field):
        return book[mode+'_'+field]
    w,d,f,h = map(get,['weight','rebalance','fills','held'])
    need(w.shape==(1909*9,17) and not w[:144*9].any(),'history')
    flow,nominal,actual,full,half = check_positions(w,d,f,h)
    trades = get('episodes')
    episodes(w,f,trades)
    g,c,p,g0,c0,p0 = map(get,['G','C','P','nominal_G','nominal_C','nominal_P'])
    def equal(x,y,why):
        need(np.allclose(x,y,atol=2e-12,rtol=0),why)
    for arr in (g,c,p,g0,c0,p0):
        need(arr.shape==nominal.shape and np.isfinite(arr).all() and not arr[:144].any(),'daily')
    equal(c,actual*17/12000,'actual fees')
    equal(c0,nominal*17/12000,'nominal fees')
    for obs,ref in ((g,g0),(p,p0)):
        equal(obs[~half],ref[~half],'full or flat')
        equal(2*obs[~full],ref[~full],'half or flat')
    need(abs(trades[:,3].sum()-(g-c).sum()*100/17)<1e-8,'episode totals')
    results=[]
    for sl in (slice(144,boundary),slice(boundary,None)):
        def pp(a):
            return float(a[sl].sum()*100/17)
        totals={k:int(v[sl].sum()) for k,v in flow.items()}
        totals.update(billed_halves=int(actual[sl].sum()),full_halves=int(nominal[sl].sum()))
        saving=(totals['full_halves']-totals['billed_halves'])/120
        gross=pp(g-g0)
        reduced=pp((g-g0)*~full)
        mixed=pp((g-g0)*full*half)
        net=pp((g-c)-(g0-c0))
        need(abs(saving-pp(c0-c))<1e-9 and abs(net-gross-saving)<1e-9 and
             abs(reduced+mixed-gross)<1e-9,'half-day or mixed decomposition')
        results.append(dict(**totals,gross=gross,saved=saving,half_only=reduced,mixed=mixed,net=net))
    return results


def inspect(first,last,emit):
    boundary=dates()
    for n in range(first,last+1):
        folder,_,pins,_,panel=saved(n)
        need(panel['last']=='2021-12-30','cutoff')
        for tag in 'ABCDEF':
            emit('SOURCE',n=n,tag=tag,sha=pins[tag])
            raw=signed(folder/(tag+'.npz'),pins[tag])
            with np.load(BytesIO(raw),allow_pickle=False) as b:
                for mode in (('main',) if tag in 'DEF' else ('main','entry','exit','both')):
                    results=account(b,mode,boundary)
                    emit('VERIFIED',n=n,tag=tag,mode=mode,parts=results)


if __name__=='__main__':
    first,last,output=sys.argv[1:]
    start,end=map(int,(first,last))
    need(221<=start<=end<=225 and re.fullmatch(f'half{first}_{last}_[0-9]{{2}}[.]jsonl',output),'scope')
    with (HERE/output).open('x') as out:
        def emit(event,**values):
            print(json.dumps(dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),
                                  **values),sort_keys=True),file=out,flush=True)
            os.fsync(out.fileno())
        emit('START',first=start,last=end,calendar=FIRST,
             code={p:sha256((HERE/p).read_bytes()).hexdigest() for p in (Path(__file__).name,'audit_trend.py')})
        try:
            inspect(start,end,emit)
            emit('PASS')
        except BaseException as exc:
            emit('ERROR',description=str(exc)[:240])
            raise
