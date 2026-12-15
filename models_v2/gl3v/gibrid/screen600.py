"""K603. Development profiles on past facts only."""
import sys
import subprocess
from hashlib import sha256
import numpy as np
import pandas as pd
from . import identity600 as f
from .screen591 import ROOT,guard,source

DIR = ROOT/'early_600'


def digest(a):
    return sha256(np.ascontiguousarray(a,dtype='<f8').tobytes()).hexdigest()


def score(block,key,old,new,actions,hashes,names,rows,yr):
    outer = block==str(yr)
    for k in f.SIGNALS:
        meta = dict(**key,signal=k)
        pred = actions[k]
        d,c = f.profile(old,k),f.profile(new,k)
        errors,by_name,center,worst = f.assess(d,c,pred)
        valid = np.isfinite([c,d]).all()
        for side,data,values in [('past',old,d),('future',new,c)]:
            rows['support'].append(dict(**meta,side=side,union=data[1],common=len(data[0]),
                excluded=data[1]-len(data[0]),n=len(data[2][k][0]),valid=np.isfinite(values).all()))
        for i,name in enumerate(names):
            rows['names'].append(dict(**meta,ticker=name,past=d[i],actual=c[i],
                d=f.centred(d)[i],c=f.centred(c)[i],gain=by_name[i]))
        for j,mse in enumerate(errors):
            rows['ledger'].append(dict(**meta,shift=j-1,sha256=hashes[k][j],
                mse=mse,margin=mse-errors[1]))
        count = (by_name>f.CUT).sum()
        passed = valid and center>f.CUT and worst>f.CUT
        row = dict(**meta,center=center,worst=worst,count=count,passed=passed)
        if outer:
            checks = list(f.deleted(old,new,k))
            rows['drop'].extend(dict(**meta,**item) for item in checks)
            arr = np.array([[item['center'],item['other']] for item in checks])
            a,b = arr.min(axis=0) if len(arr) else (np.nan,np.nan)
            bootstrap = f.bootstrap(old,new,k,yr)
            rows['boot'].extend(dict(**meta,rep=i,gain=g) for i,g in enumerate(bootstrap))
            bad = (~np.isfinite(bootstrap)).sum()
            lo,hi = (np.nan,np.nan) if bad else np.quantile(bootstrap,[.025,.975])
            row.update(min_center=a,min_other=b,bad=bad,lo=lo,hi=hi)
        rows['blocks'].append(row)


def branch(tag,yr,rows):
    data = source(f'{yr}-12-31')
    names = sorted(data.ticker.unique())
    blocks = list(pd.period_range('2015Q1',f'{yr-1}Q4',freq='Q'))+[pd.Period(str(yr),freq='Y')]
    for b in blocks:
        key = dict(branch=tag,block=str(b))
        old = f.samples(data,names,b-1)
        prefix = f.samples(data[data.date<b.start_time],names,b-1)
        actions,hashes = {},{}
        for k in f.SIGNALS:
            a = f.predict(f.profile(old,k))
            np.testing.assert_array_equal(a,f.predict(f.profile(prefix,k)))
            actions[k] = a
            hashes[k] = [digest(v) for v in a]
            rows['frozen'].extend(dict(**key,signal=k,shift=j-1,sha256=hashes[k][j],
                **dict(zip(names,v))) for j,v in enumerate(a))
        new = f.samples(data,names,b)
        score(str(b),key,old,new,actions,hashes,names,rows,yr)


def decisions(data):
    rows = []
    for (branch,k),g in data.groupby(['branch','signal']):
        inside = g[g.block.str.contains('Q')]
        ext = g[~g.block.str.contains('Q')].iloc[0]
        wins = inside.passed.sum()
        passed = (ext.passed and 4*wins>=3*len(inside) and ext['count']>=9
                  and ext.min_center>f.CUT and ext.min_other>f.CUT
                  and ext.bad==0 and ext.lo>f.CUT)
        rows.append(dict(branch=branch,signal=k,wins=wins,total=len(inside),
                         outer=ext.passed,passed=passed))
    return pd.DataFrame(rows)


def run(check):
    guard(600,check,600)
    subprocess.run([sys.executable,'-m','pytest','-q','-W','error',
                    'tests/gl3v_gibrid/test_identity600.py'],check=True)
    data = {k:[] for k in ('ledger','frozen','names','support','blocks','drop','boot')}
    for tag,yr in [('full',2016),('T2019',2018)]:
        branch(tag,yr,data)
    result = {k:pd.DataFrame(v) for k,v in data.items()}
    result['decision'] = decisions(result['blocks'])
    ledger = result['ledger']
    if len(ledger)!=972:
        raise ValueError('count')
    for key in ('ledger','frozen','names','support','blocks'):
        t = result[key]
        twin = t[t.block.str.startswith('2015Q')]
        pd.testing.assert_frame_equal(*(g.drop(columns='branch').reset_index(drop=True)
            for _,g in twin.groupby('branch')),check_exact=True)
    print(result['decision'])
    DIR.mkdir(exist_ok=True)
    files = {f'{k}.csv':v.to_csv(index=False).encode() for k,v in result.items()}
    for name,payload in files.items():
        path = DIR/name
        if check:
            if path.read_bytes()!=payload:
                raise ValueError(path)
        else:
            with path.open('xb') as fp:
                fp.write(payload)


if __name__=='__main__':
    run('--check' in sys.argv)
