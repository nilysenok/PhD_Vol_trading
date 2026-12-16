"""K805. Confirm complete provenance first, then compute upper bounds."""
from hashlib import sha256
import sys
import subprocess
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard
from .screen686 import blocks
from . import queue802 as r,screen777,cache621,pair591 as p

DIR=ROOT/'early_802'


def ready():
    base=ROOT/'early_801'
    for k,stamp in [('support','032add9d6f886ad392cd8bf23cd40bb1ce1831f5f2afa84fdda62217057e0936'),
                    ('ledger','dab0562f705ca0e021efe5d987f7b26f783568bd6b77ea560113f19c67888c78')]:
        assert sha256((base/(k+'.csv')).read_bytes()).hexdigest()==stamp
    ledger=pd.read_csv(base/'ledger.csv',dtype={'block':str},float_precision='round_trip')
    ref=ledger.set_index(['branch','block','h','rule'])
    support=pd.read_csv(base/'support.csv',dtype={'block':str},float_precision='round_trip')
    tab=support.set_index(['branch','block','h','signal'])
    jobs=[]
    for tag,yr in cache621.ENDS.items():
        frame,names,dates,_,book=screen777.inputs(tag,yr)
        for block in blocks(yr):
            end=np.datetime64(block.end_time,'D')
            at=np.flatnonzero((dates>=np.datetime64(block.start_time,'D'))&(dates<=end))
            s=dates[at]
            for j,h in enumerate(r.prev.H):
                key=tag,str(block),h
                B,X=book[at,:,0],book[at,:,j+1]
                for label,a in [('B',B),('XP',X)]:
                    assert sha256(a.astype('<f8').tobytes()).hexdigest()==ref.loc[(*key,label),'sha256']
                step,row=r.step(book[at],h)
                for k,v in row.items():
                    if k!='signal':
                        assert v==tab.loc[(*key,'A'),k]
                for pos in [0,len(s)-1]:
                    part=book[:at[pos]+1].copy()
                    test,_=r.step(part[-1:],h)
                    np.testing.assert_array_equal(test[0],step[pos])
                    old=frame[frame.date<pd.Timestamp(s[pos])]
                    np.testing.assert_array_equal(p.query(old,s[[pos]],names)['B'][0],B[pos])
                jobs.append((key,frame[frame.date<=pd.Timestamp(end)],names,s,B,X,step,str(block)==str(yr)))
    assert len(jobs)==54
    print('preflight',len(jobs),flush=True)
    return ref,jobs


def decide(table):
    for (tag,h),a in table.groupby(['branch','h']):
        q=a.block.str.contains('Q')
        for rule in ('D','R','A','RD','RA'):
            base=a.R if len(rule)==2 else a.F
            ok=(base>1.e-12)&(a[rule]>base*.5+1.e-12)
            wins=int(ok[q].sum())
            outer=int(ok[~q].item())
            yield dict(branch=tag,h=h,rule=rule,wins=wins,outer=outer,
                       passed=int(wins*4>=3*q.sum() and outer))


def run(check):
    guard(801,check,802)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue801.py',
                    'tests/gl3v_gibrid/test_queue802.py'],check=True)
    ref,jobs=ready()
    rows,groups=[],[]
    for key,frame,names,s,B,X,step,external in jobs:
        tag,block,h=key
        fields=dict(branch=tag,block=block,h=h)
        y,v=p.labels(frame,s,names,h)
        for j,name in enumerate(names):
            axis=frame[frame.ticker==name].date.to_numpy('datetime64[D]')
            ix=axis.searchsorted(s)
            good=(ix+h<len(axis))&(s==axis[ix.clip(max=len(axis)-1)])
            np.testing.assert_array_equal(good,~np.isnat(v[:,j]))
            np.testing.assert_array_equal(axis[ix[good]+h],v[good,j])
        mask=y>0
        data=r.summarize(y,B,X,step)
        row=r.totals(np.ones(mask.sum(),bool),*data)
        rows.append(dict(**fields,**row))
        if external:
            for label,keys in [('ticker',np.asarray(names)),('month',s.astype('datetime64[M]').astype(str)[:,None]),
                               ('t',p.query(frame,s,names)['t'])]:
                ids=np.broadcast_to(keys,y.shape)[mask]
                for item in np.unique(ids):
                    part=r.totals(ids==item,*data)
                    groups.append(dict(**fields,axis=label,key=item,**part))
    for row in rows:
        k=row['branch'],row['block'],row['h']
        r.check(row['P'],ref.loc[(*k,'XP'),'loss']-ref.loc[(*k,'AP_X'),'loss'])
    summary=pd.DataFrame(rows)
    common=summary[summary.block.str.startswith('2015Q')].drop(columns='branch')
    assert len(common)==24 and len(common.drop_duplicates())==12
    decisions=pd.DataFrame(decide(summary))
    assert len(decisions)==30
    DIR.mkdir(exist_ok=True)
    for k,table in [('summary',summary),('groups',pd.DataFrame(groups)),('decision',decisions)]:
        raw=table.to_csv(index=False).encode()
        path=DIR/(k+'.csv')
        if check:
            assert raw==path.read_bytes()
        else:
            with path.open('xb') as f:
                f.write(raw)
        print(k,len(table),sha256(raw).hexdigest())


if __name__=='__main__':
    run('--check' in sys.argv)
