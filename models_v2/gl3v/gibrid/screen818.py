"""K821. No new forecast or loss. Only completed training quarters."""
from hashlib import sha256
import sys
import subprocess
import numpy as np
import pandas as pd
from .screen591 import ROOT,guard
from .screen777 import inputs,blocks,cache621
from .screen817 import recover
from . import pair591 as p,queue816 as prev,queue818 as r,queue746 as t

DIR=ROOT/'early_818'


def branch(tag,yr,book,refs,out):
    frame,names,dates,_,_=inputs(tag,yr)
    old={h:[] for h in (1,5,22)}
    for block in blocks(yr):
        start,end=np.datetime64(block.start_time,'D'),np.datetime64(block.end_time,'D')
        for h,batch in old.items():
            key=(tag,str(block),h)
            meta=dict(branch=tag,block=str(block),h=h)
            support=refs['support'].loc[key]
            basic=t.support(batch,start)
            assert all(v==support[k] for k,v in basic.items() if k!='last' or v)
            personal,table=r.analyze(batch,start,names,support.active)
            assert table['n']==basic['n']
            out['personal'].extend(dict(**meta,**item) for item in personal)
            out['support'].append(dict(**meta,**table,days=basic['days'],last=basic['last'],
                                       ready=support.ready,active=support.active))
            if str(block)==str(yr):
                continue
            panel=frame[frame.date<=pd.Timestamp(end)]
            s=dates[(dates>=start)&(dates<=end)]
            hist=prev.grid.history(panel,names,s)
            a=book[key]
            b,x=a['B'],a['XP']
            z,ok=prev.transform(hist,b,x)
            code=prev.grid.measure(hist,b,x)
            assert sha256(code.tobytes()).hexdigest()==support.sha256
            for pos in (0,-1):
                prefix=prev.grid.history(panel[panel.date<pd.Timestamp(s[pos])],names,s[[pos]])
                probe,good=prev.transform(prefix,b[[pos]],x[[pos]])
                np.testing.assert_array_equal(probe,z[[pos]])
                np.testing.assert_array_equal(good,ok[[pos]])
            y,v=p.labels(panel,s,names,h)
            mask=t.trainmask(names,y,v)&ok
            d,j=np.where(mask)
            assert ((s[d]<v[mask])&(v[mask]<=end)).all()
            batch.append((s[d],v[mask],j,y[mask],x[mask],a['T0'][mask],z[mask,14]))


def gates(table):
    for (tag,h),data in table.groupby(['branch','h']):
        q=data.block.str.contains('Q')
        for channel in 'QRS':
            wins=data.loc[q,channel].sum()
            outer=data.loc[~q,channel].item()
            yield dict(branch=tag,h=h,channel=channel,wins=wins,outer=outer,
                       passed=int(wins*4>=3*q.sum() and outer))


def run(check):
    guard(816,check,818)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue818.py'],check=True)
    book,refs=recover()
    out=dict(personal=[],support=[])
    for tag,yr in cache621.ENDS.items():
        branch(tag,yr,book,refs,out)
    tables={k:pd.DataFrame(a) for k,a in out.items()}
    for table in tables.values():
        sub=table[table.block.str.startswith('2015Q')].drop(columns='branch')
        assert len(sub.drop_duplicates())*2==len(sub)
    tables['gate']=pd.DataFrame(gates(tables['support']))
    assert [len(a) for a in tables.values()]==[918,54,18]
    DIR.mkdir(exist_ok=True)
    for k,table in tables.items():
        path=DIR/(k+'.csv')
        assert np.isfinite(table.select_dtypes('number')).all().all()
        contents=table.to_csv(index=False).encode()
        if check:
            assert path.read_bytes()==contents
        else:
            with path.open('xb') as f:
                f.write(contents)
        print(k,len(table),sha256(contents).hexdigest())


if __name__=='__main__':
    run('--check' in sys.argv)
