"""K825. Horizon attribution on earlier issues, without adding any forecast."""
from hashlib import sha256
import sys
import subprocess
import numpy as np
import pandas as pd
from .screen591 import ROOT,guard
from .screen777 import inputs,blocks,cache621
from . import pair591 as p,queue815 as grid,queue822 as r

DIR=ROOT/'early_822'


def recover():
    base=ROOT/'early_821'
    tables={}
    for name,expected in {
        'ledger':'50c73c641a5bd9d0e0162aaf535c69d6c84dceaac2c18c357d8f0d592d0247b0',
        'support':'287953b4bcc4044e0aa672e4e168049cd8b803d2cb0dd0f85b9a4cbe65603f63',
        'decision':'33e8c8d3362930300e44c2e1f4a1afd38fd81d34450572390a15e9af373915d5',
        'gate':'7e24ff2bb77611d7f5422574cce9eee92d40b51c7ad7ccb05aab9c6d424da6e5'}.items():
        path=base/(name+'.csv')
        assert sha256(path.read_bytes()).hexdigest()==expected
        tables[name]=pd.read_csv(path,dtype={'block':str},float_precision='round_trip')
    assert tables['gate'].passed.eq(1).all()
    raw=subprocess.check_output([sys.executable,'-W','error','-m','models_v2.gl3v.gibrid.screen821',
                                 '--release','--check','--stream'])
    assert len(raw)==6160800 and len(tables['ledger'])==540
    assert sha256(raw).hexdigest()=='a1d9f22aaa5aeab80c97f8f8ad25e0cb91df79b427c2c4c8df3b920f24ee210e'
    pos=0
    book={}
    for row in tables['ledger'].itertuples():
        size=row.days*17*8
        data=raw[pos:pos+size]
        pos+=size
        assert sha256(data).hexdigest()==row.sha256
        key=(row.branch,row.block,row.h)
        group=book.setdefault(key,{})
        assert row.rule not in group
        group[row.rule]=np.frombuffer(data,dtype='<f8').reshape(row.days,17)
    assert pos==len(raw) and len(book)==54
    keys=['branch','block','h']
    return book,tables['support'].set_index(keys).sort_index(),tables['ledger'].set_index(keys+['rule']).sort_index()


def branch(tag,yr,book,ledger,out):
    frame,names,dates,_,_=inputs(tag,yr)
    for block in blocks(yr):
        b=str(block)
        start,end=np.datetime64(block.start_time,'D'),np.datetime64(block.end_time,'D')
        panel=frame[frame.date<=pd.Timestamp(end)]
        s=dates[(dates>=start)&(dates<=end)]
        for h in (1,5,22):
            key=(tag,b,h)
            issued=book[key]
            y,v=p.labels(panel,s,names,h)
            for pos in (0,-1):
                prefix=panel[panel.date<pd.Timestamp(s[pos])]
                np.testing.assert_array_equal(p.query(prefix,s[[pos]],names)['B'][0],issued['B'][pos])
            for i,name in enumerate(names):
                axis=panel.loc[panel.ticker==name,'date'].to_numpy('datetime64[D]')
                index=axis.searchsorted(s)
                valid=(index+h<len(axis))&(s==axis[index.clip(max=len(axis)-1)])
                np.testing.assert_array_equal(valid,~np.isnat(v[:,i]))
                np.testing.assert_array_equal(v[valid,i],axis[index[valid]+h])
            for base,rule in r.PAIRS:
                fields=dict(branch=tag,block=b,h=h,base=base,rule=rule)
                gain=r.analyze(fields,names,y,v,issued[base],issued[rule],out,b==str(yr))
                expected=ledger.loc[(*key,base),'loss']-ledger.loc[(*key,rule),'loss']
                assert abs(gain-expected)<=1.e-11
        print(tag,b,flush=True)


def run(check):
    guard(822,check,822)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue822.py'],check=True)
    book,support,ledger=recover()
    out=dict(totals=[],days=[],yearpart=[],influence=[])
    for tag,yr in cache621.ENDS.items():
        branch(tag,yr,book,ledger,out)
    tables={k:pd.DataFrame(a) for k,a in out.items()}
    for table in tables.values():
        sub=table[table.block.str.startswith('2015Q')].drop(columns='branch')
        assert len(sub.drop_duplicates())*2==len(sub)
    tables['gate']=pd.DataFrame(r.gates(tables['totals'],tables['influence'],support))
    assert len(tables['totals'])==432 and len(tables['influence'])==816 and len(tables['gate'])==48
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
