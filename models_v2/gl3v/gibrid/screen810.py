"""K813. Reconstruct the frozen stream; no new predictive evaluations."""
from hashlib import sha256
import sys
import subprocess
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard,source,metrics
from . import queue810 as r,cache621,pair591 as p

DIR=ROOT/'early_810'


def recover():
    base=ROOT/'early_809'
    tables=[]
    for k,stamp in [('ledger','86066682bbfcdbcdee79463878fee32bcf0df4be35294a595e3f61393ee6e5a1'),
                    ('days','ea58a3a6644cfe8964c531891c1e132ac589c1650e0cc4b54b29abef07958aaa')]:
        path=base/(k+'.csv')
        assert sha256(path.read_bytes()).hexdigest()==stamp
        tables.append(pd.read_csv(path,dtype={'block':str},float_precision='round_trip'))
    ledger,days=tables
    raw=subprocess.check_output([sys.executable,'-W','error','-m','models_v2.gl3v.gibrid.screen809',
                                 '--release','--check','--stream'])
    assert len(raw)==20330640 and len(ledger)==1782
    assert sha256(raw).hexdigest()=='e3955851e131573e71807333278f6cd9678b4a05a88a8beff77116ace02782cd'
    pos=0
    book={}
    for row in ledger.itertuples():
        size=row.days*17*8
        data=raw[pos:pos+size]
        pos+=size
        assert sha256(data).hexdigest()==row.sha256
        if row.block==str(cache621.ENDS[row.branch]):
            key=(row.branch,row.block,row.h,row.rule)
            assert key not in book
            book[key]=np.frombuffer(data,dtype='<f8').reshape(row.days,17)
    assert pos==len(raw) and len(book)==198
    keys=['branch','block','h','rule']
    return ledger.set_index(keys),days.set_index(keys).sort_index(),book


def run(check):
    guard(810,check,810)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue810.py'],check=True)
    ref,dates,book=recover()
    rows,personal,joints=[],[],[]
    for tag,yr in cache621.ENDS.items():
        frame=source(f'{yr}-12-31')
        names=sorted(frame.ticker.unique())
        s=np.unique(frame.loc[frame.date.dt.year==yr,'date'].to_numpy('datetime64[D]'))
        sets={}
        for h in (1,5,22):
            y,v=p.labels(frame,s,names,h)
            for i,name in enumerate(names):
                axis=frame.loc[frame.ticker==name,'date'].to_numpy('datetime64[D]')
                ix=axis.searchsorted(s)
                ok=(ix+h<len(axis))&(s==axis[ix.clip(max=len(axis)-1)])
                np.testing.assert_array_equal(ok,~np.isnat(v[:,i]))
                np.testing.assert_array_equal(axis[ix[ok]+h],v[ok,i])
            key=tag,str(yr),h
            for label in ('XP','O_J','A_J','R_J','S_J'):
                _loss,values=metrics(y,book[(*key,label)])
                for field,value in values.items():
                    np.testing.assert_allclose(value,ref.loc[(*key,label),field],atol=1.e-13,rtol=1.e-13)
            for rule in ('A_J','R_J','S_J'):
                day=dates.loc[(*key,rule),:]
                np.testing.assert_array_equal(s.astype(str),day.date.to_numpy())
                for base,parent in [('xp','XP'),('own','O_J' if rule=='A_J' else 'A_J')]:
                    fields=dict(branch=tag,block=str(yr),h=h,rule=rule,base=base)
                    ray=r.data(y,book[(*key,parent)],book[(*key,rule)],s,v)
                    sums=np.bincount(s.searchsorted(ray.s),weights=ray.gain(1.),minlength=len(s))
                    np.testing.assert_allclose(sums,day[base],atol=1e-13,rtol=1e-13)
                    record=ray.measure()
                    target=ref.loc[(*key,parent),'loss']-ref.loc[(*key,rule),'loss']
                    assert abs(record['gain']-target)<1.e-12
                    rows.append(dict(**fields,**record))
                    for i,ticker in enumerate(names):
                        personal.append(dict(**fields,ticker=ticker,**ray.restrict(i).personal()))
                    sets.setdefault((rule,base),[]).append(ray)
        for (rule,base),rays in sets.items():
            assert len(rays)==3
            hh,vv,ii=[r.joint(rays,family) for family in 'HVI']
            assert hh['sign']>=vv['sign'] and (ii['sign']!=1 or vv['sign']==1)
            for rec in (hh,vv,ii):
                joints.append(dict(branch=tag,block=str(yr),rule=rule,base=base,**rec))
    assert (len(rows),len(personal),len(joints))==(36,612,36)
    DIR.mkdir(exist_ok=True)
    for k,table in [('ray',rows),('personal',personal),('joint',joints)]:
        df=pd.DataFrame(table)
        assert np.isfinite(df.select_dtypes(include=np.number)).all().all()
        raw=df.to_csv(index=False).encode()
        path=DIR/(k+'.csv')
        if check:
            assert raw==path.read_bytes()
        else:
            with path.open('xb') as f:
                f.write(raw)
        print(k,len(table),sha256(raw).hexdigest())


if __name__=='__main__':
    run('--check' in sys.argv)
