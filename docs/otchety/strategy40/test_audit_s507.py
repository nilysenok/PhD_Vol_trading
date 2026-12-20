"""Synthetic-only tests of the external S5-07 audit."""
import json
import pandas as pd
import pytest
import audit_s507 as a


def test_template():
    p=a.expected_matrix()
    assert [sum(k in v for v in p.values()) for k in a.ARMS]==[
        1260,336,168,1092,588,420,504,84,294,1008,84,1176]
    assert all(('BR' in v)==('B2' in v) for v in p.values())


def test_orders():
    d=pd.Timestamp('2016-01-04')
    x=dict(known=660,target=670,expires=670,due=1040)
    df=pd.DataFrame([dict(ticker='p',night=False,kind='DAY',
                    **{k:d+pd.Timedelta(minutes=v) for k,v in x.items()})])
    assert a.requests(df,False)==[('2016-01-04','p')] and not a.requests(df,True)
    for k in x:
        with pytest.raises(ValueError):
            a.requests(df.assign(**{k:d}),False)


def test_disallowed():
    h=['100','90','95',1,2,3,4,5]
    t=['104','94','99',1,2,3,4,5]
    view=[['e','f'],['e','f'],[h,t],[47,47],[[[1],[47],t]]*4,63,0,0,
          ['97','97'],[],['99','101','102','101','102','103'],0,
          ['100','104','99','104','104','99','104','104','95'],[],[],['Q','BY']]
    assert a.flags(json.dumps(view))==['Q','BY']
    view[11]=2048
    assert a.flags(json.dumps(view))==[]
    view[12][2]='98'
    with pytest.raises(ValueError):
        a.flags(json.dumps(view))


@pytest.mark.parametrize('bad',['estimate','free','sequence','limit','tally','hash'])
def test_meter(bad):
    seq=[[j,'CHECK' if j else 'INITIAL',2**35,0,0,0,0,0,0,0,'PASS' if j else 'OBSERVE']
         for j in range(1333)]
    m=dict(records=seq,mode='matrix',role='author',reserve=a.RESERVE,pending=512*a.MIB,
           limit=503*a.MIB,oracle=a.MIB,sha256=a.signature(seq),
           fields='ns phase free fall observed estimate logical remaining charge physical cause'.split())
    entry=dict(measure=m,role='author',observed=0,logical=0,charged=0,estimate=0,
        meter_summary=dict(observed=0,stops=[],count=1333,minimum=2**35,maximum_drop=0))
    assert a.meter(entry,'matrix',512*a.MIB)==0
    if bad=='limit':
        m['limit']-=1
    elif bad=='hash':
        m['sha256']='0'*64
    else:
        seq[2][dict(estimate=5,free=2,sequence=0,tally=4)[bad]]=dict(estimate=512*a.MIB,sequence=0).get(bad,1)
        m['sha256']=a.signature(seq)
    with pytest.raises(ValueError):
        a.meter(entry,'matrix',512*a.MIB)
