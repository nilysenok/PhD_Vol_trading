"""Hand examples for the entire reduction, including nonempty layers and numeric signs."""
from types import SimpleNamespace
from fractions import Fraction as Q
import math
import numpy as np
import pandas as pd
import pytest

from study07 import runner
from study07.geometry import TABLES,BASES
from study07.prefixes import derive,profiles,values,calendar
from study07.signs import signature,report,CHAINS
from study07.graph import verify
from study07.flow import flat,layout,cells,FEATURES,reduce
from study07.paths import complete,category
from s507.coverage import Case,matched,memberships,LABELS
from s507.test_calendar_s507 import D,P,event,stamp
from s507.codec import encode
from s507.schema import NAMES,DAY
from s507.limits import WEIGHT
from s504.settle import Evidence
from s504.prefix import Campaign
from study.summary import front
from study05.quota import study_limit,total_previous,release_limit,MIB


def test_source_and_closed_modes():
    assert len(runner.TABLES)==len(TABLES)==41
    for mode,num in [('cash','02'),('matrix','02'),('R','01'),('positive','03')]:
        with pytest.raises(ValueError):
            runner.journal(mode,num)
    assert runner.controls('matrix')=={}
    for k in ('cash','positive','matrix'):
        log,root=runner.journal(k,'01')
        assert root.name=='study507_'+k+'_01' and log.stem==root.name
    assert runner.code()['s507/SMOKE01.md'].endswith('09a6b4')


@pytest.mark.parametrize('i',range(1,18))
def test_time_above(i):
    s=event(i)
    for book in s.flags:
        one=derive(s.f,D,P,99.75,stamp(s.f.previous[0],47),0,book)
        assert one['opening_minutes']==one['prev_minutes']==0
        assert one['hit_minutes']==10*(6-one['j'])
        assert one['same_o']==1
        assert one['above']==one['after_j']+1
        assert (one['r'] is not None)==(book in ('B','B2','BR'))
        for label,basis,j,size,side in memberships(s):
            if basis==book:
                assert one['j']==j
    assert len(profiles({(D,P):s}))>=36


def test_fifth_and_distinct_times():
    changes=[(stamp(D,k),dict(close=val,low=96.,high=110.))
             for k,val in enumerate([99,99,99,99,102,102],1)]
    f=event(7,edits=changes).f
    d=f.previous[0]
    details=derive(f,D,P,float(f.prior[0].close),stamp(d,51),0,'Q')
    assert details['prev_minutes']==40 and details['same_p']==1
    assert details['j']==5 and details['hit_minutes']==10 and details['last']==0
    assert details['j5']==1


def sample(j,money,d=D):
    return Case(d,P,False,4,0,j,True,money,-.001,Q(-.001),0.,.001,.0001)


@pytest.mark.parametrize('z',[0.,2**-60,-2**-60])
def test_arithmetic(z):
    rows=[sample(0,-.001),sample(1,-.001+z,D+pd.Timedelta(days=1))]
    a='+' if z>0 else '-' if z<0 else '0'
    info=matched('B_Q',rows)
    line=flat(info)
    assert signature(SimpleNamespace(**line))==a+'00'
    assert signature(SimpleNamespace(**flat(matched('B_Q',[]))))=='absent'
    for k in ('prefix','within','sign','agreement','contrast'):
        corrupt=dict(line)
        corrupt[k]='["1","0"]' if k in ('prefix','within') else 42
        with pytest.raises(ValueError):
            signature(SimpleNamespace(**corrupt))
    with pytest.raises(ValueError):
        report('matrix',{'support':pd.DataFrame([dict(line,evidence='broken')])})


def test_stage_weights():
    cases=[sample(i,-.001,D+pd.Timedelta(days=j)) for i,j in [(0,0),(0,1),(1,2)]]
    info=matched('B_Q',cases)
    motion={('Q',row.day,row.p):dict.fromkeys(FEATURES,None) for row in cases}
    for v in motion.values():
        v.update(net=-.001,j=4)
    _,_,shapes=layout(cases,'B_Q','',motion,info)
    assert [z['mass'] for z in shapes]==[2.,2.,0.,1.,1.,1.,0.,1.]
    data=list(cells('B_Q',cases,info))
    assert len(data)==2 and {q['weight'] for q in data}=={'1/2','1'}
    assert all(v['nominal_money'] is None for v in shapes if not v['mass'])
    assert all(Q(v['nominal_x'])==Q(v['nominal_money'])-Q(v['nominal_rf']) for v in shapes if v['mass'])
    assert all(q['mean_money']==q['contribution_money'] for q in data)


def test_full_flow():
    signals={(D,P):event(7)}
    book={}
    motion={}
    for name in NAMES[1:]:
        orders,local,amounts,proof={},{},{},{}
        if name.removeprefix('E_') in signals[D,P].decisions:
            order=SimpleNamespace(known=pd.Timestamp(stamp(D,7)),target=stamp(D,8),due=stamp(D,45),accepted=True)
            t=SimpleNamespace(vhod=stamp(D,8),vyhod=stamp(D,45),cena_vhoda=97.,cena_vyhoda=97.,
                ves=WEIGHT,rezultat=-.001*WEIGHT,storona='LONG',barov=37,prichina='CLOSED')
            order.entry=t.vhod
            order.exit=t.vyhod
            order.result='CLOSED'
            order.expires=order.target
            key=P,t.vhod
            orders[P,str(D),False]=order,t
            local[key]=t.rezultat
            amounts[key]=SimpleNamespace(gross=0.,fee=.001*WEIGHT,rf=.0002)
            proof[key]=Campaign((),b'',0.,t.rezultat,Q(t.rezultat))
            motion[name,D,P]=dict.fromkeys(FEATURES,None)
            motion[name,D,P].update(net=t.rezultat,j=4)
        book[name]=orders,{},Evidence(proof,local),None,None,amounts
    output=reduce(book,signals,motion)
    assert len(output['cells'])>0 and len(output['support'])==80 and len(output['exclusions'])==1640
    assert output['support'].weight.sum()==0 and len(output['shapes'])==640
    assert output['funnel'].bought.sum()==2*len(signals[D,P].decisions)
    assert not output['funnel'].ban6.sum()
    for frame in output.values():
        assert frame.to_parquet(index=False,compression='zstd')


def test_missing_calendar():
    from s507.schema import Window,Snapshot,Signal
    from s507.codec import CONTEXT
    from r05_adapter import PAPERS,TRADE,END
    empty=Snapshot((),(),(),(),(Window((),(),None),)*4,0,0,-1,(None,None),(),
                   (None,)*6,2047-256)
    raw=encode(Signal(empty))
    data=pd.DataFrame([(p,str(d.date()),raw,False,False,False,False,False)
        for d in pd.bdate_range(TRADE,END) for p in PAPERS],columns=CONTEXT)
    axis=pd.DataFrame([dict(ticker=P,vremya=stamp(D,7),den=pd.Timestamp(D),
                            zapret_div=False,close=97.,div=0.)])
    output,ready=calendar(data,axis)
    assert not ready and output['windows'].n.sum()==31042 and output['windows'].seven.sum()==1
    assert output['barriers'].n.sum()==31042 and output['barriers'].left.sum()==0
    data.loc[0,'facts']='[]'
    with pytest.raises((ValueError,IndexError)):
        calendar(data,axis)
def test_cohort_budget():
    def terminal(used,prior):
        return dict(event='SUCCESS',calls=0,charged=used*MIB,total=(used+prior)*MIB)
    full=[terminal(16,0),terminal(16,16),terminal(16,32)]
    assert release_limit(full,14*MIB,2*MIB,3)==64*MIB
    with pytest.raises(ValueError,match='study quota'):
        study_limit(total_previous(full),1)
    with pytest.raises(ValueError,match='incomplete studies'):
        release_limit(full[:1],14*MIB,2*MIB,3)
    with pytest.raises(ValueError,match='release quota'):
        release_limit(full,14*MIB,2*MIB+1,3)


def test_front_same_edge_changed_component():
    def scores(a):
        return front([dict(book=k,sh=float(i),annual=a if k=='B' else 1.,dd=-float(i),days=45.)
                      for i,k in enumerate(NAMES)])
    one=scores(1.)
    two=scores(1.+2**-52)
    docs=dict(author=dict(scores=one),independent=dict(scores=one))
    assert len(verify(docs))==288
    docs['independent']['scores']=two
    with pytest.raises(ValueError,match='coordinate order'):
        verify(docs)
