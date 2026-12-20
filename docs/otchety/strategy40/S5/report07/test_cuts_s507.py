from types import SimpleNamespace
import json
import pytest
import pandas as pd

from report07.export import binding,lines,study_code,digest,packed,PIN,ALL
from report07.cuts import status,verify_effects,reserve_counts,good,REQUIRED
from s507.coverage import matched
from datetime import timedelta
from study07.test_flow_s507 import sample,D


def example():
    return [sample(0,-.001),sample(1,-.001,D+timedelta(days=1))]

from study07.flow import flat


def test_bind():
    assert digest(packed(study_code()))==PIN
    assert len(ALL)==44 and binding('matrix','01')['trial']=='01'
    assert list(map(len,REQUIRED.values()))==[6,4,4]
    for mode,num in [('cash','02'),('matrix','02'),('R','01')]:
        with pytest.raises(ValueError):
            binding(mode,num)


def test_status_preserves_denial():
    pos=SimpleNamespace(status='SUPPORTED',sign=1,agreement=True)
    zero=SimpleNamespace(status='SUPPORTED',sign=0,agreement=True)
    sensitive=SimpleNamespace(status='SUPPORTED',sign=1,agreement=False)
    rare=SimpleNamespace(status='INSUFFICIENT',sign=None,agreement=None)
    assert status([rare,zero])=='REJECT'
    assert status([rare,pos])=='INSUFFICIENT'
    assert status([pos,sensitive])=='UNSTABLE'
    assert status([pos,pos])=='POSITIVE'


@pytest.mark.parametrize('bad',['sign','fresh','exact','within','prefix','control','matched0_dates'])
def test_exact_and_absent(bad):
    def section(cases):
        return dict(flat(matched('A_J',cases)),label='A_J',book='A_J',control='AJ',combined=False,
                    sides=2,required=True)
    f=pd.DataFrame([section(example()),section([])])
    verify_effects(f)
    if bad in ('fresh','sign','exact'):
        f.loc[1,bad]=0
    elif bad in ('within','prefix'):
        f.loc[0,bad]='["0","1"]'
    elif bad=='control':
        f.loc[0,bad]='Q'
    else:
        f.loc[0,bad]=10000
    with pytest.raises(ValueError):
        verify_effects(f)


@pytest.mark.parametrize('n',[0,499*16+1,23165])
def test_stride(n):
    raw=list(lines(pd.DataFrame(dict(i=range(n)))))
    assert len(raw)<=500
    assert [row[0] for line in raw[1:] for row in json.loads(line)]==list(range(n))


def test_price_status():
    x=pd.Series(dict(net=1.,xs=1.,k=0.,clean=1.))
    assert good(x)
    for k in ('net','xs','clean','k'):
        y=x.copy()
        y[k]=-1e-18 if k=='k' else 0
        assert not good(y)


def test_cash():
    c=pd.DataFrame({'n':[0,0]})
    r=pd.DataFrame(columns='n accepted wanted strict denied reserve_denied'.split())
    h=pd.DataFrame(columns='n accepted sale'.split())
    reserve_counts(c,h,r)
    r.loc[0]=[1,1,0,0,0,1]
    h.loc[0]=[1,1,'NOT_FILLED']
    reserve_counts(c,h,r)
    r.loc[1]=[1,1,1,0,1,1]
    h.loc[1]=[1,1,'ON_TIME']
    c.loc[1]=1
    reserve_counts(c,h,r)
    r.loc[1,'reserve_denied']=0
    with pytest.raises(ValueError):
        reserve_counts(c,h,r)


def test_steps():
    from report07.strata import stage
    from s507.schema import NAMES
    from study07.geometry import COMPARE,BASES,REMOVALS
    from study.summary import TARGET
    clocks=[dict(book=a,part=p,n=2,net=1.,x=.7) for a in NAMES for p in ('R1','R2')]
    rankings=[dict(book=a,**{'target_'+k:1 for k in TARGET},
        **{'gate_'+k:1 for k in ('sh','positive','w5','dd','measure')}) for a in NAMES]
    def support(pre,label,p):
        return dict(book=pre+label,label=label,part=p,status='SUPPORTED',weight=1,
                    agreement=True,sign=1)
    frames=dict(clock=pd.DataFrame(clocks),scores=pd.DataFrame(rankings),
            support=pd.DataFrame([support(*k) for k in BASES]),
            exclusions=pd.DataFrame([dict(support(pre,label,p),excluded=o) for pre,label,p,o in REMOVALS]),
            differences=pd.DataFrame([dict(a=a,b=b,part=p,net=1.,xs=.5,k=0.,gross=1.,clean=.8)
                                      for a,b,p in COMPARE]))
    def choice():
        result=stage(frames)
        assert len(result)==12
        return result.set_index(['book','part']).loc['E_A','R2']
    assert choice().combined_status=='POSITIVE'
    # A rejected on one year, insufficient on another, sensitive on one full row.
    removed=frames['exclusions']
    pick=(removed.book=='E_A_J')&(removed.part=='R2')
    removed.loc[pick&removed.excluded.eq('2019'),'sign']=0
    removed.loc[pick&removed.excluded.eq('2020'),'status']='INSUFFICIENT'
    main=frames['support']
    main.loc[main.book=='E_A_N','agreement']=False
    q=choice()
    assert q.rejected=='A_J/2019' and q.underpowered=='A_J/2020' and q.unstable=='A_N'
    assert q.decision==q.years==q.combined_status=='REJECT' and q.required=='UNSTABLE'
    removed.loc[pick,'sign']=1
    assert choice().combined_status=='INSUFFICIENT'
    removed.loc[pick,'status']='SUPPORTED'
    assert choice().combined_status=='UNSTABLE'
    main['agreement']=True
    # Without the daytime control a funded night alone cannot reject.
    table=frames['differences']
    table.loc[(table.a=='E_A')&(table.b=='E_AJ'),'clean']=0.
    assert choice().failed=='E_AJ'
    frames['clock'].loc[frames['clock'].book=='AJ','n']=0
    q=choice()
    assert q.no_fills=='E_AJ' and q.failed=='' and pd.isna(q.money) and q.decision=='INSUFFICIENT'
    table.loc[(table.a=='E_A')&(table.b=='E_REF'),'net']=0
    assert choice().decision=='REJECT' and choice().failed=='E_REF'


def test_form():
    from report07.export import record,check_form,MAX_RAW
    data=pd.DataFrame(dict(text=['нет']*1500,n=[None]*1500,ratio=['1/2001']*1500))
    raw=''.join(lines(data)).encode()
    blob,info=record(raw,len(data))
    assert blob[3:8]==bytes(5) and check_form(blob,info)==raw and record(raw,len(data))==(blob,info)
    for k,item in [('bytes',123),('sha','a'*64),('plain_bytes',10),('plain_bytes',len(raw)+1),
                   ('plain_bytes',MAX_RAW+1),('plain_sha','b'*64),('rows',0)]:
        with pytest.raises(ValueError):
            check_form(blob,dict(info,**{k:item}))
    for extra in [blob,b'\0']:
        with pytest.raises(ValueError):
            check_form(blob+extra,dict(info,bytes=len(blob+extra),sha=digest(blob+extra)))
