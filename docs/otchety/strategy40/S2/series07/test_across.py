"""A skipped first night does not move the final liquidation."""
import numpy as np
import pandas as pd
from series04.test_holds import Scenario,example
from series04.longbook import order
from book import matrices
from .across import move
from .rules307 import GROUPS,detail
from .at_open import mixed


def test_auction_cutoff_shifted_order_and_delayed_sale():
    for delay in (0,1):
        for close,opening in ((np.nan,90.),(100.,100.5),(100.,100.51)):
            p,x=example()
            p.days=pd.date_range('2018-12-31',periods=19)
            p.split=1
            src=order(p,np.zeros_like(x,float),np.ones_like(x,float),x,224)
            p.close[121,0,0]=close
            p.present[121,0,0]=np.isfinite(close)
            p.open[121,0,1+delay]=opening
            p.open[124,0,8]=np.nan
            p.present[124,0,8]=False
            p.open[124,0,9]=110.
            if delay:
                p.close[121,0,[1,2,8]]=1.
            rows=move(p,src,dict(A=1,B=2,C=8,D=43,T=43,U=46),dict.fromkeys('ABC',1))
            cfg=Scenario(delay=delay)
            b=mixed(p,rows,cfg,GROUPS)
            a,=b['A']
            assert a['trigger_day']==0 and a['day']==1 and a['buy']==1+delay
            if np.isnan(close):
                assert a['status']=='filter' and a['posted']==0
            elif opening>100.5:
                assert a['status']=='guard' and a['posted']==5848
            else:
                assert a['sell']==171 and a['posted']==a['q']==5848
            assert b['T'][0]['sell']==225
            assert b['C'][0]['guard']==100.5 and b['C'][0]['sell']==171
            assert (b['T']['limit']==b['C']['limit']).all()
            m=matrices(p,b['C'],cfg)
            assert not m['active'][0].any() and not m['net'][0].any()
            assert m['active'].sum()==4
            extra=detail(p,b,{},cfg)
            assert extra['C']['years']==extra['C']['halves_crossed']==[1,1,1]


def test_pair_counts_and_buy_slots_are_compared_on_the_original_session():
    from .verify_across import align,confirm,relative
    from .across import compare
    p,x=example()
    p.split=1
    src=order(p,np.zeros_like(x,float),np.ones_like(x,float),x,224)
    orders=move(p,src,dict(A=8,U=8),dict(A=1))
    b=mixed(p,orders,Scenario(),[('A','U')])
    a,u=b['A'],b['U']
    v=compare(p,a,u,Scenario())
    assert v['shifted']==[1,0] and v['shared']==[1,0] and 'paired_raw' not in v
    assert a['buy']==u['buy'] and align(p,a)['buy']==align(p,u)['buy']+54
    confirm(p,align(p,a),align(p,u),v,Scenario())
    relative(p,a,u,v)


def test_night_decision_never_uses_the_future_auction_or_the_next_bar():
    from .rules308 import decision
    p,x=example()
    y=p.close[120,0]
    y[45]=95.
    h=np.full(x.shape,37)
    for z in [99.,110.,np.nan]:
        p.close[121,0,1]=z
        t,d,a=decision(p,x,h,x)
        assert not d['A'][120,0] and t['A'][120,0]==46 and a['A'][120,0]
        assert d['B'][120,0] and t['B'][120,0]==2 and a['B'][120,0]
        assert a['C'][120,0]==(z<100.)
    p.market[120,45,3]=95.
    assert not decision(p,x,h,x)[1]['B'][120,0]
    p.market[120,45,3]=np.nan
    assert not decision(p,x,h,x)[2]['B'][120,0]


def test_first_crossing_uses_only_completed_bars_and_no_auction_index():
    from .rules309 import choices
    p,x=example()
    y=p.close[121,0]
    p.market[121,0]=np.nan
    y[:4]=[101.,100.,99.,101.]
    p.open[121,0,1]=99.
    p.market[121,1,0]=101.
    p.market[121,1:4,3]=101.
    assert choices(p,120,0)==(3,0,4)
    y[0]=99.
    assert choices(p,120,0)==(0,2,4)
    y[1:7]=98.
    y[7]=99.
    p.market[121,7,3]=98.
    assert choices(p,120,0)==(0,8,8)
    p.market[121,1,0]=100.
    assert choices(p,120,0)==(0,8,0)


def test_gap_recovery_compares_different_slots_in_the_same_morning():
    from .rules309 import GROUPS,detail
    p,x=example()
    p.days=pd.date_range('2018-12-31',periods=19)
    p.split=1
    src=order(p,np.zeros_like(x,float),np.ones_like(x,float),x,224)
    for delay in (0,1):
        times=dict(A=3,B=2,C=4,D=43,T=43,U=46,V=2,W=8)
        rows=move(p,src,times,dict.fromkeys('ABCVW',1))
        cfg=Scenario(delay=delay)
        b=mixed(p,rows,cfg,GROUPS)
        c=detail(p,b,{},cfg)['C']
        assert c['shifted']==c['last']['shifted']==[1,0]
        assert c['times']==[0,0,1,0,0,0,0]
        assert c['to_morning']['years']==[1,1,1]


def test_second_night_trigger_order_and_missing_first_sale():
    from .rules310 import decision,GROUPS,detail
    for rise in (True,False):
        for delay in (0,1):
            p,x=example()
            p.days=pd.date_range('2018-12-30',periods=19)
            p.split=2
            src=order(p,np.zeros_like(x,float),np.ones_like(x,float),x,224)
            h=np.full_like(x,37,dtype=int)
            p.close[120,0,45]=99.
            p.open[120,0,46:48]=99.
            p.close[121,0,0]=99. if rise else 100.
            p.close[122,0,0]=np.nan
            spec=decision(p,src,h)
            assert spec[2]['C'][120,0]==rise
            assert spec[1]['B'][120,0]==2 and spec[1]['C'][120,0]==(1 if rise else 2)
            p.close[122,0,0]=100.
            p.present[124,0,8:52]=False
            p.open[124,0,8:52]=np.nan
            if delay:
                p.close[122,0,2]=5.
            rules=move(p,src,*decision(p,src,h))
            cfg=Scenario(delay=delay)
            b=mixed(p,rules,cfg,GROUPS)
            extra=detail(p,b,{},cfg)
            assert b['B'][0]['guard']==100.5 and b['B'][0]['due']==116
            assert b['C'][0]['day']==(1 if rise else 2)
            for k,y in b.items():
                a,=y
                assert a['q'] and a['day']*54+a['sell']==268
            assert extra['B']['years']==extra['B']['halves_crossed']==[1,1,1]
            assert extra['C']['years']==[int(not rise)]*3
