import numpy as np
from book import Scenario
from series04.test_holds import example
from series04.longbook import order
from series07.at_open import mixed
from . import rules354 as ext
from .verify_extend import split_missed


def test_recovery_at_morning_and_right_edge():
    p,e=example()
    p.split=10
    e[120:138:2,0]=True
    p.average=np.zeros_like(e,float)
    p.daily_hit=np.zeros_like(e)
    p.daily_hit[120,0]=True
    p.market[121:124,1,3]=[99,99,100]
    p.market[129:134,1,3]=[95,95,95,np.nan,96]
    p.close[121,0,1]=99.
    p.close[129,0,1]=90.
    src=order(p,p.average,p.average,e,62)
    rules=ext.sequence(p,src,46,1,6,ext.decision)
    def run():
        return mixed(p,rules,Scenario(delay=1),ext.GROUPS)
    b=run()
    assert b['A']['sell'].tolist()==[62,332]
    assert b['B']['sell'].tolist()==[170,332]
    assert b['C']['sell'].tolist()==[332,62]
    p.close[122:127,0,:]=88.
    p.market[124,1,3]=80.
    y=run()
    assert y['B'][0]['sell']==170 and y['A'][0]['posted']==b['A'][0]['posted']
    for k in 'ABCTU':
        v=ext.missed_at_order(p,b[k],b['X'],46,6)
        split_missed(p,b[k],b['X'],46,6,v)
        assert v['edge'][1][0]==2
    for sell,kind in ((2,'closed'),(46,'held')):
        a=b['A'].copy()
        a[0]['sell']=54*2+sell
        v=ext.missed_at_order(p,a,b['X'],46,6)
        split_missed(p,a,b['X'],46,6,v)
        assert v[kind][0][0]


def test_morning_guard_and_evening_confirmation():
    from .rules355 import execute,GROUPS
    p,e=example()
    e[:]=False
    e[[121,127,133],:4]=True
    zero=np.zeros_like(e,float)
    src=order(p,zero,zero,e,224,2)
    p.s_group=e.copy()
    p.s_group[121,1]=False
    p.clear=np.ones_like(e)
    p.clear[124,2]=False
    p.close[125,0,1]=99.
    p.close[125,1,1]=np.nan
    p.close[125,1,45]=np.nan
    p.close[125:129,2,45]=90.
    p.close[125,3,45]=105.
    p.present[125,3,47]=False
    r=ext.sequence(p,src,2,4,8,None,'ABCTUVX')
    p.execute=execute
    def run():
        return mixed(p,r,Scenario(delay=1),GROUPS)
    b=run()
    assert b['X'][0]['nday']==0 and b['X'][0]['release']==5
    assert b['A'][0]['release']==9 and len(b['X'])==12 and len(b['A'])==4
    assert b['A'][0]['sell']==440 and b['A'][1]['sell']==224
    assert b['V'][1]['sell']==224 and b['V'][0]['sell']==440
    assert b['B'][2]['sell']==224 and b['B'][1]['sell']==440
    assert b['C']['sell'].tolist()==[263,317,440,264]
    p.close[125,0,47:]=1.
    p.close[126:,0,:]=2.
    p.open[125,0,47]=70.
    y=run()
    assert y['C'][0]['sell']==263 and y['C'][0]['posted']==b['C'][0]['posted']


def test_owner_boundary_before_sale_and_future_entry():
    from . import rules356 as late
    p,daily=example()
    p.split=10
    late_mask=daily.copy()
    late_mask[120,:6]=True
    daily[121,1]=True
    daily[124,2]=True
    daily[123,3]=True
    p.open[123,3,10:12]=110.
    p.close[124,1,1]=99.
    p.close[125,1,1]=np.nan
    p.close[126,1,1]=100.
    z=np.zeros_like(daily,float)
    first=order(p,z,z,daily,224,10)
    r=late.setup(p,first,np.where(daily,10,2),order(p,z,z,late_mask,224,51))
    def run():
        return late.trade(p,r,Scenario(delay=1),late.GROUPS)
    b=run()
    assert b['A'][0]['sell']==224 and b['A'][0]['source_day']==0
    assert b['B'][0]['sell']==440 and b['B'][0]['source_day']==0
    assert b['B'][2]['sell']==224 and b['B'][3]['sell']==224
    assert b['C'][1]['sell']==332 and b['C'][1]['source_day']==1
    assert b['A'][1]['sell']==440 and b['A'][1]['source_day']==-1
    assert b['C'][2]['sell']==224
    p.open[124,2,11]=120.
    p.close[127,1,1]=80.
    p.present[124,0,8:51]=False
    after=run()
    assert after['B'][0]['sell']==440 and after['C'][1]['sell']==332
    assert after['B'][2]['sell']==224
    p.daybook={(601,0):dict(buy=10,sell=224)}
    assert late.find(p,'A',605,0)==-1
    p.daybook[601,0]['sell']=267
    assert late.find(p,'A',605,0)==601


def test_calendar_decision_uses_elapsed_dates_only():
    import pandas as pd
    from .rules357 import choose,fits
    p,e=example()
    p.days=pd.bdate_range('2019-01-21',periods=19)
    def clock(k):
        return choose(p,k,p.first,0,-1,None,None,None,None)
    assert clock('A')==224 and clock('B')==278 and clock('C')==440
    assert fits(p.days[4]) and not fits(p.days[5])
    p.days=p.days[:6].append(pd.bdate_range('2019-02-01',periods=13))
    p.rf[:]=.99
    assert clock('A')==224 and clock('B')==278 and clock('C')==440
    p.days=p.days[:5].append(pd.bdate_range('2019-01-29',periods=14))
    assert clock('A')==224 and clock('B')==440 and clock('C')==440
    assert choose(p,'B',p.first,0,p.first+3,None,None,None,None)==224
