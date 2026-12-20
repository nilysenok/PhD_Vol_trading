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
