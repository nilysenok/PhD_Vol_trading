"""Use the actual reducers on a seven-bar deterministic fixture."""
from copy import deepcopy
import numpy as np
import pandas as pd
from r05_adapter import bind
from rank01.order import audit,RANK,SELECT
bind()


def witness(q=101,z=95):
    import c_ispolnenie as core
    import c104_book as first
    import c107_independent_book as second
    prices = np.array([100,q,100,z,100,100,z],float)
    active = np.array([1,0,1,0,1,1,0],float)
    slots = pd.date_range('2018-06-07 10:00',periods=7,freq='10min')
    b = pd.DataFrame(dict(vremya=slots,den=slots.normalize(),open=prices,close=prices,div=0.))
    p = 'AFLT'
    def author(weight):
        pos = active*weight
        t = core.sdelki_iz_pozicij({p:b},{p:pos},{p:np.zeros(len(b),dtype=np.int8)})
        t['trade_id'] = t.index
        d = core.v_dni(b,pos).assign(ticker=p)
        return dict(trades=t,dni=d,**first.best5_tables(d,t))
    weight = 2000/2001
    _,days,_,records = second._one(p,b,active)
    trades = pd.DataFrame(records)
    trades['trade_id'] = trades.index
    trades[['rezultat','ves']] *= weight
    days[['net','eksp','komissiya','oborot']] *= weight
    peer = dict(trades=trades,dni=days,**second.best5_tables(days,trades))
    return author(1.),author(weight),peer


def edge(near):
    from c104_book import best5_tables
    source = witness()[0]
    t = source['trades'].copy()
    t.rezultat = [1.,near,-1.]
    return dict(trades=t,dni=source['dni'],**best5_tables(source['dni'],t))


def demonstrate():
    r,a,b = witness()
    return dict(size=audit(r,a,True),between=audit(a,b),same=audit(r,r),cut=audit(*witness(90,104)[1:]),
                tie=audit(edge(1.),edge(1.)),cross=audit(edge(np.nextafter(1.,0.)),edge(np.nextafter(1.,2.))))
