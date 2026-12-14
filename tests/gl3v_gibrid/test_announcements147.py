import pandas as pd
import pytest
from models_v2.gl3v.gibrid.disclosure_state import prepare,active


def events():
    return pd.DataFrame(dict(time=pd.date_range('2019-01-01',periods=5),
          known=pd.date_range('2019-01-02',periods=5),id=list('abcde'),isin='A',ref='8',
          dps=['4','0','2','','9'],record=['2019-01-30']*2+['2019-02-20']*3,
          ticker='IRAO',currency='RUB',cancel=['False','False','False','True','False']))


def test_causal():
    days = pd.date_range('2019-01-01',periods=6)
    p = events()
    a = active(prepare(p),days)
    assert a.cash.tolist()==[4,2,9]
    assert a.date.dt.day.tolist()==[2,4,6]
    assert a.record.dt.month.tolist()==[1,2,2]
    p.loc[3:,'dps']='100'
    pd.testing.assert_frame_equal(active(prepare(p),days[:4]),a.iloc[:2])


def test_blank_and_conflict():
    p = events()
    p.loc[0,'record']=None
    assert active(prepare(p),['2019-01-02']).empty
    with pytest.raises(ValueError):
        prepare(pd.concat([p,p.assign(dps='1')]))


def test_units_and_settlement():
    from models_v2.gl3v.gibrid.krug147_149 import additions
    p = events().iloc[:1].copy()
    p['ticker'] = 'VTBR'
    p['dps'] = '0.002'
    d = pd.to_datetime(['2019-01-25','2019-01-28'])
    e = active(prepare(p),d)
    k = pd.DataFrame(dict(ticker='VTBR',date=d))
    q = pd.DataFrame(dict(ticker='VTBR',date=pd.to_datetime(['2019-01-24','2019-01-28']),close=[200.,1.]))
    a = additions(k,e,q,1)
    assert a.shape==(4,2) and (a[:,0]==0).all()
    assert a[:,1].tolist()==pytest.approx([.0025]*4)
