import pandas as pd
import pytest

from candidate.numbers import family,ranks
from r05_adapter import bind


def test_masks():
    for coarse,n in [(False,128),(True,16)]:
        signs = family([[0.]*7,[1.]*7,[-1.]*7],[200]*7,coarse)
        assert signs['masks']==n and signs['n'][0]==n and signs['nmax'][0]==n
        assert signs['n'][1]==1 and signs['nmax'][1]==2
        assert signs['n'][2]==n and signs['nmax'][2]==n


def test_different_sizes():
    data = [[.1,.2,-.4,.5,.5,-.4,.5],[1.,1.,1.,1.,0.,0.,0.],[0.]*7]
    n = [3,4,5,6,7,8,9]
    d = family(data,n)
    assert d['observed'][0]==pytest.approx(.4/18)
    assert d['n'][1]>=64
    with pytest.raises(ValueError):
        family(data,n[:-1])


def test_boundary_deduction():
    bind()
    from c104_book import best5_tables
    from c107_independent_book import best5_tables as peer
    dates = pd.bdate_range('2018-11-01',periods=60)
    legs = [(dates[i],dates[i+1],.01) for i in range(0,36,2)]
    legs += [(pd.Timestamp('2018-12-28'),pd.Timestamp('2019-01-02'),.2),
             (pd.Timestamp('2019-01-03'),pd.NaT,.1)]
    trades = pd.DataFrame(legs,columns=['vhod','vyhod','rezultat']).assign(ticker='AFLT')
    trades['trade_id'] = trades.index
    days = pd.DataFrame(dict(den=dates,ticker='AFLT',net=0.))
    for t in trades.itertuples():
        on = dates[-1] if pd.isna(t.vyhod) else t.vyhod
        days.loc[days.den==on,'net'] += t.rezultat
    for implementation in (best5_tables,peer):
        for edge in (False,True):
            t,d = trades.copy(),days.copy()
            if edge:
                t.loc[19,'rezultat'] += .3
                d.loc[d.index[-1],'net'] += .3
            tables = dict(implementation(d,t),trades=t,dni=d)
            report = ranks(tables)
            assert report['cross']==report['censored']==report['removed']==1
            assert report['k']==pytest.approx([.38/17,0.] if edge else [.18/17,.1/17])
            damage = tables['best5_selected']
            damage.loc[0,'deduction_day'] = pd.Timestamp('2018-12-28')
            with pytest.raises(ValueError,match='deduction'):
                ranks(tables)


def test_one_complete_trade_still_removed():
    bind()
    from c104_book import best5_tables
    from c107_independent_book import best5_tables as peer
    when = pd.Timestamp('2016-01-08')
    trades = pd.DataFrame(dict(ticker=['AFLT'],vhod=[when],vyhod=[when+pd.Timedelta(hours=1)],
                               rezultat=[-.05],trade_id=[0]))
    days = pd.DataFrame(dict(den=[when],ticker=['AFLT'],net=[-.05]))
    for fn in (best5_tables,peer):
        m = ranks(dict(fn(days,trades),dni=days,trades=trades))
        assert m['removed']==1 and m['k']==[0.,0.]
