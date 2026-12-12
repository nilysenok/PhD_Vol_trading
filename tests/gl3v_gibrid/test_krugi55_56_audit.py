"""Past close returns stay in variance units and use a fixed market universe."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import krug55_prices as author
from models_v2.gl3v.gibrid.krug55_56_core import forecast
spec=importlib.util.spec_from_file_location('audit5556',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi55_56.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)


def prices():
    dates=pd.bdate_range('2019-01-01',periods=12)
    return pd.concat([pd.DataFrame(dict(ticker=t,date=dates,close=100*np.exp(-.01*(i+1)*np.arange(12)))) for i,t in enumerate(audit.TICKERS)],ignore_index=True)


def test_irao_conversion_once_vtbr_unchanged_source_preserved():
    p=pd.DataFrame(dict(ticker=['IRAO','IRAO','VTBR','VTBR'],date=pd.to_datetime(['2015-01-19','2015-01-20','2024-07-14','2024-07-15']),close=[.0071,.7615,200.,201.]))
    original=p.copy(deep=True);result=author.normalize(p)
    np.testing.assert_allclose(result.close,[.71,.7615,200.,201.],rtol=0,atol=1e-14)
    pd.testing.assert_frame_equal(p,original)


@pytest.mark.parametrize('kind,returns,expected',[(55,[-.1,.2,-.3,.4,-.5],.14),(56,[-.1,.2,.3,.3,.4],.0575)])
def test_known_variance_units_and_exact_one_trim(kind,returns,expected):
    dates=pd.bdate_range('2019-01-01',periods=6)
    p=pd.DataFrame(dict(ticker='AFLT',date=dates,close=np.exp(np.r_[0,np.cumsum(returns)])))
    hist=author.history(p,5,kind)
    assert hist.risk_floor.iloc[:5].isna().all()
    np.testing.assert_allclose(hist.risk_floor.iloc[-1],expected,atol=1e-14,rtol=0)


def test_fixed_universe_median_not_target_eligible_papers():
    p=prices();row=pd.DataFrame(dict(ticker=['AFLT'],date=pd.to_datetime(['2019-01-10']),rv=[0.]))
    risk=author.floor_for_rows(row,p,5,55)
    np.testing.assert_allclose(risk.risk_floor,[2*.09**2],rtol=0,atol=1e-14)
    sparse=p.loc[p.ticker.isin(audit.TICKERS[:11])]
    assert author.floor_for_rows(row,sparse,5,55).risk_floor.isna().all()


@pytest.mark.parametrize('kind',[55,56])
def test_independent_history_and_strict_past_prices(kind):
    p=prices();rows=pd.DataFrame(dict(ticker=['AFLT'],date=pd.to_datetime(['2019-01-10'])))
    own=audit.floors(rows,p,5,kind);actual=author.floor_for_rows(rows,p,5,kind)
    np.testing.assert_allclose(actual.risk_floor,own.risk_floor,rtol=1e-12,atol=1e-14)
    changed=p.copy();changed.loc[changed.date.ge('2019-01-10'),'close']*=100
    after=author.floor_for_rows(rows,changed,5,kind)
    np.testing.assert_array_equal(actual.risk_floor,after.risk_floor)
    assert actual.risk_date.lt(rows.date).all()


@pytest.mark.parametrize('kind',[55,56])
def test_missing_history_preserves_forecast_row(kind):
    p=prices().loc[lambda p:p.date.le('2019-01-03')]
    row=pd.DataFrame(dict(ticker=['AFLT'],date=pd.to_datetime(['2019-01-04']),tp=pd.to_datetime(['2019-01-07']),rv=[.001],A=[.001],B=[.001],f_harj=[.001]))
    events=pd.DataFrame(columns=['ticker','published','known','stop','dps','record','status','E1','E2'])
    result=forecast(row,1,kind,events,p)
    assert len(result)==1
    for rule in ('N5','N10','N22'):
        np.testing.assert_array_equal(result[f'H{kind}_{rule}'],[.001])
        assert result['risk_floor_'+rule].isna().all()


def test_price_level_rescaling_does_not_change_variance():
    p=prices();changed=p.copy();changed.close*=1000
    before=author.history(p,5,56);after=author.history(changed,5,56)
    np.testing.assert_allclose(before.risk_floor,after.risk_floor,rtol=1e-10,atol=1e-13)
