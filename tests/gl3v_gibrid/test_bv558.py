import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import bv558 as j


def bars():
    return pd.DataFrame(dict(timestamp=pd.to_datetime([
        '2016-01-11 12:00','2016-01-11 12:10','2016-01-12 10:00',
        '2016-01-12 10:10','2016-01-13 12:00','2016-01-14 10:00']),
        close=[1.,2.,8.,4.,4.,16.]))


def test_return_pair_stops_at_boundary():
    x = j.rebuild(bars())
    a = np.log(2.)**2
    np.testing.assert_allclose(x.rv,[a,5*a,0.,4*a])
    np.testing.assert_allclose(x.bv,[0.,np.pi*a,0.,0.])
    np.testing.assert_allclose(x.jump,[a,(5-np.pi)*a,0.,4*a])
    assert not x.bv.iloc[1]==2*np.pi*a
    assert x.rv.iloc[1]>a


def test_prefix_and_negative_controls():
    raw = bars()
    prior = j.rebuild(raw.iloc[:4])
    raw.loc[4:,'close'] *= 11
    pd.testing.assert_frame_equal(prior,j.rebuild(raw).iloc[:2],check_exact=True)
    with pytest.raises(ValueError):
        j.rebuild(raw.iloc[:1])
    with pytest.raises(ValueError):
        j.rebuild(raw.iloc[::-1])
    with pytest.raises(ValueError):
        j.rebuild(raw.assign(close=0.))
    with pytest.raises(ValueError):
        j.compare(prior.iloc[:1],prior)


def test_tiny_jump_changes_indicator_even_if_close():
    daily = j.rebuild(bars())
    adjusted = daily.copy()
    adjusted.iloc[2,adjusted.columns.get_loc('jump')] = 1.e-16
    _,bad = j.compare(daily,adjusted)
    assert len(bad)==1 and bad.indicator.all() and not bad.jump.any()
    _,bad = j.compare(daily.drop(columns='bv'),daily)
    assert bad.empty


def test_scope_before_io(monkeypatch):
    def forbidden(*args,**kwargs):
        pytest.fail('unexpected read')
    monkeypatch.setattr(pd,'read_parquet',forbidden)
    for end in ['2026-02-04','2019-12-30',None]:
        with pytest.raises(ValueError,match='scope'):
            j.matrix(end)
        with pytest.raises(ValueError,match='scope'):
            j.read('AFLT',end)


def test_reconstruction_certificates():
    def table(folder,name):
        return (pd.read_csv(j.OUT.parents[1]/folder/'a558'/f'{name}.csv',float_precision='round_trip')
                .rename(columns={'zero_n':'zeros'}).set_index(['end','ticker'],verify_integrity=True).sort_index())
    for name,cols in [('sources',['source_sha','rows','rv_sha','sha256']),
                      ('summary',['n','first','last','has_bv','zeros'])]:
        a,b = [table(k,name) for k in ('parts','checks')]
        pd.testing.assert_frame_equal(a[cols],b[cols],check_exact=True)
        assert len(a)==85 and a.groupby(level=0).size().eq(17).all()
        assert a.index.levels[0].tolist()==j.ENDS
    assert a.filter(regex='^fail_').eq(0).all().all()
    assert a.groupby(level=0).zeros.sum().tolist()==[0,0,0,4,4]
    assert b.filter(regex='^err_|^absent$|^extra$|^zero_err$|^nonfinite$|^negative$|^above$').eq(0).all().all()
    assert b[['max_jump','max_bv','max_rv']].max().max()<1.e-14
    assert a.has_bv.eq(1).all()
