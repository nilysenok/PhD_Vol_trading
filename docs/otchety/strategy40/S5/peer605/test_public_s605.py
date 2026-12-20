from decimal import InvalidOperation
import pytest
from peer605.public import integer,blob,REV,REPORT,run,types


@pytest.mark.parametrize('k',['120','120.0','120.000','1.2e2'])
def test_exact_count(k):
    assert integer(k)=='120'


@pytest.mark.parametrize('k',['','1.0001','NaN','-inf'])
def test_invalid_count(k):
    with pytest.raises((ValueError,InvalidOperation)):
        integer(k)


def test_closed_scope():
    with pytest.raises(ValueError):
        blob(REV,'tables/../x.csv',REPORT)
    with pytest.raises(ValueError):
        blob('HEAD','summary01.jsonl',REPORT)
    with pytest.raises(ValueError):
        run('02')


def test_empty_mass():
    t=dict.fromkeys(('support sensitivity matched orientation trades duration P V loss_counts state '
                     'ticker_year ticker_quarter S C').split(),[])
    r=dict.fromkeys(('weight cells left_buys right_buys left_dates right_dates left_papers right_papers '
                     'original_sign fresh_sign exact_sign prefix within stable').split(),'')
    r.update(weight='0.0',cells='0')
    t.update(sensitivity=[r])
    types(t)
    for k in ('stable','within','prefix','cells'):
        t['sensitivity']=[dict(r,**{k:'1'})]
        with pytest.raises(ValueError):
            types(t)
