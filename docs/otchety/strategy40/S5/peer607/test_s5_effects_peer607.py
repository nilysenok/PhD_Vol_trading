import pytest
from peer607 import effects as e
from peer607.charges import Compare


@pytest.mark.parametrize('bad',[None,dict(added='2'),dict(lost='2'),dict(common='-1'),dict(delta='3')])
def test_one_missing_term(bad):
    books={(k,p):dict.fromkeys(e.METRICS,'0') for k,p in e.product(e.PATHS,e.PART)}
    rows={(a,b,p,k):dict(added='1',lost='-1',common='-2',delta='0')
          for a,b in e.REQUIRED+e.ADDED for p,k in e.product(e.PART,e.METRICS)}
    e.comparison(books,rows,Compare())
    if bad is None:
        rows.popitem()
    else:
        next(iter(rows.values())).update(bad)
    with pytest.raises(AssertionError):
        e.comparison(books,rows,Compare())


@pytest.mark.parametrize('bad',[dict(limit='0'),dict(gross='1'),dict(rf='0.1'),dict(fee='0.1')])
def test_side_charge(bad):
    r=dict(gross='0.01',net='0.009',xs='0.008',u='2',fee='0.001',rf='0.001',limit='0.0045')
    e.limit(r,Compare())
    with pytest.raises(AssertionError):
        e.limit(dict(r,**bad),Compare())


def test_rollover():
    r=dict(gross='0.01',net='0.01',xs='0.009',u='0',fee='0',rf='0.001',limit='')
    e.limit(r,Compare())
    with pytest.raises(AssertionError):
        e.limit(dict(r,limit='0'),Compare())


def test_needed():
    r=dict(buys='2',sides='4',paid='0.001',funding='0.0002',carried='-0.0003',
           night='0.0005',balance='-0.0004',unit='51',target='85',gap='34',breakeven='25.5')
    e.need(r,Compare())
    with pytest.raises(AssertionError):
        e.need(dict(r,night='0'),Compare())


@pytest.mark.parametrize('n,removed',[(0,0),(1,1),(30,2),(50,2),(70,4)])
def test_rank(n,removed):
    rows={(k,p):dict(buys=str(n),h5=str(removed)) for k,p in e.product(e.PATHS,e.PART)}
    e.indexed(rows)
    next(iter(rows.values()))['h5']=str(removed+1)
    with pytest.raises(AssertionError):
        e.indexed(rows)
