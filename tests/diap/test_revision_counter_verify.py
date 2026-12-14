from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
from revision_market_check_fixtures import books,ref
from revision_market_author import derive
import revision_counter_author as author
from revision_counter_verify import reconcile,PAIRS


@pytest.fixture(scope='module')
def panel():
    x=books()
    a=derive(x)
    b=author.derive(a['D'],a['T'],a['F'],{i:v['positions'] for i,v in x.items()},ref())
    return b,a['T'],a['F'],ref(),dict.fromkeys(PAIRS,'available')


def test_valid(panel):
    reconcile(*panel)


@pytest.mark.parametrize('k,c,v',[('O','at','1970'),('O','shift',2.),('O','last',-11.),
                                    ('U','top5',99),('U','entry','1970'),('V','b',9.5)])
def test_bad(panel,k,c,v):
    b,*other=panel
    copy=b[k].copy()
    copy[c]=v
    with pytest.raises(ValueError):
        reconcile({**b,k:copy},*other)


def test_ref(panel):
    *rest,pairs=panel
    with pytest.raises(ValueError):
        reconcile(*rest,{**pairs,'8/0':'unavailable'})


def test_reduction(panel):
    from revision_counter_slices import reduce
    from revision_market_verify import nested
    import json
    b,*_,pairs=panel
    b['V'].attrs['pairs']=pairs
    result=reduce(b)
    assert nested(result,json.loads(json.dumps(result,allow_nan=False)))==0


def test_independent_derive(panel):
    import revision_counter_check as independent
    from revision_market_verify import compare,nested,reconcile as book_ties
    from revision_counter_slices import reduce
    generated=books()
    a=derive(generated)
    z=independent.derive(a['D'],a['T'],a['F'],
                         {i:t['positions'] for i,t in generated.items()},ref())
    book_ties(z,'B')
    reconcile(z,a['T'],a['F'],ref(),z['V'].attrs['pairs'])
    for k in z:
        assert compare(k,panel[0][k],z[k])<=2e-12
    assert nested(reduce(panel[0]),reduce(z))<=2e-12
