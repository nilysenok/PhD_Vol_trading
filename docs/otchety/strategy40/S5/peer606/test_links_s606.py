from itertools import product
import pytest
from peer606.links import replacement, sales
from peer606.test_charges_s606 import books
from peer606.universe import JOINT, PART, DAY
from peer606.invariants import Compare


def sample():
    a,e,totals=books()
    r,s = {},{}
    for p,t in product(JOINT,PART):
        n = a[p,t,'NIGHT']['net']
        r[p,t,'common','ok'] = dict(n=1,net=n,ref=n)
        r[p,t,'failed_day','nonfill'] = dict(n=2,net=0,ref=2*n)
    for p,t in product((*DAY,*JOINT),PART):
        s[p,t,'prompt']=a[p,t,'DAY'].copy()
    return dict(amounts=a,evening=e,replacement=r,sales=s)


def test_balance():
    d=sample()
    assert sales(d,Compare())=={'prompt':96}
    assert replacement(d,Compare())['E_CU']['count']['failed_day']==4


@pytest.mark.parametrize('bad',['n','net','ref','case','closed','fee'])
def test_tamper(bad):
    d=sample()
    if bad in ('closed','fee'):
        d['sales']['T','R1','prompt'][bad]+=1
        with pytest.raises(ValueError):
            sales(d,Compare())
    else:
        key = ('E_B','R2','failed_day','nonfill')
        if bad=='case':
            d['replacement']['E_B','R2','chain_gain','nonfill']=d['replacement'].pop(key)
        else:
            d['replacement'][key][bad]+=1
        with pytest.raises(ValueError):
            replacement(d,Compare())
