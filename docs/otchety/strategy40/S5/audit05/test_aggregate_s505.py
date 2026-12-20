"""Small independent negative tests, no access to any publication."""
import pytest
from audit05.aggregate import cash_rows


def cases():
    ledger=[]
    reserves=[]
    fills=[]
    for kind in ('FIRST','AGAIN','NIGHT'):
        ledger.append(dict(n=1,kind=kind,daylight=int(kind!='NIGHT'),accepted=1))
        fills.append(dict(n=1,kind=kind))
        got=int(kind=='FIRST')
        reserves.append(dict(n=1,kind=kind,state='Y' if kind=='AGAIN' else '-',accepted=1,strict=got,
                             eligible=int(kind=='AGAIN'),wanted=1,wanted_lost=0,first_lost=0,
                             own_denial=1-got,need_full=1-got,full_deficit=(1-got)/1000,
                             reserve_denied=1-got,reserve_deficit=(1-got)/1000,retained_net=-got/1000))
    return ledger,reserves,fills


def test_separate_cash_checks():
    cash_rows([],[],[])
    cash_rows(*cases())
    for state in ('X','Y'):
        a,b,c=cases()
        b[1].update(eligible=0,wanted_lost=1,first_lost=1,own_denial=0,state=state)
        cash_rows(a,b,c)
        b[1].update(own_denial=1)
        with pytest.raises(AssertionError):
            cash_rows(a,b,c)


@pytest.mark.parametrize('which,key,value',[(0,'daylight',0),(0,'kind','AGAIN'),(1,'wanted_lost',1),
          (1,'full_deficit',0),(1,'reserve_deficit',0),(1,'eligible',0),(2,'daylight',1),
          (2,'retained_net',.2),(2,'first_lost',1),(2,'kind','FIRST')])
def test_bad_entry(which,key,value):
    a,b,c=cases()
    (a if key=='daylight' else b)[which][key]=value
    with pytest.raises(AssertionError):
        cash_rows(a,b,c)
