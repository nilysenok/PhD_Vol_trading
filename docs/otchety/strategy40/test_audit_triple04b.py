from fractions import Fraction
from itertools import product

import pytest

import audit_triple04b as t


def fake_source(books):
    labels=['REF',*books]
    rows=[dict(p=p,t=k,year=y,net='0.00') for p,y,k in product(labels,t.YEARS,t.NAMES)]
    totals=[dict(p=p,key=q,field='all' if q=='R' else 'part' if q.startswith('R') else 'year',
                 net='0.0',fee='0',buy='844') for p,q in product(labels,('R','R1','R2',*t.YEARS))]
    return rows,totals


@pytest.mark.parametrize('which',['605','606'])
def test_scope(which,monkeypatch):
    labels=t.LABELS[which]
    other=t.LABELS['605' if which=='606' else '606']
    rows,totals=fake_source(labels)
    monkeypatch.setattr(t,'source',lambda *args:(rows,totals))
    assert len(t.prepare(None,None,17,'REF',844,labels)[0])==476
    with pytest.raises(ValueError,match='119 cells'):
        t.prepare(None,None,17,'REF',844,other)
    rows.pop()
    with pytest.raises(ValueError,match='119 cells'):
        t.prepare(None,None,17,'REF',844,labels)


def test_composition(monkeypatch):
    def make(folder,pin,unit,ref,count,books):
        labels=(ref,*books)
        grid={k:Fraction(0) for k in product(labels,t.YEARS,t.NAMES)}
        fee={k:Fraction(0) for k in product(labels,t.YEARS)}
        return grid,fee
    monkeypatch.setattr(t,'prepare',make)
    out=[]
    assert t.audit(lambda _,**r:out.append(r))['count']==1071
    assert len(out)==18
    assert all(v['book'] in ('A','B','C') if v['study']=='605'
               else v['book'] in ('E_A','E_B','E_C') for v in out)
