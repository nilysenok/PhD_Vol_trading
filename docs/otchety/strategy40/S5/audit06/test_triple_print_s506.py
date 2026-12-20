"""One cancellation or sign error must invalidate the independent receipt proof."""
from copy import deepcopy
from decimal import Decimal as D
import json
import pytest
from audit06 import triple_print as p, cross as c, test_cross_s506 as f


def portable(obj):
    return json.loads(json.dumps(obj,default=str))


@pytest.fixture(scope='module')
def dummy():
    books={}
    pairs=[]
    for n in (4,5,6):
        rows=c.aggregate(n,f.synthetic(n),f.equal)
        for k,r in rows.items():
            books[n,k]=r
            if k in ('A','E_A'):
                for j,q in enumerate(r['parts'].values()):
                    q.update(f.case((23,38,61)[j],3,(12,19,31)[j]))
                    q.update(entry_out=1,rf=q['net']-q['xs'])
            elif k!='REF118':
                for j,q in enumerate(r['parts'].values()):
                    q.update(f.case((5,11,16)[j],-1,(11,8,19)[j]))
                    q.update(entry_out=1,rf=q['net']-q['xs'])
            for j,q in enumerate(r['parts'].values()):
                if k!='REF118' and j==2:
                    q['entry_out']=2
                    q['k']-=1
        pairs.extend(c.compare(n,rows,f.equal))
    summary=c.overview(list(books.values()))
    return {k:portable(v) for k,v in books.items()},portable(pairs),portable(summary)


def test_print_all(dummy):
    books,pairs,summary=dummy
    checks,error=p.verify(books,pairs,summary)
    assert checks==3998 and error<2e-12
    assert len(p.frequency(pairs))<500 and len(p.books_table(books,pairs,summary))<500
    assert p.printnum(None)=='—' and p.printnum(D('-1e-20')).startswith('−')


@pytest.mark.parametrize('k','n active exp net gross fee xs k entry_net carry_net adj adjx frequency rate r1 r0'.split())
def test_reject_mismatch(dummy,k):
    books,pairs,summary=deepcopy(dummy)
    pairs[0][k]=str(D(pairs[0][k])+1)
    with pytest.raises(AssertionError):
        p.verify(books,pairs,summary)


def test_reject_front(dummy):
    books,pairs,summary=deepcopy(dummy)
    summary['groups'][2]['front'][0].pop()
    with pytest.raises(AssertionError):
        p.verify(books,pairs,summary)
