from decimal import Decimal as D
from fractions import Fraction as Q
import json
import pytest
from narrative07 import masks as m,omissions as o


@pytest.mark.parametrize('size',[16,128])
@pytest.mark.parametrize('v',[0,1,-1])
def test_grids(size,v):
    rows,result=m.infer({k:[v]*7 for k in m.PAIRS},[1]*7,size)
    assert rows[0]['A']==v and rows[-1]['A']==-v
    assert all(r['n']==r['nmax']==(1 if v>0 else size) for r in result.values())
    assert all(r['holm']==min(Q(3*r['n'],size),1) for r in result.values())


def test_difference():
    assert m.difference(2.5e-12,0)==2 and m.difference(-3.5e-12,0)==-4
    a=[100,10,20,1,7,-4,9]
    assert m.minimum(a,[1]*7,1,16)==Q(-89,4)
    assert m.minimum(a,[1]*7,1,128)==Q(-69,4)


def test_print_all():
    t=dict(slices=[],adjustment=[],maxT=[])
    for y in m.YEARS:
        for i,k in enumerate([*m.PAIRS,*m.PAIRS.values()]):
            t['slices'].append(dict(book=k,label=y,group='year',dates=1,net=D(i)/10**12))
    dates,terms=m.reconstruct(m.group(t['slices'],'book group label'))
    for size in (128,16):
        for k,r in m.infer(terms,dates,size)[1].items():
            entry=dict(r,book=k,masks=size)
            t['adjustment'].append(dict(entry,N=m.N,binary=19))
            t['maxT'].append(dict(entry,attempts=m.N,guard=r['search']))
    assert len(m.report(t).splitlines())<200
    t['adjustment'][0]['nmax']-=1
    with pytest.raises(AssertionError):
        m.report(t)


def fake(mass,v=0,ok=True):
    val=[str(v),'0','0']
    s=(v>0)-(v<0)
    return dict(weight=mass,means=json.dumps([['0']*3,val]) if mass else None,
                agreement=v==0 if mass else None,status='SUPPORTED' if ok and mass else 'INSUFFICIENT',
                contrasts=json.dumps([dict(ratios=[[x,'1'] for x in val],signs=[s,0,0])]) if mass else None,
                sign=s if mass else None,fresh=0 if mass else None,exact=0 if mass else None)


def test_extremes():
    a,b,c,r=o.summarize(fake(12,1),dict(A=fake(8,3),B=fake(8,-1),C=fake(8,1,False)))
    assert (a,b,c)==(2,1,0)
    assert r[0][1]=='1/0/1' and r[0][2].startswith('B ') and r[1][3].startswith('A×2')
    assert o.summarize(fake(0),dict(A=fake(0),B=fake(0)))[:3]==(0,0,2)
    assert o.summarize(fake(10),dict(A=fake(10),B=fake(0)))[:3]==(1,0,1)


@pytest.mark.parametrize('bad',[dict(weight=11),dict(sign=1),dict(exact=1),dict(agreement=False)])
def test_bad_row(bad):
    with pytest.raises(AssertionError):
        o.summarize(fake(10),dict(A=dict(fake(10),**bad),B=fake(0)))
