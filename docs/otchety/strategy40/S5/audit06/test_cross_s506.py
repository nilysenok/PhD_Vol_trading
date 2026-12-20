"""Artificial S5-06 review checks. No access to published files."""
from copy import deepcopy
from decimal import Decimal as D
import json
import pytest
from audit06 import cross as c, triple as a


def equal(x,y):
    assert abs(D(x)-D(y))<D('1e-22')


def case(n,r,load,h=0):
    entry=D(n*r)
    return dict(n=n,active=n,exp=D(load),net=entry-h,gross=entry-h+n,fee=n,xs=entry-h-load,
                k=entry-1,entry_net=entry,carry_net=h)


@pytest.mark.parametrize('i',[0,1,4,11])
@pytest.mark.parametrize('j',[0,1,5,11])
@pytest.mark.parametrize('r',[0,-2,3])
@pytest.mark.parametrize('s',[0,-1,4])
def test_decomposition(i,j,r,s):
    x,y=case(i,r,i,1 if i else 0),case(j,s,2*j)
    t=c.contrast(x,y,equal)
    back=c.contrast(y,x,equal)
    for k in c.TERMS:
        assert t[k]==-back[k]
    if min(i,j)>0:
        equal(t['frequency'],D((i-j)*(r+s))/2)
        equal(t['rate'],D((r-s)*(i+j))/2)
        equal(t['adj'],-back['adj'])
        equal(t['adjx'],-back['adjx'])
        equal(t['adj'],t['adjx'])
        equal(t['entry_net']-t['net'],1)
        equal(t['r1'],D(r)*170000/c.UNIT)
    else:
        for k in ['frequency','rate','adj','adjx']:
            assert t[k] is None
        assert (t['r1'] is None)==(i==0)
        assert (t['r0'] is None)==(j==0)


def test_same_frequency_equal_load_different_cost():
    x,y=case(20,1,9),case(20,3,9)
    t=c.contrast(x,y,equal)
    assert t['frequency']==0 and t['rate']==-40
    equal(t['adj'],-40)
    x['exp']=0
    assert c.contrast(x,y,equal)['adj'] is None
    x['fee']=0
    with pytest.raises(AssertionError):
        c.contrast(x,y,equal)


def test_chunk_guard():
    value=(json.dumps(dict(columns=['one','two'],rows=2))+'\n[[1,2],[3,4]]\n').encode()
    spec=dict(sha=a.sha(value),rows=2,bytes=len(value))
    assert a.decode(value,spec)==[dict(one=1,two=2),dict(one=3,two=4)]
    for wrong in [dict(rows=3),dict(bytes=333),dict(sha='0'*64)]:
        with pytest.raises(AssertionError):
            a.decode(value,dict(spec,**wrong))
    extra=value.replace(b'two',b'one')
    with pytest.raises(AssertionError):
        a.decode(extra,dict(spec,sha=a.sha(extra)))


def test_frontier():
    def pt(k,x,y):
        return dict(name=k,sh=1,annual=2,dd=x,days=y)
    values=[pt('a',1,2),pt('b',2,1),pt('c',1,2),pt('d',1,1)]
    assert c.front(values)==[['a','c'],['b']]
    x,y=values[:2]
    base=dict(book='a',family='f',superior='b',dominated=1,x=D(0))
    assert c.key_equal([base])==c.key_equal([dict(base,book='b',family='x',superior='',dominated=0,x=0)])
    assert c.key_equal([x])!=c.key_equal([y])


def synthetic(n):
    from datetime import date
    out={k:[] for k in a.KEYS}
    for k in c.names(n):
        score=dict(book=k,trades=0,sh=D(0),annual=0,dd=0,days=0)
        score.update({'target_'+f:int(score[f]>=bound) for f,bound in c.TARGET.items()})
        score.update({'gate_'+f:0 for f in ('sh','positive','dd','measure','w5')})
        out['scores'].append(score)
        for part in ('R1','R2'):
            out['clock'].append(dict(book=k,part=part,net=0,x=0,fee=0,**dict.fromkeys(c.BY_ENTRY,0)))
        def append(group,label,count):
            fields=dict.fromkeys(c.RAW+c.COUNTS,0)
            fields.update(dates=count,observations=17*count)
            out['slices'].append(dict(book=k,group=group,label=label,**fields))
        for p,m in c.DATES.items():
            append('total' if p=='R' else 'part',p,m)
        for j in range(17):
            append('t',str(j),1765)
        for year in range(2015,2022):
            append('year',str(year),1)
            for m in range(1,13):
                append('month',date(year,m,1).isoformat()[:7],1)
            for i in range(4):
                append('quarter',str(year)+'Q'+str(i+1),1)
    return out


@pytest.mark.parametrize('n',[4,5,6])
def test_names_and_empty(n):
    t=synthetic(n)
    items=c.aggregate(n,t,equal)
    assert len(items)==26
    rows=list(c.compare(n,items,equal))
    assert len(rows)==54+18*(n==5)
    assert c.overview(list(items.values()))['distinct']==1
    assert all(r.get('adj') is None for r in rows)
    for key in ('scores','clock','slices'):
        bad=deepcopy(t)
        bad[key].append(t[key][0])
        with pytest.raises(AssertionError):
            c.aggregate(n,bad,equal)
    t['clock'][1]['entry_net']=1
    with pytest.raises(AssertionError):
        c.aggregate(n,t,equal)


def test_repeat_after_first():
    rows={k:dict(parts={p:case(10,1,8) for p in c.DATES}) for k in c.names(5)}
    for k in ('A','E_A'):
        rows[k]['parts']['R']=case(12,1,9)
    for k in ('MA','E_MA'):
        rows[k]['parts']['R']=case(15,1,10)
    r=next(r for r in c.compare(5,rows,equal)
           if r['part']=='R' and r['role']=='again' and r['source']=='A−N')
    assert (r['n1'],r['n0'],r['frequency'],r['rate'])==(2,5,-3,0)
    assert r['e1']==1 and r['e0']==2
