"""Isolated faults in mask, release and denominator accounting."""
from copy import deepcopy
from decimal import Decimal as D
import pytest
from audit06 import public as p,paths as x


def make(n):
    rows=[]
    ref=[]
    for k in ('A','B','C'):
        for count in (16,128):
            v=dict(book=k,masks=count,observed=D(0),n=1,nmax=2,holm=D(3)/count)
            guard=None if n is None else min(1,D(n)/count)
            rows.append(dict(v,raw=D(1)/count,maxT=D(2)/count,N=n,
                             search=guard,binary=None if n is None else (20*n-1).bit_length()))
            ref.append(dict(v,attempts=n,guard=guard))
    return dict(adjustment=rows,maxT=ref,scores=[{'n':2}])


@pytest.mark.parametrize('n',[20978,None])
def test_unmodified(n):
    t=make(n)
    before=p.fingerprint(t)
    old=x.legacy_view(t,n)
    x.prove_view(t,old)
    assert p.fingerprint(t)==before and old['scores'] is t['scores']
    assert all(v[k] is None for v in old['adjustment'] for k in x.TRIM)


@pytest.mark.parametrize('i',range(6))
@pytest.mark.parametrize('key,v',[('raw',1),('maxT',0),('N',20977),('search',D('.1')),
                 ('n',2),('nmax',0),('masks',64),('binary',18),('binary',20),('binary',19.0)])
def test_bad_before_copy(i,key,v):
    t=make(20978)
    t['adjustment'][i][key]=v
    with pytest.raises(AssertionError):
        x.legacy_view(t,20978)


@pytest.mark.parametrize('key',['guard','attempts','observed','n','nmax'])
def test_bad_source(key):
    t=make(20978)
    t['maxT'][-1][key]=3
    with pytest.raises(AssertionError):
        x.legacy_view(t,20978)


@pytest.mark.parametrize('bad',['remove','duplicate','caller','synthetic','source'])
def test_denominator_scope(bad):
    t=make(20978)
    n=20978
    if bad=='remove':
        t['adjustment'].pop()
    elif bad=='duplicate':
        t['maxT'][1]=t['maxT'][0]
    elif bad=='caller':
        n=20952
    elif bad=='synthetic':
        n=None
    else:
        t['adjustment'][1]['n']=t['maxT'][1]['n']=0
    with pytest.raises(AssertionError):
        x.legacy_view(t,n)


@pytest.mark.parametrize('bad',['row','one','source','field','trim','type'])
def test_copy_faults(bad):
    t=make(20978)
    view=x.legacy_view(t,20978)
    if bad=='row':
        view['adjustment'].pop()
    elif bad=='source':
        view['scores']=deepcopy(t['scores'])
    elif bad=='one':
        view['adjustment'][0]['observed']=D(1)
    elif bad=='trim':
        view['adjustment'][1]['N']=20978
    elif bad=='type':
        view['adjustment'][0]['raw']=float(view['adjustment'][0]['raw'])
    else:
        view['adjustment'][2].pop('nmax')
    with pytest.raises(AssertionError):
        x.prove_view(t,view)


def setup():
    scope=dict(round='S506',mode='R',trial='01',decision='GO',calls=0,method=p.METHOD,
               test=p.TEST,N=20978,grant='7'*64,count='8'*64,audit='9'*64)
    docs=[dict(role=r,strategy='S5',files=348,ids=list(range(26*i,26*(i+1))))
          for i,r in enumerate(('author','independent'))]
    return scope,dict(previous=p.COUNTER,event='PASS',current=dict(S5=9743,S6=11235),N=20978,
                      publications=docs)


@pytest.mark.parametrize('change',['role','repeat','counter','attempt','n','calls','old','test','number',None])
def test_counter(change):
    s,c=setup()
    if not change:
        assert p.approval(s,p.json.dumps(c))==20978
        return
    if change=='role':
        c['publications'][1]['role']='author'
    elif change=='repeat':
        c['publications'][1]['ids'][0]=0
    elif change=='counter':
        c['current']['S5']-=1
        c['current']['S6']+=1
    elif change=='attempt':
        s['trial']='02'
    elif change=='n':
        s['N']=20952
    elif change=='calls':
        s['calls']=False
    elif change=='test':
        s['test']='0'*64
    elif change=='number':
        c['N']=20978.
    else:
        c['previous']='8'*64
    with pytest.raises(AssertionError):
        p.approval(s,p.json.dumps(c))


def test_second_side_without_sale():
    item=dict(book='A',part='R1',kind='DAY',sale='RIGHT_EDGE',n=1,dates=1,tickers=1,
              net=D(1),fee=x.UNIT*x.COST/17)
    price=dict(book='A',part='R1',sale='RIGHT_EDGE',net_sum=17,holding_n=0,n=1,
               positive_n=1,positive_sum=1,early=0,before_sum=0,**{k+'_sum':0 for k in x.a.LEGS})
    t=dict(components=[item],path=[price],timing=[dict(hold_minutes_n=0)])
    def equal(left,right):
        assert left==right
    assert x.gap_paths(t,equal)['censored']==1
    item['fee']*=2
    with pytest.raises(AssertionError):
        x.gap_paths(t,equal)
