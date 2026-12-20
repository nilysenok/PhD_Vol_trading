"""Invented fixture, requiring the same archived structure and a partial scenario."""
import json
from itertools import product
from decimal import Decimal as D
import pytest
from peer607 import fixture507_read as f,paired607 as p


def receipt():
    raw=[dict(event='START',role='author',calls=0)]
    for tag in ('cash_01','oracle_01','matrix_01'):
        raw.extend([dict(event='SUBSET',label=tag),dict(event='BOUND')])
        raw.extend([dict(event='BEGIN'),dict(event='DONE')]*25)
        raw.extend([dict(event='CONFIRMED',files=51,label=tag),dict(event='AUDIT',label=tag)])
    fields={k:dict(bytes=3,sha=f.digest(b'xyz'),rows=1301) for k in f.ALL}
    fields['S']['rows']+=15
    raw.extend([dict(event='SEALED',label='matrix_01',files=fields),
                dict(event='PASS',calls=0,csv=13366016,parquet=10048742)])
    return raw


def encode(items):
    return b'\n'.join(json.dumps(x).encode() for x in items)


@pytest.mark.parametrize('i,k,v',[(0,'calls',1),(0,'role','other'),(-1,'parquet',1),
  (-1,'csv',1),(-1,'event','ERROR'),(-2,'label','cash_01'),(-2,'files',{}),(2,'event','SUBSET'),(54,'label','matrix_01'),(107,'label','cash_01')])
def test_bad_event(i,k,v):
    rows=receipt()
    assert len(f.manifest(encode(rows)))==51
    rows[i][k]=v
    with pytest.raises(AssertionError):
        f.manifest(encode(rows))


@pytest.mark.parametrize('key,value',[('sha','a'*63),('bytes',0),('rows',1300),('extra',1)])
def test_bad_ledger(key,value):
    rows=receipt()
    rows[-2]['files']['C'][key]=value
    with pytest.raises(AssertionError):
        f.manifest(encode(rows))


def example():
    return [dict(ticker=k,band='1',side=s,n=str(n),weight=str(m),
            **dict.fromkeys(p.g.FIELDS+p.g.MONEY,str(x)))
            for k,s,n,m,x in [('T','left',5,1,1),('T','right',1,1,4),
                              ('U','left',4,3,6),('U','right',3,3,8),('V','left',7,0,9)]]


def test_fractions():
    stats,counts,weights=p.g.reconstruct(example(),['T','U','V'])
    one=dict(buys='5',papers='1',dates='5',mass='1',net='1',move='1')
    two=dict(buys='4',papers='1',dates='4',mass='3',net='6',move='6')
    tags=dict(free=one,blocked=two,same_buy=one,no_buy=two)
    def good():
        p.mass_tags(tags,stats['left','weighted'],counts,weights,'left','weighted')
    good()
    tags.pop('same_buy')
    with pytest.raises(AssertionError):
        good()
    tags['same_buy']=dict(one,mass='1.2')
    with pytest.raises(AssertionError):
        good()
    tags['same_buy']=dict(one,move='1.1')
    with pytest.raises(AssertionError):
        good()


def case():
    fields=p.g.MONEY+p.g.FIELDS
    scales={k:'0' for k in fields}
    entry=dict(buys='1',papers='1',dates='1',mass='1',**scales)
    empty=dict(buys='0',papers='0',dates='0',mass='0',net='',move='')
    means={}
    distribution={}
    matched={}
    strat={}
    boundary={}
    support={}
    sensitivity={}
    names=set('ABCDEFGHIJKLMNOPQ')
    for key in p.PAIR:
        a,b,part=key
        match=dict(weight='1',**scales)
        for value in p.g.MONEY:
            for tag in ('D','m1','m2'):
                match[value+'_'+tag]='0'
            for q in [*names,*p.ACTIVE[part],'all']:
                n=int(q not in ('A',p.ACTIVE[part][0]))
                r=dict(weight=str(n),omission=q,axis=value,part=part,cells=str(n),stable='True' if n else '')
                for s in p.c.SIDES:
                    for m in p.c.USAGE:
                        r[s+'_'+m]=r['raw_'+s+'_'+m]=str(n)
                for k in p.c.KINDS:
                    for name in ('','_sign','_m1','_m2','_upper'):
                        r[k+name]='0' if n else ''
                    r[k+'_left']=r[k+'_right']=r[k+'_positive_mass']='0'
                sensitivity[(*key,q,value)]=r
        matched[key]=match
        for side in p.g.SIDES:
            strat[(*key,side,'A','1')]=dict(ticker='A',band='1',side=side,n='1',weight='1',**scales)
            support[(*key,'D_'+side)]=dict(keys='1',tickers='1',dates='1')
            for step in p.g.STAGES:
                loc=(*key,side,step)
                means[loc]=dict(entry)
                for field in p.g.FIELDS:
                    distribution[(*loc,field)]=dict(mean='0',q10='0',q50='0',q90='0')
                for first,last in p.TAGS:
                    boundary[(*loc,first)]=entry
                    boundary[(*loc,last)]=empty
    return dict(boundaries=boundary,strata=strat,matched=matched,means=means,
                sensitivity=sensitivity,distribution=distribution,support=support),names


def test_complete():
    report=p.evaluate(*case())
    assert len(report['examples'])==48
    assert report['counts']==dict(all=1032,empty=96,enough=0,disagree=0)


@pytest.mark.parametrize('table,bad',[
    ('matched',dict(weight='2')),('distribution',dict(q90='-1')),('sensitivity',dict(weight='19')),
    ('strata',dict(weight='99')),('support',dict(keys='11')),('means',dict(width='0.001'))])
def test_fault(table,bad):
    data,names=case()
    next(iter(data[table].values())).update(bad)
    with pytest.raises(AssertionError):
        p.evaluate(data,names)
