from itertools import product
import pytest
from peer606.invariants import Compare
from peer606.sessions import (session_check, COUNTS, FIELDS, DISTINCT, required,
                              widths, sequence, AXES)
from peer606.universe import DAY, JOINT, PART


def sample():
    d={'execution':{},'state':{},'time':{}}
    def group(n):
        return dict(**{k:n for k in FIELDS},dates=min(100,n),symbols=1,
                    fill_dates=min(100,n),fill_names=1)
    for k in required():
        n=COUNTS[k[-1]]*17
        d['state'][(*k,'idle')]=group(n)
        d['time'][(*k,'same')]=group(n)
        for label,s in [('d1',100),('d2',n-100)]:
            d['execution'][(*k,'idle',label,'same')]=group(s)
    return d


def example():
    out={}
    for p,r in product((*DAY,*JOINT),PART):
        base=(COUNTS[r]*17,COUNTS[r],17)
        previous=base
        for stage in sequence(p):
            x=base if stage=='all' else (0,0,0) if stage in ('sold','prompt') else (20,5,4)
            row={f:v for f,v in zip(AXES,x)}
            for fmt,den in [('share',previous),('base',base)]:
                for v,f,n in zip(x,AXES,den):
                    row[fmt+'_'+f]=v/n if n else ''
            previous=x
            out[p,r,stage]=row
    return out


def test_repeated_dates():
    rows=sample()
    c=Compare()
    values=session_check(rows,c)
    assert len(values)==74 and sum(COUNTS.values())==1826
    assert values['E_CU/NIGHT/R1']['n']==17731 and values['Q/DAY/R2']['n']==13311
    assert sum(values['REF/NIGHT/'+p]['selected'] for p in PART)==31042
    assert len(widths(example(),c))==12


@pytest.mark.parametrize('bad',[*FIELDS,*DISTINCT,'time','state','key','session'])
def test_tamper(bad):
    rows=sample()
    k=('E_CU','DAY','R2')
    if bad in ('time','state'):
        rows[bad].clear()
    elif bad=='session':
        for d in rows.values():
            for key in list(d):
                if key[:3]==k:
                    del d[key]
    elif bad=='key':
        rows['execution'][(*k,'bad','d1','same')]=rows['execution'].pop((*k,'idle','d1','same'))
    else:
        rows['execution'][(*k,'idle','d1','same')][bad]+=1
    with pytest.raises(ValueError):
        session_check(rows,Compare())


@pytest.mark.parametrize('bad',['n','dates','papers','share_n','share_dates','base_n','label','dupe'])
def test_funnel_tamper(bad):
    data=example()
    key=('E_C','R2','prompt')
    if bad=='label':
        del data[key]
    elif bad=='dupe':
        data['REF','R2','all']=data[key]
    else:
        data[key][bad]=1
    with pytest.raises(ValueError):
        widths(data,Compare())


@pytest.mark.parametrize('name',['wait','paid_wait','gap','exit_gap'])
def test_signed_sum(name):
    data=sample()
    k=('E_C','NIGHT','R2')
    data['execution'][(*k,'idle','d1','same')][name]='-0.125'
    data['execution'][(*k,'idle','d2','same')][name]='0.0625'
    data['state'][(*k,'idle')][name]='-0.0625'
    data['time'][(*k,'same')][name]='-0.0625'
    session_check(data,Compare())
    data['time'][(*k,'same')][name]='0.0625'
    with pytest.raises(ValueError):
        session_check(data,Compare())


@pytest.mark.parametrize('name',['wait_n','paid_wait_n'])
def test_wait_count(name):
    data=sample()
    data['time']['E_C','NIGHT','R2','same'][name]='-0.0625'
    with pytest.raises(ValueError):
        session_check(data,Compare())
