"""Pure generated BG rows: exact counters, no market/teacher/source calls."""
from datetime import datetime,timedelta,timezone
from fractions import Fraction
from pathlib import Path
import sys
import copy
import json
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
import c113_models as AUTHOR
import c113_independent_models as OWN
ROLES=(AUTHOR,OWN)


def rows(strategy='S5',n=1071,year=2014):
    day=datetime(year,1,1);out=[]
    while len(out)<n:
        if day.weekday()<5:
            nextday=day+timedelta(days=1)
            while nextday.weekday()>=5:nextday+=timedelta(days=1)
            for i,ticker in enumerate(OWN.TICKERS):
                k=(day.toordinal()+i)%(41 if strategy=='S5' else 36)
                out.append(dict(ticker=ticker,start=day+timedelta(minutes=660+10*k),
                    end=nextday+timedelta(days=1),c=(0,0,0,0),z=0,Y=200000,W=1,A=2))
                if len(out)==n:break
        day+=timedelta(days=1)
    return out


@pytest.mark.parametrize('strategy',('S5','S6'))
@pytest.mark.parametrize('lam',(50,100,200))
@pytest.mark.parametrize('shift',(False,True))
def test_exact_fit_score_crossrole_and_json(strategy,lam,shift):
    data=rows(strategy)
    for i,row in enumerate(data):
        row.update(c=tuple((i>>j)&1 for j in range(4)),z=i%3==0 and 1 or 0,
            Y=(-1 if i%4==0 else 1)*(2**85+i),W=i%7,A=2**90+(i%3))
    frozen=copy.deepcopy(data);cutoff=datetime(2015,1,1)
    a=AUTHOR.fit(data,strategy,cutoff,lam,shift);b=OWN.fit(list(reversed(data)),strategy,cutoff,lam,shift)
    assert a==b and data==frozen and len(a['buckets'])==49
    restored=json.loads(json.dumps(a));assert restored==a
    for c in ((0,0,0,0),(1,1,0,0),(1,1,1,1)):
        for mechanism in (1,2,3):
            assert AUTHOR.score(a,c,mechanism)==OWN.score(restored,c,mechanism)
    assert any(abs(int(bucket['sum']))>2**63 for bucket in a['buckets'].values())


@pytest.mark.parametrize('role',ROLES)
def test_raw_minimum_and_empty_subgroups(role):
    cutoff=datetime(2015,1,1)
    for n in (0,1,999,1000):
        result=role.fit(rows(n=n),'S5',cutoff)
        assert result['status']==('VALID' if n>=1000 else 'COLD')
        if n<1000:assert result['buckets']=={} and role.score(result,(0,0,0,0),3)==(None,None,False)
        else:
            assert role.score(result,(0,0,0,0),1)==role.score(result,(0,0,0,0),3)
            assert role.score(result,(1,1,1,1),1)[0]==Fraction(200000)


@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('strategy,p',(('S5',Fraction(289,500)),('S6',Fraction(307,500))))
def test_strict_return_and_ratio_boundaries_zero_mass(role,strategy,p):
    data=rows(strategy,n=1000);cutoff=datetime(2015,1,1)
    for row in data:row.update(Y=150000,W=1,A=1)
    for m in (1,2,3):assert not role.score(role.fit(data,strategy,cutoff),(0,0,0,0),m)[2]
    for row in data:row.update(Y=150001,W=p.numerator,A=p.denominator)
    model=role.fit(data,strategy,cutoff)
    assert role.score(model,(0,0,0,0),2)==(Fraction(150001),p,False)
    for row in data:row.update(W=0,A=0)
    result=role.score(role.fit(data,strategy,cutoff),(0,0,0,0),2)
    assert result==(Fraction(150001),Fraction(0),False)


@pytest.mark.parametrize('role',ROLES)
def test_hypotheses_different_native_interaction(role):
    data=rows(n=1000);cutoff=datetime(2015,1,1)
    for i,row in enumerate(data):row.update(z=int(i<100),Y=-1000000 if i<100 else 400000,W=0,A=1)
    model=role.fit(data,'S5',cutoff)
    assert [role.score(model,(0,0,0,0),m)[2] for m in (1,2,3)]==[True,False,False]
    for i,row in enumerate(data):row.update(Y=1000000 if i<100 else 0)
    model=role.fit(data,'S5',cutoff)
    assert [role.score(model,(0,0,0,0),m)[2] for m in (1,2,3)]==[False,False,True]


@pytest.mark.parametrize('role',ROLES)
def test_mean_ratio_not_ratio_means_zero_A_retains_mass(role):
    data=rows(n=1000)
    for i,row in enumerate(data):row.update(W=1 if i<500 else 0,A=1 if i<500 else 9)
    model=role.fit(data,'S5',datetime(2015,1,1))
    assert role.score(model,(0,0,0,0),2)[1]==Fraction(1,2)
    assert Fraction(sum(r['W'] for r in data),sum(r['A'] for r in data))==Fraction(1,10)
    for row in data[500:]:row['A']=0
    model=role.fit(data,'S5',datetime(2015,1,1))
    assert role.score(model,(0,0,0,0),2)[1]==Fraction(1,2)


@pytest.mark.parametrize('role',ROLES)
def test_shift_changes_only_inputs_exact_direction(role):
    data=rows(n=1020)
    for i,row in enumerate(data):row.update(c=tuple((i>>j)&1 for j in range(4)),z=i%2,Y=i)
    expected=copy.deepcopy(data)
    for ticker in OWN.TICKERS:
        group=[r for r in data if r['ticker']==ticker]
        dest=[r for r in expected if r['ticker']==ticker]
        for i,row in enumerate(dest):row['c'],row['z']=group[(i+17)%len(group)]['c'],group[(i+17)%len(group)]['z']
    shifted=role.fit(data,'S5',datetime(2015,1,1),shift=True)
    manual=role.fit(expected,'S5',datetime(2015,1,1))
    assert shifted['buckets']==manual['buckets'] and shifted['selected']==manual['selected']


@pytest.mark.parametrize('role',ROLES)
def test_purge_future_first_and_cutoff_equality(role):
    data=rows(n=1);cutoff=datetime(2015,1,1)
    valid=role.fit(data,'S5',cutoff)
    poison=dict(start=datetime(2015,1,1),end=object())
    late=dict(start=data[0]['start'],end=cutoff,Y=object())
    assert role.fit(data+[poison,late],'S5',cutoff)==valid
    assert role.fit([dict(start=datetime(2013,1,1),end=object())]+data,'S5',cutoff)==valid
    before=dict(data[0],end=cutoff-timedelta(days=1))
    assert role.fit([before],'S5',cutoff)['N']==1


@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('field,value',(('ticker','OTHER'),('z',True),('z',2),('Y',1.),('Y',True),
    ('W',-1),('W',3),('A',0),('c',[0,0,0,0]),('c',(0,0,0,True)),('c',(0,0,0,2))))
def test_selected_bad_before_cold(role,field,value):
    data=rows(n=1);data[0][field]=value
    with pytest.raises(ValueError):role.fit(data,'S5',datetime(2015,1,1))


@pytest.mark.parametrize('role',ROLES)
def test_physical_clone_and_bad_slot(role):
    data=rows(n=1)
    with pytest.raises(ValueError):role.fit(data+copy.deepcopy(data),'S5',datetime(2015,1,1))
    data[0]['start']+=timedelta(minutes=10)
    with pytest.raises(ValueError):role.fit(data,'S5',datetime(2015,1,1))


@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('kind',('nextday_midnight','startday_end','not_midnight','aware','string'))
def test_invalid_end_shape_or_availability(role,kind):
    data=rows(n=1);row=data[0]
    if kind=='nextday_midnight':row['end']=row['end']-timedelta(days=1)
    elif kind=='startday_end':row['end']=row['start'].replace(hour=0,minute=0)
    elif kind=='not_midnight':row['end']+=timedelta(minutes=1)
    elif kind=='aware':row['end']=row['end'].replace(tzinfo=timezone.utc)
    else:row['end']=row['end'].isoformat()
    with pytest.raises(ValueError):role.fit(data,'S5',datetime(2015,1,1))


@pytest.mark.parametrize('role',ROLES)
def test_generic_2022_and_july_no_clock_state(role):
    data=rows(strategy='S6',n=1000,year=2021)
    assert role.fit(data,'S6',datetime(2022,1,1))['status']=='VALID'
    assert role.fit(data,'S6',datetime(2021,7,1))['status']=='VALID'
    for kwargs in (dict(strategy='bad'),dict(lam=1),dict(lam=True),dict(shift=1),dict(cutoff=datetime(2022,2,1))):
        opts=dict(strategy='S6',cutoff=datetime(2022,1,1));opts.update(kwargs)
        with pytest.raises(ValueError):role.fit(data,**opts)


def test_original_1071_distinct_90bit_A_stress_parity():
    from time import perf_counter
    data=rows(n=1071)
    for i,row in enumerate(data):
        row.update(c=tuple((i>>j)&1 for j in range(4)),z=int(i%3==0),
            Y=(-1 if i%4==0 else 1)*(2**85+i),W=i%7,A=2**90+i)
    results=[];timings=[]
    for role in ROLES:
        start=perf_counter();model=role.fit(data,'S5',datetime(2015,1,1))
        result=role.score(model,(0,0,0,0),2)
        timings.append(perf_counter()-start);results.append((model,result))
    assert results[0]==results[1]
    bits=results[0][1][1].denominator.bit_length()
    assert bits>1000
    print('C113_ORIGINAL_DISTINCT90BIT_STRESS',timings,'denominator_bits',bits,flush=True)
