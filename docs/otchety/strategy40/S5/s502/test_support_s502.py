"""Small balanced market, known before running rules. No file input, separate roles."""
from fractions import Fraction as Q

import numpy as np
import pandas as pd
import pytest

from candidate.path import clock
from candidate.support import Case,both
from conditional.schedule05 import Bar,address,prior
from r05_adapter import PAPERS
from s502 import author,peer
from s502.coverage import CONTROLS,compare,head_to_head
from s502.finance import check_path,compare_campaigns,_peer,WEIGHT
from s502.rights import execute
from s502.schema import DAY
from r05_adapter import bind

bind()
import c104_book


def artificial(day,mode):
    """Five potential buyers. Twelve peer stocks supply breadth without crossing their own high."""
    assert mode in ('A','B','C','ALL','JUMP','OUT')
    rows=[]
    for j in range(1,14):
        for i,p in enumerate(PAPERS):
            value=Q(100)
            if i<5 and j>=4:
                value=Q('101.2') if j<13 else Q(102 if mode=='ALL' else 100)
            if i>=5 and (j==3 and mode in ('C','ALL') or j==4 and mode!='OUT'):
                value=Q(99)
            rows.append(Bar(p,address(day,j),value,max(value,Q(101)),value,value,Q(1)))
    low={'B':'99','ALL':'99','JUMP':'100.1','OUT':'99'}.get(mode,'98')
    values=[Q(100),Q(100),Q('101.1') if mode!='OUT' else Q(100),
            Q('101.18') if mode in ('A','ALL') else Q('101.22')]
    return rows,{day:dict(enumerate(values,1)),prior(day):{1:Q(low),54:Q(101)}}


def generated(role,dates=20,papers=5):
    rows,signals=[],{}
    axis=[]
    scan=author.scan if role=='author' else peer.scan
    for start in ('2015-01-06','2019-01-08'):
        for i,d in enumerate(pd.date_range(start,periods=dates*6,freq='7D').date):
            mode=('A','B','C','ALL','JUMP','OUT')[i%6]
            frame,idx=artificial(d,mode)
            if papers<5:
                frame=[b if b.ticker not in PAPERS[papers:5] else
                       Bar(b.ticker,b.time,Q(100),Q(101),Q(100),Q(100),Q(1)) for b in frame]
            q=scan(frame,d,idx)
            for p in PAPERS:
                signals[d,p]=q[p]
            rows.extend(frame)
            axis.extend(address(d,j) for j in range(1,14))
    times=pd.DatetimeIndex(axis)
    stocks={}
    for p in PAPERS:
        values=np.array([float(b.close) for b in rows if b.ticker==p])
        stocks[p]=pd.DataFrame(dict(vremya=times,den=times.normalize(),open=values,close=values,
                                    div=0.,i_setki=np.arange(len(times)),zapret_div=False))
    market=dict(bumagi=PAPERS,setka=times,bary=stocks,
                stavka=pd.Series(0.,index=times.normalize().unique()))
    return signals,market


def books(role,n=20,k=5):
    signals,m=generated(role,n,k)
    empty={p:[] for p in PAPERS}
    opening=clock(m)
    result={}
    for name in DAY:
        binary,orders=execute(m,role,name,signals,empty,opening)
        check_path(m,binary,orders)
        if role=='author':
            tables=c104_book.assemble(m,{p:v*WEIGHT for p,v in binary.items()})
        else:
            tables=_peer(m,binary,WEIGHT)
        tables['requests']=orders
        result[name]=tables
    return signals,result


@pytest.fixture(scope='module')
def matrix():
    a,x=books('author')
    b,y=books('independent')
    assert a==b
    for name in DAY:
        pd.testing.assert_frame_equal(x[name]['requests'],y[name]['requests'],check_exact=True)
        compare_campaigns(x[name],y[name])
    return a,x,b,y


@pytest.mark.parametrize('idea',list(CONTROLS))
def test_supported(matrix,idea):
    a,x,b,y=matrix
    parent=CONTROLS[idea]
    result=compare(a,idea,x[idea],x[parent])
    assert result==compare(b,idea,y[idea],y[parent])
    for part in result.values():
        assert part['coverage']['status']=='SUPPORTED'
        assert min(r['dates'] for r in part['coverage']['matched'])>=20
        assert all(r['tickers']==5 for r in part['coverage']['matched'])
        if idea=='B':
            assert part['always_high']['status']=='SUPPORTED'
            assert part['always_high']['raw'][0]['n']==200
            assert part['coverage']['raw'][0]['n']==300
        if idea=='C':
            assert part['intersections']=={0:300,12:200}


@pytest.mark.parametrize('limit,expected',[(19,'INSUFFICIENT'),(20,'SUPPORTED')])
def test_distinct_days(limit,expected):
    chosen=[]
    for p in PAPERS[:5]:
        for d in pd.bdate_range('2018-06-05',periods=20+limit):
            chosen.append(Case(d.date().isoformat(),p,4,(1,4),d>=pd.Timestamp('2018-07-03'),1.))
    assert both(chosen)['status']==expected


def test_support_requires_intersection():
    values=[]
    for j,p in enumerate(PAPERS[:5]):
        for i,d in enumerate(pd.bdate_range('2018-01-05',periods=40)):
            values.append(Case(d.date().isoformat(),p,4,(1,int(i>=20 and j==4)),i>=20,0.))
    r=both(values)
    assert r['status']=='INSUFFICIENT' and r['matched'][0]['tickers']==4
    assert min(x['dates'] for x in r['raw'])==20


def test_missing_order_excluded(matrix):
    a,x,_,_=matrix
    u={k:v.copy() for k,v in x['BU'].items() if k in ('trades','requests')}
    r=u['requests']
    i=r.index[0]
    t=r.loc[i]
    u['trades']=u['trades'].loc[lambda b:~((b.ticker==t.ticker)&(b.vhod==t.entry))]
    r.loc[i,['entry','exit','result']]=[pd.NaT,pd.NaT,'EXPIRED']
    result=compare(a,'B',x['B'],u)
    assert result['R1']['flow']['CONTROL_EXPIRED']==1
    assert result['R1']['coverage']['raw'][0]['n']==299


@pytest.mark.parametrize('left,right',[('A','B'),('A','C'),('B','C')])
def test_pairwise_common_support(matrix,left,right):
    a,x,b,y=matrix
    data=head_to_head(a,x,left,right)
    assert data==head_to_head(b,y,left,right)
    for part in data.values():
        assert part['flow']['BOTH']==100
        assert part['flow']['LEFT']==part['flow']['RIGHT']==100
        assert part['coverage']['status']=='SUPPORTED'
        assert part['coverage']['matched']==[dict(n=100,dates=20,tickers=5)]*2


def test_blocked_before_reject_and_expiration(matrix):
    from s502.coverage import classify
    from candidate.agreement import positions
    a,x,_,_=matrix
    orders,occupied=positions(x['B'])
    controls,_=positions(x['BU'])
    source=x['BU']['requests'].iloc[0]
    key=(source.known.date(),source.ticker)
    before=source.known.to_pydatetime()
    span=[(before-pd.Timedelta(hours=1),before)]
    held={source.ticker:span}
    assert classify(key,a[key],'B',orders,controls,held)==('PRIOR_POSITION',None)


def test_different_occupancy_no_replacement_credit(matrix):
    a,x,_,_=matrix
    data=compare(a,'B',x['B'],x['BU'],combined=True)
    for summary in data.values():
        assert not summary['replacement']
        assert summary['changes']['gain']['n']==0
        assert summary['changes']['loss']['n']==300


def test_near_zero_joint_coverage(matrix):
    a,x,b,y=matrix
    for signals,books in [(a,x),(b,y)]:
        item=head_to_head(signals,books,'A','C')['R1']['coverage']
        assert item['ratio']==['-17','11523453319408765440']
        assert item['sign']==-1
        assert head_to_head(signals,books,'A','B')['R2']['coverage']['ratio']==['0','1']
