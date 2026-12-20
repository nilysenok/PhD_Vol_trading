import numpy as np
import pytest

from audit_queue359 import calendar, compare, deadline, loss_check, prior_indices


def orders():
    rows=np.zeros(2,dtype=[('day','i4'),('j','i2'),('q','i4'),('sell','i2'),('buy','i2'),
                          ('status','U12'),('known_at','i4'),('sold_at','i4'),('release','i4'),
                          ('previous_at','i4'),('prev_release','i4')])
    rows['day']=[1000,1010]
    rows['q']=1
    rows['sell']=[5*54+10,4*54+8]
    rows['buy']=10
    rows['sold_at']=54*rows['day']+rows['sell']
    rows['release']=[1005,1014]
    rows['known_at']=54*rows['day']+10
    rows['previous_at']=[-1,rows['sold_at'][0]]
    rows['prev_release']=[-1,1005]
    return rows


@pytest.mark.parametrize('status,ends',[
    ('no_budget',[4,8,0]),('sub_lot',[4,8,0]),('guard',[8,0,0]),('no_open',[8,8,0])])
def test_refusals(status,ends):
    row=dict(day=600,status=status,q=0)
    assert [deadline(359,k,row)-600 for k in 'ABCTUX']==ends+[8,8,4]
    assert [deadline(358,k,row)-600 for k in 'ABCTUVX']==[8]*6+[4]


def test_prior_never_borrows_a_sibling_or_same_day():
    days=np.array([1000,1001,1002,1010,1011])
    assert prior_indices(days,np.array([0,1,0,0,0]),orders()).tolist()==[-1,-1,0,0,1]


def fixture():
    x=np.zeros((1024,1),bool)
    days=np.array([1000,1005,1010,1020])
    x[days]=True
    entry=np.full(x.shape,10,dtype=int)
    saved={}
    for field,v,other in [('accepted',[1,0,1,0],0),('reason',[1,3,1,2],0),
                          ('last',[-1,1008,1005,1014],-1),
                          ('previous',[-1,1000,1000,1010],-1),
                          ('known_at',54*days+10,-1)]:
        a=np.full(x.shape,other,dtype=int)
        a[x]=v
        saved['A_'+field]=a
    return saved,x,entry


def test_same_instant_does_not_reveal_sale():
    mask,x,h=fixture()
    assert calendar(358,'A',orders(),mask,x,h,0)['blocked']==[0,2,1,1,0,0]
    mask['A_last'][1005]=1005
    with pytest.raises(ValueError,match='last'):
        calendar(358,'A',orders(),mask,x,h,0)


def test_after_observed_sale_date_is_still_reserved():
    mask,x,h=fixture()
    b=orders()
    b['sell'][0]-=1
    b['sold_at'][0]-=1
    b['previous_at'][1]-=1
    mask['A_last'][1005]=1005
    mask['A_reason'][1005]=4
    calendar(358,'A',b,mask,x,h,0)
    mask['A_accepted'][1005]=1
    with pytest.raises(ValueError,match='accepted'):
        calendar(358,'A',b,mask,x,h,0)


def test_largest_stock_after_removing_dates():
    money=np.array([[80,0],[80,0],[80,0],[0,20],[-5,4]])
    assert loss_check(money,np.arange(5)>3)==dict(days=[0,1,2],stock=1,cents=[0,-5])
    assert money.sum()==259


def test_prior_refusal_must_be_shared_for_direct_attribution():
    a=np.zeros(2,dtype=orders().dtype.descr+[('net','i8')])
    a['day']=[0,5]
    a['status']=['guard','carry']
    a['q'][1]=1
    a['net'][1]=210
    b=a[:1].copy()
    b['release']=8
    mask={k:np.zeros((10,1),int) for k in ('T_reason','T_previous','B_previous')}
    mask['T_reason'][5]=5
    report=dict(flow=[[0,0,0],[1,0,0]],amount=[[0,0,0],[2.1,0,0]])
    money=np.zeros((10,1),int)
    money[5]=210
    def result():
        return compare(a,b,mask,'B','T',np.arange(10)>4,money,report)['same_refusal']
    assert result()==[[0,0],[1,210]]
    b['status']='no_open'
    assert result()==[[0,0],[0,0]]
    report['amount'][1][0]=2.11
    with pytest.raises(ValueError,match='flow'):
        result()
