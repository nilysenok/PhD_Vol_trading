from decimal import Decimal as D
import pytest
from narrative07 import money as f

FIELDS=('gross','fee','net','rf','x')


def example():
    shared=[1,0,1,D('.5'),D('.5')]
    removed=[0,1,-1,D('.1'),D('-1.1')]
    one=[1,0,1,D('.2'),D('.8')]
    pieces=[dict(state=s,side=i,n=1,**dict(zip(FIELDS,x))) for i,s,x in
            [(1,'COMMON',one),(0,'COMMON',shared),(0,'LOST',removed)]]
    x={name+'_'+key:D(z) for name,v in [('left',one),('right',[a+b for a,b in zip(shared,removed)])]
       for key,z in zip(FIELDS,v)}
    return dict(x,axis='entry',left_n=1,right_n=2,gross=0,saved=1,delta=1,ratio_exact='1'),pieces


def test_margin():
    data=f.margin(*example())
    assert data[:2]==[1,1]
    assert data[-3:]==['100,000','1,764706','8,235294']


def test_zero():
    x,y=example()
    y=y[:-1]
    x.update(delta=0,ratio_exact=None,right_n=1,saved=0)
    for k in FIELDS:
        x['right_'+k]=D(y[-1][k])
    data=f.margin(x,y)
    assert data[-3]=='—' and data[7:12]==['—']*5


@pytest.mark.parametrize('bad',[dict(state='CHANGED'),dict(n=2),dict(state='ADDED'),dict(net=2)])
def test_bad_row(bad):
    x,y=example()
    y[0].update(bad)
    with pytest.raises(AssertionError):
        f.margin(x,y)


def test_days():
    x=dict(net=D('.5'),fee=D('.5'),gn=0,gi=1,b=0,dv=0,xs=0,exp=2,buy=1)
    y=dict(net=0,fee=0,gn=0,gi=0,b=0,dv=0,xs=0,exp=0,buy=0)
    assert f.annual(x,y)[-1]=='—'
    y.update(exp=1)
    assert f.annual(x,y)[-1]=='25,000000'


def target(a,p,years,live):
    goal=D('.018')*17*years
    n=years if live else 0
    return dict(book=a,part=p,axis='entry',buys=n,censored=0,rights=2*n,
                sold_candidates=n,held_net=0,net=0,fee=n,gross=n,rf=0,x=0,target=goal,
                night_gross=0,night_fee=0,pre_gap=n-goal,net_gap=-goal,upper_net=0,upper_gross=n)


@pytest.mark.parametrize('live',[False,True])
def test_capacity(live):
    t={'path':[],'targets':[]}
    for pre in ('','E_'):
        for name in 'ABC':
            for p,n in f.PARTS:
                t['targets'].append(target(pre+name,p,n,live))
                if live and p!='R':
                    t['path'].append(dict(book=pre+name,part=p,n=n,before_n=n,queue_n=n,net_n=n,
                                          before_sum=1,queue_sum=2,net_sum=0))
    assert len(f.capacity(t).splitlines())<65
    t['targets'][0]['pre_gap']+=1
    with pytest.raises(AssertionError):
        f.capacity(t)
