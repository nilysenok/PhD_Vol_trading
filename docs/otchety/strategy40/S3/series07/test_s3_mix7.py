import numpy as np
import mix7
from stage330 import a,context

DAYS=np.arange(np.datetime64('2017-01-30'),np.datetime64('2017-02-05'))


def make(net,cap=1,fee=.1):
    g=np.zeros((len(DAYS),17))
    g[:,0]=(np.array(net)+fee)*17
    c=np.zeros_like(g)
    c[:,0]=fee*17
    p=np.full_like(g,cap)
    pos=np.zeros((9*len(DAYS),17),bool)
    book=dict(main_G=g,main_C=c,main_P=p,main_fills=pos.astype(int),
            main_held=pos,rights=pos,fee=c.mean(1),gross=g.mean(1))
    return mix7.cells(book,np.ones(len(DAYS),bool))


def test_outcomes():
    u=make([-1,-1,-1,-1,-1,2],.5)
    v=make([-3,-3,-3,-3,2,-1],.25)
    x=make([-3,-1,0,1,1,1],.75)
    cash,cnt,loss=mix7.summary(('A','h1'),x,u,v,x,DAYS)
    assert loss[2:9]==[1,1,4,1,1,1,1]
    assert cash[3:7]==[60.,2.25,-700.,600.]
    assert cash[7:]==[650.,2,17]
    assert cnt[2:17]==[0]*15
    assert cnt[-2:]==[2,17]
    assert sum(loss[-2:])==cash[6]


def test_empty_and_duplicate():
    x=make([0]*6,0,0)
    a,b,c=mix7.summary(('C','h2'),x,x,x,x,DAYS)
    assert a[7]=='н/д' and a[8:]==[0,0]
    assert not any(b[2:]) and not any(c[2:])
    y=make([-1]*6)
    cash,cnt,loss=mix7.summary(('B','h2'),y,y,y,y,DAYS)
    assert cash[6]==cash[7]==0 and loss[4:6]==[6,6]


def test_changing_rights():
    y=make([1]*6)
    x=make([1]*6)
    y['pos'][3,2:,7]=True
    y['fills'][3,2,7]=1
    y['rule'][3,7]=True
    assert mix7.overlap(y,x)==(1,7,1)


def test_reservations():
    with context():
        assert a.count(338)==1104 and a.count(337)==1074
        for n in range(338,344):
            assert a.method(n,'01')['previews'][-3:]==['mix_DG','mix_EI','mix_FJ']

def test_price_only():
    x=make([1]*6)
    y=make([2]*6)
    cash,cnt,loss=mix7.summary(('A','h1'),x,y,y,x,DAYS)
    assert cash[-2:]==cnt[-2:]==[2,1]
    assert cash[6]==cash[7]==-600
