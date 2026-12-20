"""Small hand-built cases around changes before and after the fee."""
from fractions import Fraction as Q
from itertools import permutations
import pytest
import money_s507 as m


def front():
    books={k:dict(sh=float(i),annual=float(i%3),dd=float(i//3),days=58.) for i,k in enumerate(m.BOOKS[2:]+m.BOOKS[:2])}
    rows=[]
    for group in (m.DAY,["E_REF",*("E_"+p for p in m.DAY)]):
        for a,b in permutations(group,2):
            r=dict(a=a,b=b)
            for k in m.GOALS:
                q=Q(books[b][k])-Q(books[a][k])
                r["sign_"+k]=(q>0)-(q<0)
                r["author_"+k]=r["independent_"+k]=str(q)
            r["edge"]=all(books[b][k]>=books[a][k] for k in m.GOALS)
            rows.append(r)
    return rows,books


def test_graph():
    f,b=front()
    d=m.fronts(f,b)
    assert "REF118" not in d and len(d)==25
    assert "A" in d["Q"] and "B" in d["A"] and "A" not in d["B"]
    assert d["E_C2"]==set()


@pytest.mark.parametrize("key,value",[("sign_sh",-1),("sign_dd",1),("sign_days",True),("edge",False),
                                       ("author_dd","1/2"),("independent_sh","42"),("a","REF118")])
def test_bad_graph(key,value):
    f,b=front()
    f[0][key]=value
    with pytest.raises(ValueError):
        m.fronts(f,b)


def leg(x):
    return dict(n=x,accepted=x-1,wanted=x-2,strict=x-3,denied=1,reserve_denied=2,part="R1",book="E_REF")


def test_reserved():
    assert m.reserves([leg(9),leg(4)])["E_REF","R1"]==9


@pytest.mark.parametrize("key,value",[("wanted",5),("reserve_denied",9),("accepted",10),("n",True),("book","REF118")])
def test_bad_reserved(key,value):
    with pytest.raises(ValueError):
        m.reserves([{**leg(9),key:value}])


def paths():
    x=dict(gap=.01,pre_open=.02,hit=.03,next_bar=.04,last=.05,queue=.06,r_move=.02,from_r=.01,
           closing=.55,before=.21,holding=-.01,noon=.05,after_noon=-.06,net=0.)
    return (dict(n=5,**{k+"_n":5 for k in x},**{k+"_sum":v for k,v in x.items()}),
            dict(n=5,wait_minutes_n=5,wait_minutes_sum=50))


def test_legs():
    a,b=paths()
    m.paths([a],[b])
    a.update(holding_sum=None,holding_n=0,noon_sum=None,noon_n=0,after_noon_sum=None,after_noon_n=0)
    m.paths([a],[b])


@pytest.mark.parametrize("k,v",[("before_sum",.76),("holding_sum",.0),("queue_n",4),("net_n",0),
                                ("r_move_n",6),("r_move_sum",-.02),("after_noon_sum",None)])
def test_wrong_leg(k,v):
    a,b=paths()
    a[k]=v
    with pytest.raises((TypeError,ValueError)):
        m.paths([a],[b])


@pytest.mark.parametrize("attempts",[None,21030])
def test_pvalues(attempts):
    years={a:{i:1. for i in m.YEARS} for a in m.MAIN}
    z=[]
    more=[]
    for a in years:
        for n in (16,128):
            t=dict(book=a,masks=n,n=1,nmax=1,observed=1.,holm=3/n)
            z.append(dict(**t,attempts=attempts,guard=1. if attempts else None))
            more.append(dict(**t,raw=1/n,maxT=1/n,N=attempts,search=1. if attempts else None,
                             binary=19 if attempts else None))
    m.masks(z,more,years,dict(R1=4,R2=3),attempts)
    more[-1]["n"]+=1
    with pytest.raises(ValueError):
        m.masks(z,more,years,dict(R1=4,R2=3),attempts)


def test_body_id():
    a=dict(net=-.002,gn=.01,gi=.002,b=-.012,dv=.001,fee=.003,exp=.6,u=6.,rf=.0002,xs=-.0022)
    b={k:0. for k in a}
    m.amount(a)
    out=m.contrast({**a,"a":"Q","b":"AJ","gross":.001},a,b)
    assert out==pytest.approx(-.012)


def example():
    out=[]
    moves={}
    # More money after fees while gross decreases. This is feasible because two buys are skipped.
    for a,b in m.pairings()[1]:
        for part in m.PERIODS:
            k=2 if part=="R" else 1
            g=-.001*k
            s=.002*k
            moves[a,b,part]=dict(net=.001*k/17,entry_net=.001*k/17,gross=g/17,fee=-s/17)
            for axis in m.AXES:
                r=dict(a=a,b=b,axis=axis,part=part,delta=.001*k,gross=g,saved=s,ratio=2.,frequency=.003*k,
                       quality=-.002*k,same_net=0.,same_x=0.)
                for prefix,n in (("left_",2),("right_",4)):
                    gross=(.001 if n==2 else .002)*k
                    net=gross-.001*n*k
                    side=dict(n=n*k,nominal=n*k*float(m.WEIGHT),gross=gross,gap=gross,body=0.,payout=0.,
                              fee=.001*n*k,net=net,rf=.0002*k*n,x=net-.0002*k*n,
                              strict_net=net,strict_rf=0.,strict_x=net,load=.5*k*n)
                    r.update({prefix+key:v for key,v in side.items()})
                out.append(r)
    return out,moves


def test_exchange():
    out,changes=example()
    data=m.exchange(out,changes)
    assert len(data)==246 and all(r["ratio"]>1 for r in data.values())


@pytest.mark.parametrize("k,v",[("gross",0.),("saved",0.),("ratio",1.),("frequency",0.),("quality",None),
                                ("same_net",1.),("same_x",.001),("axis","unexpected"),("left_x",1.)])
def test_bad_exchange(k,v):
    out,changes=example()
    out[-1][k]=v
    with pytest.raises((ValueError,TypeError)):
        m.exchange(out,changes)
