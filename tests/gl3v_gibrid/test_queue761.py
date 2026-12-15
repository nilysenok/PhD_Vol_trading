import numpy as np
from models_v2.gl3v.gibrid import queue761 as r


def scenario():
    d=np.datetime64('2014-06-01')+np.arange(100)
    s=d[[65,80]]
    y=np.ones(100,dtype='i8')
    data=[(d,y.copy(),False) for _ in range(17)]
    for i,(_,a,_) in enumerate(data):
        a[79]=0 if i%2==0 else 3
    return data,s


def run(data,s,h):
    raw=np.stack([r.window(d,y,s,b) for d,y,b in data],axis=1)
    info=r.prepare(data,s,h,raw)
    return info,r.predict(info,np.zeros(raw.shape[:2],dtype=int),h)


def test_lag_and_cold():
    data,s=scenario()
    scale,c=r.weights(22)
    assert c[0]*44==scale and c[-1]*22*22*23==scale
    info,q=run(data,s,1)
    assert not q[0].any() and not info[0][0].any()
    assert info[0][1].all() and info[2][1,0]<0
    assert q[1,0,0,3]==0
    assert q[1,0,0,4]==r.even(r.UNIT,92)
    assert np.array_equal(q[...,2],q[...,4])
    assert np.array_equal(q[...,0,:],q[...,1,:])
    assert [r.even(i,2) for i in [-5,-3,-1,1,3,5]]==[-2,-2,0,0,2,2]


def test_groups():
    data,s=scenario()
    d,y,b=data[0]
    for i in [1,3,5,7,9]:
        data[i]=(d[:79],y[:79],b)
    info,p=run(data,s,5)
    assert not info[0][1,0] and p[1,0,0,3]==p[1,0,0,1]
    data,s=scenario()
    data[2],data[1]=data[1],data[2]
    first,_=run(data,s,5)
    data[2],data[1]=data[1],data[2]
    second,_=run(data,s,5)
    assert first[2][1,0]!=second[2][1,0]


def test_cut():
    data,s=scenario()
    for h in (1,5,22):
        _,out=run(data,s,h)
        for t,time in enumerate(s):
            for altered in [[(d[d<time],a[d<time],b) for d,a,b in data],
                            [(d,np.where(d>=time,5,a),b) for d,a,b in data]]:
                np.testing.assert_array_equal(run(altered,s[[t]],h)[1],out[[t]])


def test_cross():
    data,s=scenario()
    info,_=run(data,s,5)
    info[-1][1,0,:2]=[r.UNIT//4,-3*r.UNIT//4]
    pred=r.predict(info,np.zeros((2,17),dtype=int),5)
    assert pred[1,0,0,4]==0<pred[1,0,0,2]


def test_facts():
    d=r.BROKEN+np.arange(-80,10)
    y=np.ones(len(d),dtype=int)
    y[80]=3
    s=d[[80]]
    v=np.full((1,17),d[81])
    info=[(d,y,i==0) for i in range(17)]
    x=np.zeros_like(v,dtype=int)
    facts,n=r.realised(info,s,1,x,x,x==0,v)
    assert n==1 and facts[0,0,0]==0 and facts[0,1,0]==r.UNIT//16
    y[81]=100
    np.testing.assert_array_equal(facts,r.realised(info,s,1,x,x,x==0,v)[0])


def test_price():
    v=np.broadcast_to(np.array(['2015-03-01','2015-03-02'],dtype='datetime64[D]')[:,None],(2,17))
    facts=np.zeros((2,17),dtype=int)
    pred=np.zeros((2,17,5),dtype=int)
    pred[0,:,0]=r.UNIT
    rows,groups=[],[]
    r.parts(rows,groups,{},True,facts,v,pred,{'ticker':np.arange(17)})
    assert rows[1]['gain']==.5 and rows[1]['win']==1 and rows[0]['mse']==.5
    assert len(groups)==85
