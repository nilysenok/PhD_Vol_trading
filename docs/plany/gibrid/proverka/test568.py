from krug568 import *

def tests():
    guard()
    assert label([0,1],1)==(1,1)
    assert label([1,0],1)==(2,2)
    assert label([1,1],1)==(3,0)
    assert label([1,0,1,1,0,1],5)==(2,1)
    assert label([1,0,1,1,0,np.nan],5)==(-1,-1)
    d=pd.date_range('2015-01-15',periods=12)
    z=pd.DataFrame([(t,x,float(j)) for t,v in zip(['IRAO','B','C','D'],[[1]*12,[0]*12,[1]*12,[1,0]*6]) for x,j in zip(d,v)],columns=['ticker','date','jump'])
    states=axes(z)
    assert states['IRAO'][3][5]==-1 and states['IRAO'][3][6]==-1
    assert states['IRAO'][2][0]==2/3 and states['B'][2][5]==.5
    assert label(states['IRAO'][1][3:9],5)==(-1,-1)
    q=pd.DataFrame(dict(ticker=['IRAO'],date=[d[4]]))
    assert assign(states,q).b.iat[0]==assign(axes(z[z.date<d[4]]),q).b.iat[0]==2
    assert assign(axes(z.assign(jump=z.jump.where(z.date<d[4],0))),q).b.iat[0]==2
    two=axes(z[z.ticker.isin(['IRAO','B'])])
    assert (two['B'][3]==-1).all()
    pairs=pd.DataFrame(dict(ticker=['IRAO','B','B'],date=[d[0]]*3,tp=[d[5],d[4],d[5]],rv=[.2,0.,.1],h=[1]*3,B=[.2]*3))
    assert mature(pairs,d[5]).index.tolist()==[1] and mature(pairs,d[6]).index.tolist()==[1,2]
    frame=pd.DataFrame(dict(kind=[1,2,2]*10,exit_time=[1,1,2]*10,b=[0,1,2]*10,r=[1.]*30))
    empty=frame.iloc[:0]
    for h in H:
        out=params(frame,empty,h)
        for (b,k),(p,t,m,c,v) in out.items():
            assert p[0]>0
            np.testing.assert_allclose([m,c,v],1,rtol=0,atol=1e-14)
            if h==1 and k==22:assert m==c
        donor=frame.assign(r=2.)
        assert params(frame,donor,h)[0,5][4]>out[0,5][4]
        assert out[0,5][4]==1
    e=pd.DataFrame(dict(ticker=[TICKERS[0]]*30,date=pd.date_range('2015-04-01',periods=30),
        tp=pd.date_range('2015-04-02',periods=30),rv=1.,target_jump=0.,B=1.,h=1,kind=2,b=0,exit_time=2))
    n=group_fit(e,pd.Timestamp('2015-06-01'))
    assert n[1,TICKERS[0]][:3]==(1.,30,30)
    assert n[1,TICKERS[0]][3][0,5][4]==1 and not n[1,TICKERS[1]][3]
    assert not group_fit(e,pd.Timestamp('2015-04-23'))[1,TICKERS[0]][3]
    assert group_fit(e,pd.Timestamp('2015-04-24'))[1,TICKERS[0]][3]
    COEF.clear()
    print('K571 SHA PASS; exits, reciprocal entries, no S, unit scale, donor masks, discontinuity, prefix, causality and maturity PASS')

if __name__=='__main__':tests()
