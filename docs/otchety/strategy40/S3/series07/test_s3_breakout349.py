from breakout349 import compare,episode_frame,months,spans,split,np


def test_separate():
    assert spans([(3,8),(2,3),(7,8),(4,6),(9,17)])==(4,2)
    assert spans([(0,2),(2,3)])==(1,1)


def example():
    state=np.zeros((90,17),bool)
    state[:5,0]=state[8:25,0]=state[46:77,1]=True
    trades=np.array([[0,2,6,-3,False],[0,9,13,2,False],[0,17,26,-4,False],[1,48,90,4,True]])
    return episode_frame(dict(state=state,trades=trades,months=np.full(10,588)),
                         {(0,1):(2,-3,4,5),(0,2):(9,-2,13,17),(1,1):(48,4,42,31)})


def test_lost():
    h=example()
    r=split(h)[0]
    assert (r['n'],r['first_loss'],r['full_loss'],r['lost'],r['first_edges'])==(3,1,2,1,1)
    x=h.iloc[1:].copy()
    x.iloc[0,x.columns.get_loc('start')]+=2
    x.iloc[0,x.columns.get_loc('chain')]+=1
    r=compare(x,h)[0]
    assert r['late']==1 and r['missed']==1 and r['avoid']==1 and r['total']==4


def test_zeros():
    z=months(dict(affected=[True,False,True]*12,series=[-3,1,4]*12))
    assert z['total']==12 and z['top3']==12 and z['zero']==12
