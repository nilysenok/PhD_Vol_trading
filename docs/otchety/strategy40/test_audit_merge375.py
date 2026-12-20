import numpy as np
import pytest
from audit_merge375 import schedules,normalized,overlaps,rivalry,verify_row

DT=[(key,'i2') for key in ('day','j','origin','trigger_day','release','buy','sell','q','net')]


def test_reserve_even_after_rejection():
    m=np.zeros((8,2),bool)
    l=m.copy()
    l[[0,4,5],0]=True
    m[[0,1,5],0]=True
    m[2,1]=True
    ix,dual=schedules(m,l)
    assert np.argwhere(dual).tolist()==[[0,0],[5,0]]
    assert ix['A'][:,0].tolist()==[2,0,0,0,0,2,0,0]
    assert ix['B'][:,0].tolist()==[1,0,0,0,0,1,0,0]
    assert ix['C'][2,1]==1 and ix['W'][4,0]==2


def test_contact_and_absolute_clock():
    u=np.array([(606,0,1,605,610,2,116,2,44),(610,1,1,609,614,2,62,2,5)],DT)
    w=np.array([(606,0,2,602,610,8,224,1,-1),(608,0,2,604,612,8,224,1,3),
                (609,1,2,605,613,8,62,1,6)],DT)
    late=np.arange(700)>608
    assert overlaps(w,u,late).tolist()==[[[1,3],[1,-1],[0,0]],[[0,0],[0,0],[1,6]]]


def test_choice():
    dual=np.array([[False],[True]])
    a=np.array([(0,0,1,-1,4,2,62,2,9),(1,0,2,-3,5,8,224,0,0)],DT)
    b=np.array([(0,0,1,-1,4,2,62,1,5),(1,0,1,0,5,2,62,2,8)],DT)
    v=rivalry(a,b,dual,np.array([False,True]))
    assert v['direct']==[0,8] and v['other']==[-4,0] and v['deferred']==[0,0]
    b['q'][0]=2
    with pytest.raises(ValueError,match='unchanged'):
        rivalry(a,b,dual,np.array([False,True]))


def test_order():
    row=np.array([(1,0,2,-3,5,9,224,1,-1)],DT)
    ix=np.array([[0],[2]])
    verify_row(row,ix,1)
    with pytest.raises(ValueError,match='clock'):
        verify_row(row,ix,0)
    row['release']=2
    with pytest.raises(ValueError,match='basis'):
        verify_row(row,ix,1)


def test_ratio():
    assert normalized([200,90],[100,80],2,1)==[0,-35]
    assert normalized([200,90],[100,80],1,2)==[150,50]
    with pytest.raises(ValueError):
        normalized([0,0],[0,0],1,0)
