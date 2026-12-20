from reconcile242 import identify
import numpy as np


def tape():
    v = np.zeros((18,5),np.int8)
    return v,v.copy(),np.ones_like(v,bool),np.ones_like(v,bool)


def test_changes():
    x,y,a,k=tape()
    x[7,0]=x[8,1]=1
    k[8,0]=False
    a[9:,3]=False
    assert [r[0] for r in identify(x,y,a,k,2)]==['signal','rolled']


def test_same_open():
    x,y,a,k=tape()
    x[0,0]=x[1,0]=y[3,0]=1
    k[1,0]=True
    assert [r[0] for r in identify(x,y,a,k,1)]==['expired','filled']


def test_uncertain():
    x,y,a,k=tape()
    x[0,:]=y[2,:3]=1
    k[2,3]=False
    assert [r[0] for r in identify(x,y,a,k,1)][-2:]==['denied','unknown']
    y[2,4]=1
    y[2,1]=0
    assert identify(x,y,a,k,1)[1][0]=='expired'
