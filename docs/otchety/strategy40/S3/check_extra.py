"""Parity of independent state machines on extended synthetic inputs."""
import importlib
import numpy as np
from states import expand


def compare(number,data):
    o,h,l,c,end = data[:5]
    k = (np.arange(len(c))%37)<15
    a,b = [importlib.import_module(prefix+str(number)).signals(*data)
           for prefix in ('rules','peer')]
    assert set(a)==set(b) and set('ABC')<=set(a)
    for name in a:
        for i,j in zip(a[name],b[name]):
            np.testing.assert_array_equal(i,j)
    direct,check = [expand(o,c,k,end,z,peer) for z,peer in ((a,False),(b,True))]
    for key in direct:
        np.testing.assert_array_equal(direct[key],check[key])
    assert len({direct[k].tobytes() for k in 'ABC'})==3
    return direct
