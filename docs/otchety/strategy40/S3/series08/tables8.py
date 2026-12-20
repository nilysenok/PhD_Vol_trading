"""Report only from the signed development book in the selected plan."""
import sys
import json
from unittest.mock import patch
from flow8 import HERE
import read4,split4,liveproof4,capital4,size4,pair4

signed = read4.load
table = read4.table


def load(n,folder=HERE,fields=None):
    return signed(n,folder,fields)


def describe(n,refs='D,E,F'):
    with patch.object(read4,'load',load),patch.object(read4,'HERE',HERE):
        read4.describe(n,refs)


def run(code,n,*args):
    tools = dict(split=(split4,split4.split),liveproof=(liveproof4,liveproof4.audit),
                 size=(size4,size4.occupancy),pair=(pair4,pair4.show),capital=(capital4,capital4.audit))
    if code=='read':
        return describe(n,*args)
    module,fn = tools[code]
    with patch.object(module,'load',load),patch.object(module,'HERE',HERE,create=True):
        fn(n,*args)


if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]),*sys.argv[3:])
