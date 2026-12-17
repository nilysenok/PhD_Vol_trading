"""Finite841 feature allowlist poison fixtures: reject before field decoding."""
from unittest.mock import patch
import argparse
import numpy as np
from models_v2.gl3v.gibrid import options_head_io841 as io


def check():
    base=dict(names=np.array(io.NAMES),tag=np.array('full'),block=np.array('2015Q1'),h=np.array(5))
    class Data:
        def __init__(self,fields):self.fields=fields;self.files=list(fields);self.decoded=[]
        def __enter__(self):return self
        def __exit__(self,*_):return False
        def __getitem__(self,key):self.decoded.append(key);return self.fields[key]
    for poison in ('Y','rho','beta','geometry_Y','civil_source_beta','train_source_Y','query_source_r'):
        data=Data(dict(base,**{poison:np.ones(2)}))
        with patch.object(io,'opaque',lambda _:'x'),patch.object(io.np,'load',lambda *a,**k:data):
            try:io.load('PURE.npz','x','full_2015Q1_5')
            except ValueError as exc:assert 'FIELD_NOT_ALLOWED' in str(exc)
            else:raise AssertionError(poison+' decoded')
        assert data.decoded==[]
    data=Data(dict(base,geometry_M=np.eye(15),train_source_ratio=np.array(['3/2'])))
    with patch.object(io,'opaque',lambda _:'x'),patch.object(io.np,'load',lambda *a,**k:data):
        good=io.load('PURE.npz','x','full_2015Q1_5')
    assert set(good)==set(data.fields)
    print('PASS 841 HEAD finite feature allowlist7 poison fields rejected before decode; readers 0')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check',action='store_true',required=True)
    parser.parse_args();check()
