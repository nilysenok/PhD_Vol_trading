"""Independent fake NPZ purpose/horizon checks; no historical payload opened."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
from models_v2.gl3v.gibrid import a1_native840 as N


def run():
    seen=[];records={f'full_2015Q1_{h}':dict(file=f'full_2015Q1_{h}.npz',sha256='a'*64) for h in N.H}
    class Fake:
        def __init__(self,path,wrong=False):self.h=int(Path(path).stem.rsplit('_',1)[1]);self.wrong=wrong
        def __enter__(self):return self
        def __exit__(self,*args):return None
        def __getitem__(self,key):
            seen.append(key)
            if key=='names':return np.array(N.NAMES)
            if key=='h':return np.array(99 if self.wrong else self.h)
            if key=='tag':return np.array('full')
            if key=='block':return np.array('2015Q1')
            if key=='s':return np.array(['2015-01-05','2015-01-06'],dtype='datetime64[D]')
            if key=='L_J':return np.full((2,17),{1:2.,5:3.,22:5.}[self.h])
            if key=='v':return np.full((2,17),np.datetime64('2015-02-01'))
            if key=='mask19':return np.ones((2,17),bool)
            raise AssertionError('forbidden array access: '+key)
    def load(path,allow_pickle):assert allow_pickle is False;return Fake(path)
    with patch.object(N,'opaque_hash',return_value='a'*64),patch.object(np,'load',load):
        rows=N.block(records,'full','2015Q1',False)
        assert set(seen)=={'names','h','tag','block','s','L_J'}
        assert [x['LJ'][0,0] for x in rows]==[2.,3.,5.]
        seen.clear();N.block(records,'full','2015Q1',True)
        assert set(seen)=={'names','h','tag','block','s','L_J','v','mask19'}
    seen.clear()
    with patch.object(N,'opaque_hash',return_value='bad'),patch.object(np,'load',side_effect=AssertionError('decode before hash')):
        try:N.block(records,'full','2015Q1',False)
        except ValueError as e:assert str(e)=='A1_NATIVE_CHANGED_AT_READ'
        else:raise AssertionError('changed native file admitted')
    with patch.object(N,'opaque_hash',return_value='a'*64),patch.object(np,'load',lambda path,allow_pickle:Fake(path,True)):
        try:N.block(records,'full','2015Q1',False)
        except ValueError as e:assert str(e)=='A1_NATIVE_NAME_H_JOIN'
        else:raise AssertionError('wrong h admitted')
    assert len(N.expected_keys())==54
    return dict(passed=True,cold_current_arrays_only=True,warm_metadata_v_mask19_only=True,
        no_Y_field_access=True,three_distinct_horizon_anchors=True,hash_before_decode=True,
        exact54_keys=True,actual_NPZ_reads=0)


if __name__=='__main__':print(run())
