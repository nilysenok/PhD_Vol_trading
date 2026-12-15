import numpy as np
from models_v2.gl3v.gibrid import coverage638 as study


def test_masks():
    raw = np.ones((50,17,51,2))
    raw[25,:,:,0] = 0.
    raw[25,:,13,0] = 1.
    raw[25,0,13,1] = 0.
    raw[:25,1,38,1] = 0.
    raw[25,2,13,0] = np.nan
    raw[25,2,0,0] = 1.
    axis = np.arange(50).astype('datetime64[D]')
    z = study.stages(axis,raw,axis[26:27])[0]
    np.testing.assert_array_equal(z[:4],[[1,1,1,0,0,0],[1,1,1,1,0,0],[1,1,0,0,0,0],[1,1,1,1,1,1]])
    raw[26:] = np.nan
    np.testing.assert_array_equal(z,study.stages(axis,raw,axis[26:27])[0])
    np.testing.assert_array_equal(z,study.stages(axis[:26],raw[:26],axis[26:27])[0])
    raw[:25,4:15,38,1] = 0.
    np.testing.assert_array_equal(study.stages(axis,raw,axis[26:27])[0,3],[1,1,1,1,1,0])
