import numpy as np
from models_v2.gl3v.gibrid import queue730, supplement730


def test_primary_set():
    y=np.ones((3,17))
    pred={k:y*i for i,k in enumerate(['XP',*queue730.MODELS],1)}
    old=list(queue730.split(y,pred))
    assert [r['signal'] for r in old]==['U','AR','AL']
    result=supplement730.primary(y,pred)
    assert [r['signal'] for r in result]==['AR','TR','MR']
    for row in result:
        ratio=1./pred[row['signal']]
        np.testing.assert_allclose(row['gain'],np.mean(np.log(ratio)-ratio+1.))
    assert result[0]==old[1]
