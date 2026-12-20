from unittest.mock import patch
import pytest
import numpy as np
import stage327b as new
import retry327
from test_s3_bank7 import synthetic,toy
from flow7 import admit7 as a
import test_observed as fixture


def test_registry():
    with new.context():
        retry327.check()
        assert a.count(327)==760
        original=a.manifest(327,'01')
        replay=a.manifest(327,'02')
        assert 'gelss' not in original and replay['gelss']==new.CODE
        assert original['previews']==replay['previews'] and len(replay['previews'])==71
        assert all(a.method(n,'01')['gelss']==new.CODE for n in (328,329))


@pytest.mark.parametrize('absent',['01','02'])
def test_incomplete(tmp_path,absent):
    for path in a.HERE.glob('views*.json'):
        if path.name!='views327_'+absent+'.json':
            (tmp_path/path.name).write_bytes(path.read_bytes())
    with patch.object(a,'HERE',tmp_path),new.context():
        assert a.count(327)==689
        with pytest.raises(AssertionError):
            retry327.check()


def test_exclusive_solver():
    train,test,_=fixture.panel()
    legacy=new.federal7.stable_observed.predict
    with new.context(), patch.object(np.linalg,'lstsq',side_effect=AssertionError), \
         patch.object(new.solver,'lstsq',wraps=new.solver.lstsq) as calls:
        new.federal7.predict(train,test,1.,True)
        assert len(calls.call_args_list)==2
        for call in calls.call_args_list:
            assert call.kwargs['lapack_driver']=='gelss' and call.kwargs['cond']==2.**-26
        with patch.object(new.solver,'lstsq',side_effect=np.linalg.LinAlgError('SVD')):
            with pytest.raises(np.linalg.LinAlgError):
                new.federal7.predict(train,test,1.,True)
    assert new.federal7.stable_observed.predict is legacy


def test_mask_boundary(tmp_path):
    d,dates,rights=toy()
    with new.context(),pytest.raises(AssertionError):
        new.balances7.before(327,tmp_path,synthetic(dates),dates,d,rights)
    assert not (tmp_path/'normal.npz').exists()
    with new.context(),patch.object(retry327,'MASK',new.digest(tmp_path/'balance_masks.npz')):
        folder=tmp_path/'replay'
        folder.mkdir()
        r=new.balances7.before(327,folder,synthetic(dates),dates,d,rights)
        assert len(r['evidence']['screens'])==4
