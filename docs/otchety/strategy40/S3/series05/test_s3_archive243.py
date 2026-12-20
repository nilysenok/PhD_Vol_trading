import numpy as np
import pytest
import io
from unittest.mock import patch
from archive243 import VerifyIO,MARKERS


def arrays():
    return dict(state=np.zeros((18,17),bool),
                **{tag+'_'+key:np.zeros((18,17),bool)
                   for tag in ('main','entry','exit','both') for key in MARKERS})


def test_reject_missing():
    a=arrays()
    del a['both_denied']
    with patch.object(np,'savez_compressed') as put:
        with pytest.raises(AssertionError):
            VerifyIO().savez_compressed('A.npz',**a)
        put.assert_not_called()


def test_archive():
    for corrupt in (False,True):
        a=arrays()
        a['exit_rolled'][5,0]=True
        file=io.BytesIO()
        np.savez_compressed(file,**a)
        if corrupt:
            a['exit_rolled'][5,0]=False
        file.seek(0)
        with np.load(file) as saved, patch.object(np,'savez_compressed') as put, \
                patch.object(np,'load',return_value=saved):
            if corrupt:
                with pytest.raises(AssertionError):
                    VerifyIO().savez_compressed('C.npz',**a)
            else:
                VerifyIO().savez_compressed('C.npz',**a)
            put.assert_called_once()
