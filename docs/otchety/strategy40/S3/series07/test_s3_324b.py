from datetime import date
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pytest
import stage324b as stage
import index7b as revised
import index7 as original
import retry324
import split_index7
from test_s3_clock7 import toy
from test_s3_index7 import source


def test_reproduce_and_correct():
    d,dates,rights=toy()
    dates[:12]=[date(2014,12,day) for day in range(20,32)]
    dates[12]=date(2015,1,5)
    calls=[]
    def empty(day):
        assert day>=date(2015,1,1)
        calls.append(day)
        return ()
    old=original.projection(empty,dates,1)[0]
    with pytest.raises(AssertionError):
        split_index7.inputs(d,rights,dates,old)
    assert not old[12].any()
    calls.clear()
    fixed=revised.projection(empty,dates,1)[0]
    assert calls==dates[12:-1]
    assert not np.delete(fixed,[6,7],axis=1).any()
    assert list(fixed[12,6:8])==[1,5]
    rows,*_=split_index7.inputs(d,rights,dates,fixed)
    assert rows[0].day==dates[12] and rows[0].x[-1]==0 and rows[0].z==(0,0)


def test_lag_and_original_equivalence():
    p=date(2015,1,5)
    events=stage.a.clock.events([source(p)])
    dates=[date(2014,12,30),p,date(2015,1,6),date(2015,1,8),date(2015,1,23)]
    for lag in (0,1):
        a,b=[m.projection(events,dates,lag)[0] for m in (original,revised)]
        np.testing.assert_array_equal(np.delete(a,[6,7],1),np.delete(b,[6,7],1))
        np.testing.assert_array_equal(a[lag+1:],b[lag+1:])
        assert list(b[:,0])==[0,0,1-lag,1,0]
        np.testing.assert_array_equal(b[:4],revised.projection(events,dates[:4],lag)[0])


def test_register():
    with stage.context():
        retry324.check()
        assert stage.a.count(324)==564
        old=Path.glob
        def omit(root,pattern):
            return (p for p in old(root,pattern) if p.name!='views324_02.json')
        with patch.object(Path,'glob',omit):
            with pytest.raises(AssertionError):
                retry324.check()
