from datetime import date,timedelta
from decimal import Decimal
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import numpy as np
import pytest
import flow7
import admit7 as a
import predictions7 as p
import screen7
from test_s3_310 import uniform


def test_before_and_after():
    with tempfile.TemporaryDirectory(dir=flow7.s.ROOT) as folder:
        root=Path(folder)
        path=root/'310'/'01'
        path.mkdir(parents=True)
        register=a.record(310,'01')
        meta=a.manifest(310,'01')
        first=dict(number=310,attempt='01',event='START',files={register.name:flow7.digest(register)},external=meta)
        invoke=a.Permit(310,'01',path,first)
        with patch.object(flow7.s,'ROOT',root),patch.object(a.clock,'load',side_effect=AssertionError('forbidden')) as read:
            with pytest.raises(AssertionError):
                invoke.use(lambda view: None)
            assert not read.called
            with patch.object(a,'CURRENT',invoke):
                with pytest.raises(AssertionError):
                    invoke.gate(meta['spec'])
                journal=path/'journal.jsonl'
                journal.write_text(json.dumps(first)+'\n')
                with pytest.raises(AssertionError):
                    invoke.gate(meta['spec'])
                assert not read.called
                def stub(family,gate):
                    assert family=='usd' and gate(meta['spec']) is True
                    with pytest.raises(AssertionError):
                        gate({})
                    assert gate(meta['spec']) is True
                    return lambda d: 1
                read.side_effect=stub
                access=invoke.use(lambda view:view)
                assert invoke.started is False
                with pytest.raises(AssertionError):
                    access(None)
                journal.write_text(json.dumps(first)+'\n{"event":"COMPLETE"}\n')
                with pytest.raises(AssertionError):
                    invoke.use(lambda view:None)
                assert read.call_count==1 and not invoke.started


def test_dates():
    start=date(2015,1,1)
    dates=[start+timedelta(days=i) for i in range(-1,15)]
    def emit(last):
        return a.clock.levels([(start+timedelta(days=i),Decimal(x))
                  for i,x in [(0,10),(1,11),(3,11),(7,8),(13,last)]])
    x,c=screen7.projection(emit(7),dates)
    assert c['pair']==3 and c['triple']==2 and c['old']==1
    assert x[2,0]==0 and x[3,1]==1 and x[4,0]==0 and x[5,0]==1 and x[5,1]==0
    assert x[9,1]==-1
    np.testing.assert_array_equal(x[:10],screen7.projection(emit(99),dates[:10])[0])


def toy():
    d=uniform()
    dates=[date(2015,1,1)+timedelta(days=i) for i in range(len(d['row']))]
    rights=np.zeros_like(d['k'])
    rights[:,:3]=True
    d['hour_o'][12,2,0]=np.nan
    d['hour_o'][13,8,0]=np.nan
    d['hour_o'][12,8,1]=102
    d['fx'][::3,2]=.02
    d['fx'][12]=0
    return d,dates,rights


def test_panel():
    d,dates,rights=toy()
    rows,stats,missing,prior=screen7.panel(d,rights,dates,d['fx'])
    assert len(missing)==1 and stats['missed']==1 and missing[0][0]==str(dates[13])
    assert rows[0].gross==0 and rows[0].fill is None and rows[1].gross>1.9
    assert all(r.known.hour==19 and r.x_at<r.order for r in rows)
    assert not any(rows[0].z)
    first=p.forecasts(rows)
    assert first
    d['hour_o'][-2:,8,:]=160
    again,_,_,_=screen7.panel(d,rights,dates,d['fx'])
    y=p.forecasts(again)
    assert [(r.day,z['X'].forecast) for r,z in first]==[(r.day,z['X'].forecast) for r,z in y]
    with tempfile.TemporaryDirectory(dir=flow7.s.ROOT) as folder:
        summary=p.measure(rows,Path(folder)/'probe.npz',prior)
        assert len(summary['total'])==6


def test_manifest():
    assert a.method(310,'01')==a.manifest(310,'01') and a.count(310)>=49


def test_malformed():
    d,dates,rights=toy()
    d['fx'][12,2]=1.
    with pytest.raises(AssertionError):
        screen7.panel(d,rights,dates,d['fx'])


def test_review():
    import review7
    d,dates,rights=toy()
    rows,_,_,prior=screen7.panel(d,rights,dates,d['fx'])
    with tempfile.TemporaryDirectory(dir=flow7.s.ROOT) as folder:
        path=Path(folder)/'probe.npz'
        summary=p.measure(rows,path,prior)
        with np.load(path,allow_pickle=False) as z:
            table,passed=review7.diagnostic(z,summary)
            assert not passed and len(table)==6
