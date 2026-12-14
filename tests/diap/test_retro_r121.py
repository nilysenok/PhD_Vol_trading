"""Saved-only regression tests for journal linkage and R attribution."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
import retro_books as books
import retro_verify as verify
import retro_tables
from retro_pairs import compare


def test_archives():
    verify.check_pairs()
    data = verify.check_centres()
    assert {k for k,v in data.items() if all(v['passed'].values())}=={'C117:S5-3','C118:S5-1'}
    assert not any(v['passed']['measure'] or v['passed']['without_best5']
                   for k,v in data.items() if 'S6' in k)


def test_modes_only_use_completed_dates():
    times = pd.date_range('2015-01-01',periods=24)
    frame = pd.concat([pd.DataFrame(dict(ticker=t,vremya=times,close=np.arange(1.,25.)))
                       for t in range(17)],ignore_index=True)
    frame.loc[frame.vremya==times[21],'close'] = .01
    modes = books.regime(frame)
    assert modes.iloc[:21].eq('unknown').all()
    assert modes.iloc[21:].tolist()==['up','down','up']
    assert books.regime(frame[frame.ticker<8]).eq('unknown').all()


def test_per_ticker_drawdowns_do_not_share_dates():
    dates = pd.date_range('2015-01-01',periods=5)
    frame = pd.DataFrame(dict(X=[0,5,-2,4,0],Y=[0,0,-1,2,-3],Z=[0,0,-1,1,1]),index=dates)
    data = books.drawdowns(frame)
    assert data['X']['sync']==-2 and data['Y']['sync']==0
    assert data['Y']['dd']==-3 and data['Y']['other']==-3
    assert data['Z']['start']=='2015-01-01'


def test_fractional_transition_and_overnight():
    b = pd.DataFrame(dict(vremya=pd.to_datetime(['2015-01-02 18:00','2015-01-05 10:00','2015-01-05 10:10']),
        position=[.5,1.,0.],open=[10.,11.,12.],close=[10.,11.,12.],div=[0.,.01,0.]))
    out = books.decompose('T',b)
    assert out.gapnight.sum()==pytest.approx(.5*np.log(1.1))
    assert out.fee.sum()==pytest.approx(.001)
    assert out['div'].sum()==pytest.approx(.005*.87)
    assert out.gap.iloc[-1]==pytest.approx(np.log(12/11))
    assert out.hour.tolist()==[3,0,0]


def test_pairs_never_match_absent_days():
    a = pd.DataFrame(dict(a_first=[1,2],a_net=[-1,4],a_rest=[-1,0]),index=['X','Y'])
    b = pd.DataFrame(dict(b_first=[1,3],b_net=[4,5],b_rest=[4,0]),index=['Y','Z'])
    groups = compare(a,b)
    assert groups['later']['n']==1 and groups['common']['b_rest']==4
    assert groups['candidate']['a']==-1 and groups['control']['b']==5
    assert groups['same']['n']==0


def test_wrong_hash_and_missing_ids_rejected(tmp_path):
    p = tmp_path/'saved'
    p.write_bytes(b'changed')
    with pytest.raises(ValueError):
        books.input_frame(tmp_path,dict(path='saved',sha256='0'*64))
    with pytest.raises(AssertionError):
        verify.delta({'a':0},{'b':0})


def test_all_summary_rows_published():
    table = retro_tables.render().splitlines()
    rows = [r for r in table if r.startswith(('S5-','S6-'))]
    assert len(rows)==360 and max(map(len,rows))<=60
