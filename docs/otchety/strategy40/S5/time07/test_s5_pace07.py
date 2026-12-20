"""One chronological log split only for the per-file line limit."""
from datetime import datetime,timedelta
from pathlib import Path
import csv
import pytest
import pace5 as p


def event(seconds,task='draft',kind='DOC',action='START'):
    stamp=datetime(2026,12,20,tzinfo=p.MSK)+timedelta(seconds=seconds)
    return ['07',kind,task,action,stamp.isoformat(timespec='milliseconds')]


def save(index,rows,header=p.HEADER):
    with p.segment('07',index).open('x',newline='') as out:
        w=csv.writer(out,lineterminator='\n')
        w.writerow(header)
        w.writerows(rows)


@pytest.fixture
def stub(tmp_path,monkeypatch):
    monkeypatch.setattr(p,'ROOT',tmp_path.resolve())
    monkeypatch.setattr(p,'CAP',2)


def test_seam(stub,capsys):
    rows=[event(0),event(2,'data','CALC'),event(3,'peer','WAIT'),event(4,action='END'),
          event(6,'data','CALC','END'),event(8,'peer','WAIT','END')]
    for i in range(3):
        save(i+1,rows[2*i:2*i+2])
    assert p.read('07')==rows
    p.report('07')
    text=capsys.readouterr().out
    assert 'work 6.0 wait_without_recorded_work 2.0' in text


def test_roll(stub):
    for i in range(2):
        p.add('07','CALC','run'+str(i),'START')
    path=p.location('07')
    raw=path.read_bytes()
    p.add('07','CALC','run1','END')
    p.add('07','CALC','run0','END')
    assert path.read_bytes()==raw and p.segment('07',2).name=='PACE07_2.csv'
    assert len(p.read('07'))==4 and not p.track(p.read('07'))[0]


@pytest.mark.parametrize('bad',['header','short','gap','duplicate','wrong','reversed','extra','unmatched','empty','overflow'])
def test_change(stub,bad):
    save(1,[event(1)] if bad=='short' else [event(1),event(2,action='END')])
    batch=[event(3)]
    if bad=='duplicate':
        batch=[event(1),event(2,action='END')]
    if bad=='wrong':
        batch[0][0]='06'
    if bad=='reversed':
        batch=[event(0)]
    if bad=='extra':
        batch[0].append('extra')
    if bad=='unmatched':
        batch=[event(3,action='END')]
    if bad=='empty':
        batch=[]
    if bad=='overflow':
        batch.extend([event(4,action='END'),event(5)])
    save(3 if bad=='gap' else 2,batch,['x'] if bad=='header' else p.HEADER)
    with pytest.raises(AssertionError):
        p.read('07')
