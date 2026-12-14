"""Generated-only unit and journal probes."""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
import revision_early_check02 as mod

TRAP = 'unseen\nfield, "не выводить"'
B = ['6','004','S5','12abcdef01234567','-1.0','+0','0.001','-3e5','-1e-2','1','000','да',
     TRAP,'validaciya',TRAP]
C = ['R5-00','S6',TRAP,B[3],'0','-0.1','2E-3','0','1 / -2.0 / 3 / +0e-5','',TRAP]


def data(header,rows):
    stream = io.StringIO(newline='')
    writer = csv.writer(stream)
    writer.writerow(header)
    writer.writerows(rows)
    return stream.getvalue().encode()


def variants():
    tail = [[f'R5-{9+i}',s,*C[2:]] for i,s in enumerate(('S5','S6'))]
    return [[f'R5-{i:02d}','S6',*C[2:]] for i in range(7)]+tail


def test_projection():
    skipped = [TRAP]*len(B)
    skipped[13] = 'validaciya'
    records = mod.parse('B',data(mod.B,[[],skipped,B,[],['1',*B[1:]]]))
    assert set(records)=={'4','6'}
    assert records['4']==dict(zip(mod.B[:12],B[:12]))
    assert mod.parse('B',data(mod.B,[['07',*B[1:]]]))=={}
    records = mod.parse('C',data(mod.C,variants()))
    assert set(records['2'])==set(mod.C)-{'opisanie','luchshaya_bumaga'}
    assert records['2'][mod.C[8]]==['1','-2.0','3','+0e-5']
    assert records['2'][mod.C[9]] is None
    assert b'unseen' not in mod.encode(records)


@pytest.mark.parametrize('i,x',[(1,'-1'),(1,'４'),(3,'A'*16),(4,''),(5,'1.'),(6,'NaN'),
                                (7,'Inf'),(8,'5,0'),(9,' 1'),(10,'1'),(11,'нет'),(13,'x')])
def test_bad_b(i,x):
    r = list(B)
    r[i] = x
    with pytest.raises(mod.Invalid):
        mod.parse('B',data(mod.B,[r]))


def test_skip_after_mode():
    with pytest.raises(mod.Invalid,match='MODE'):
        mod.parse('B',data(mod.B,[['99',*B[1:13],'other',TRAP]]))
    with pytest.raises(mod.Invalid,match='DUP'):
        mod.parse('B',data(mod.B,[B,['6','4',*B[2:]]]))


@pytest.mark.parametrize('i,x',[(0,'R5-90'),(1,'S5'),(3,''),(4,'x'),(5,''),(6,'NaN'),(7,'1'),
                                (8,'1/2/3/4'),(8,'0 / 2 / 3 / x'),(9,'Inf')])
def test_bad_c(i,x):
    rows = variants()
    rows[0][i] = x
    with pytest.raises(mod.Invalid):
        mod.parse('C',data(mod.C,rows))


def test_cover():
    for rows in [variants()[:-1],variants()+[C],[C[:-1]]]:
        with pytest.raises(mod.Invalid):
            mod.parse('C',data(mod.C,rows))
    with pytest.raises(mod.Invalid):
        mod.parse('C',data(mod.C[::-1],variants()))


@pytest.fixture
def isolated(tmp_path,monkeypatch):
    (tmp_path/'state').mkdir()
    (tmp_path/'kartochki').mkdir()
    (tmp_path/'kartochki/REVISION_EARLY.md').write_bytes(b'fake')
    (tmp_path/'kartochki/REVISION_EARLY_02.md').write_bytes(b'fake02')
    monkeypatch.setattr(mod,'CARD02',mod.sha(b'fake02'))
    monkeypatch.setattr(mod,'BASE',tmp_path)
    monkeypatch.setattr(mod,'CARD',mod.sha(b'fake'))
    payload = {'B':data(mod.B,[B]),'C':data(mod.C,variants())}
    def git_id(buf):
        return hashlib.sha1(b'blob %d\0'%len(buf)+buf).hexdigest()
    monkeypatch.setattr(mod,'IDS',{k:git_id(v) for k,v in payload.items()})
    calls = []
    def load(k):
        calls.append(k)
        return payload[k]
    monkeypatch.setattr(mod,'load',load)
    return tmp_path/'state/revision_early_check_02',payload,calls


def test_success(isolated):
    out,payload,calls = isolated
    assert mod.run()==0
    assert calls==['B','C']
    actual = (out/'early.json').read_bytes()
    start,end = map(json.loads,(out/'journal.jsonl').read_text().splitlines())
    assert start['status']=='START' and start['sections']==calls
    assert end['status']=='SUCCESS' and end['sha256']==mod.sha(actual)
    assert end['card']==mod.sha(b'fake') and end['card02']==mod.sha(b'fake02')
    assert end['inputs']=={k:mod.sha(v) for k,v in payload.items()}
    assert b'unseen' not in actual
    with pytest.raises(FileExistsError):
        mod.run()
    assert calls==['B','C']


def test_bad_blob(isolated):
    out,payload,calls = isolated
    payload['B'] += TRAP.encode()
    assert mod.run()==1
    assert calls==['B'] and not (out/'early.json').exists()
    log = (out/'journal.jsonl').read_bytes()
    assert b'unseen' not in log and b'BLOB' in log


def test_bad_journal(isolated,monkeypatch):
    out,payload,calls = isolated
    def fail(_):
        raise OSError(TRAP)
    monkeypatch.setattr(mod.os,'fsync',fail)
    with pytest.raises(OSError):
        mod.run()
    assert not calls and not (out/'early.json').exists()


def test_stderr(isolated,monkeypatch,capsys):
    out,payload,calls = isolated
    def fail(k):
        raise ValueError(TRAP)
    monkeypatch.setattr(mod,'load',fail)
    assert mod.run()==1
    assert capsys.readouterr()==('','')
    assert b'unseen' not in (out/'journal.jsonl').read_bytes()


def test_invocation(monkeypatch):
    def intercept(command,**kw):
        assert command==['git','cat-file','blob',mod.IDS['C']]
        assert kw['env']['GIT_NO_LAZY_FETCH']==kw['env']['GIT_NO_REPLACE_OBJECTS']=='1'
        assert kw['cwd']==Path(__file__).resolve().parents[2]
        assert not kw['shell']
        return mod.subprocess.CompletedProcess(command,0,b'fake')
    monkeypatch.setattr(mod.subprocess,'run',intercept)
    assert mod.load('C')==b'fake'


def test_literal_tail():
    rows = variants()
    assert [row[:2] for row in rows[-2:]]==[['R5-9','S5'],['R5-10','S6']]
    rows[-2][0],rows[-1][0] = 'R5-10','R5-11'
    with pytest.raises(mod.Invalid,match='VARIANT'):
        mod.parse('C',data(mod.C,rows))


@pytest.mark.parametrize('bad',[['R5-09','S5'],['R5-9','S6'],['R5-10','S5']])
def test_bad_tail(bad):
    rows = variants()
    rows[-2][:2] = bad
    with pytest.raises(mod.Invalid,match='VARIANT'):
        mod.parse('C',data(mod.C,rows))


@pytest.mark.parametrize('suffix',['','_02'])
def test_bad_card(isolated,suffix):
    out,payload,calls = isolated
    (mod.BASE/f'kartochki/REVISION_EARLY{suffix}.md').write_bytes(b'damaged')
    assert mod.run()==1
    assert not calls and not (out/'early.json').exists()
    assert b'ERROR' in (out/'journal.jsonl').read_bytes()
