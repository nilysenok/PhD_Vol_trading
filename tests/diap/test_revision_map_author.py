"""Generated fixtures only. No project data or numerical imports."""
import csv
import io
import json
from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
import revision_map_author as a
import revision_map_author_rows as r


def csv_bytes(*rows):
    f = io.StringIO(newline='')
    csv.writer(f).writerows(rows)
    return f.getvalue().encode()


def registry_row(n,s='S5',p='',extra='',**kwargs):
    row = dict(nomer=str(n),strategiya=s,nomer_v_kartochke='2',krug='1',hash='e'*16,
               povtor_stroki=p,opisanie=json.dumps(dict(strategiya=s,rezhim='proboj'))+extra,
               pustoj='0',dopushchen='')
    row.update(kwargs)
    return [row.get(k,'') for k in r.FIELDS]


def test_cross_strategy_and_changed():
    data = csv_bytes(r.FIELDS,registry_row(1),registry_row(2,'S1'),registry_row(3,'S6'),
                     registry_row(4,p='1',extra=' '),registry_row(5,p='1'))
    rows = r.registry(data,{'1/S5':[3,0],'1/S6':[1,1]},((3,1),(1,1)))
    assert list(rows)==['1','3','4','5']
    assert rows['3']['first']==3 and rows['4']['parent']==1
    assert rows['4']['changed'] is True and rows['5']['changed'] is False
    assert rows['1']['empty']==0 and rows['1']['legacy_admit'] is None
    assert rows['1']['class']=='BREAK' and rows['3']['record']==4


@pytest.mark.parametrize('bad',[dict(nomer='A2'),dict(nomer='1'),dict(povtor_stroki='3'),
                                dict(hash='A'*16),dict(pustoj='2'),dict(dopushchen='-1')])
def test_bad_row(bad):
    with pytest.raises(ValueError):
        r.registry(csv_bytes(r.FIELDS,registry_row(1),registry_row(2,p='1',**bad)),{},((2,1),(0,0)))


@pytest.mark.parametrize('bad',['[]','{','{"strategiya":"S5","tf":"H1","tf":"M10"}',
                                '{"strategiya":"S5","v":NaN}','{"strategiya":"S6","filtr_obem":0}'])
def test_invalid_json_and_precedence(bad):
    assert r.project(bad,'S5') is None


@pytest.mark.parametrize('op',[{},dict(strategiya='S6')])
def test_strategy(op):
    with pytest.raises(ValueError,match='STRATEGY'):
        r.project(json.dumps(op),'S5')


@pytest.mark.parametrize('value',[False,0,'',[],{},[{'secret':'never-output'}]])
def test_presence(value):
    op = dict(strategiya='S6',vtoroe=value,vybor=None,foreign={'text':'never-output'})
    assert r.project(json.dumps(op),'S6')=={'vtoroe':'PRESENT'}


@pytest.mark.parametrize('k,v',[('urovni',['R3','R3']),('tf','M1'),('top_n',True),
                               ('stop_pct',0),('razmer',-1),('vyhod_uroven',1),
                               ('okno_vhoda',['11:00','10:00']),('vhod_s','24:00'),
                               ('vhod_s','11:1１'),('cel_atr',True)])
def test_bad_ops(k,v):
    assert r.project(json.dumps({'strategiya':'S6',k:v}),'S6') is None


def test_ops():
    op = dict(urovni=['P','R3'],vhod_s='12:05',okno_vhoda=['11:00','18:00'],perenos=False,
              filtr_rynok='vyshe',top_n=17,tf='M10',podtverzhdenie=True)
    assert r.project(json.dumps(dict(op,strategiya='S5',stop_atr=2,razmer=1)),'S5')==dict(
        op,stop_atr=True,razmer='FULL')


def test_ranges():
    name = 'prosmotry_c124_review_S5.csv'
    row = ['irrelevant,\nfree text']*8
    payload = csv_bytes(r.HEADER,row,row,[],['bad'],['bad'],row)
    idx = {'csv':{name:['',5,0]},'malformed':{name:[[5,1],[6,1]]}}
    rec = r.log_entry(name,idx,payload)
    assert rec==dict(strategy='S5',round=124,status='OK',context='UNKNOWN',
                     ranges=[[2,3,'ROW'],[4,4,'BLANK'],[5,6,'BAD'],[7,7,'ROW']])
    idx['malformed'] = {}
    with pytest.raises(ValueError):
        r.log_entry(name,idx,payload)


@pytest.mark.parametrize('name',['../prosmotry_c4_S5.csv','prosmotry_c5_S7.csv','prosmotry_proverki.csv'])
def test_names(name):
    with pytest.raises(ValueError,match='NAME'):
        r.log_entry(name,{},None)


def summary():
    lines = []
    for n in r.ROUND:
        lines.extend([f'## C{n}. test','Центр test columns'])
        for s in (5,6):
            for m in (1,2,3):
                flag = '+' if (n,s,m) in ((117,5,3),(118,5,1)) else 'ШМ'
                lines.append(f'S{s}-{m} 1 1 1 1 1 {flag}')
        lines.append('Центр other')
    return '\n'.join(lines)


def test_centres_and_controls():
    cent = r.centres(summary())
    assert len(cent)==141 and cent['C118:S5-1']['later']=='NEIGHBOUR'
    assert cent['C109:S6-3']['technical']=='REJECTED'
    assert cent['C128:S6-1']['class']=='WAIT'
    assert cent['C125:S5-2']['economic']=='FAIL'
    g = r.gaps({}, {}, cent)
    assert g['C111']['status']=='STRUCTURAL'
    assert g['C1']['control']=='UNKNOWN' and g['C124']['control']=='REPORTED'
    with pytest.raises(ValueError):
        r.centres(summary().replace('S6-1','S6-2',1))


def test_integrity(tmp_path):
    p = Path('a')
    (tmp_path/p).write_bytes(b'changed')
    with pytest.raises(ValueError,match='SHA'):
        a.read(tmp_path,p,a.sha(b'expected'))
    (tmp_path/'b').symlink_to(tmp_path/p)
    with pytest.raises(OSError):
        a.read(tmp_path,Path('b'))


def fixture(root,monkeypatch):
    docs = root/a.D
    for d in (docs/'krugi',root/'scripts/diap',docs/'kartochki',docs/'cel',docs/'state'):
        d.mkdir(parents=True)
    for name in ('revision_map_author.py','revision_map_author_rows.py'):
        (docs/'krugi'/name).write_text('synthetic')
    card = ''
    for name in a.FIXED:
        folder = docs/'krugi' if name.endswith('.md') else root/'scripts/diap'
        data = summary().encode() if name=='retro_centres.md' else b'bound'
        (folder/name).write_bytes(data)
        card += f'{a.sha(data)} {name}\n'
    (docs/'kartochki/REVISION_MAP.md').write_text(card)
    monkeypatch.setattr(a,'CARD',a.sha(card.encode()))
    rows = []
    for s,total,n in [('S5',1034,213),('S6',888,203)]:
        first = len(rows)+1
        for i in range(total):
            h = format(i%n,'016x')
            rows.append(registry_row(len(rows)+1,s,str(first+i%n) if i>=n else '',hash=h))
    data = csv_bytes(r.FIELDS,*rows)
    (docs/'cel/reestr.csv').write_bytes(data)
    monkeypatch.setattr(a,'REG',a.sha(data))
    name = 'prosmotry_c25_S5.csv'
    payload = csv_bytes(r.HEADER,['secret']*8)
    (docs/'cel'/name).write_bytes(payload)
    logs = {name:[a.sha(payload),1,0],'prosmotry_c34_S6.csv':None}
    obj = dict(csv=logs,registry={'1/S5':[1034,0],'1/S6':[888,0]},malformed={},unreadable=[])
    for i,role in enumerate(a.INDEX):
        folder = docs/f'state/revision_index_{role}_02'
        folder.mkdir()
        data = json.dumps(obj,indent=i).encode()
        (folder/'index.json').write_bytes(data)
        monkeypatch.setitem(a.INDEX,role,a.sha(data))
    return docs


@pytest.mark.parametrize('broken',[True,False])
def test_generated_once(tmp_path,monkeypatch,broken):
    docs = fixture(tmp_path,monkeypatch)
    if broken:
        (docs/'cel/reestr.csv').write_bytes(b'never-output')
    assert a.run(tmp_path) is not broken
    out = docs/'state/revision_map_author_01'
    journal = (out/'journal.jsonl').read_text()
    assert 'never-output' not in journal
    lines = [json.loads(v) for v in journal.splitlines()]
    assert [v['status'] for v in lines]==['START','ERROR' if broken else 'SUCCESS']
    if not broken:
        result = (out/'map.json').read_bytes()
        assert a.sha(result)==lines[-1]['sha256'] and b'secret' not in result
        data = json.loads(result)
        assert data['logs']['prosmotry_c34_S6.csv']['status']=='HEADER'
        assert data['logs']['prosmotry_c25_S5.csv']['context']=='RETURN'
        assert len(data['registry'])==1922
    with pytest.raises(FileExistsError):
        a.run(tmp_path)
