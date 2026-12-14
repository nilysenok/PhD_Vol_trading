"""Generated inputs only, no historical CSV, publication, or strategy files."""
import csv
import io
import json
from pathlib import Path
import sys

import pytest

HERE = Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'
sys.path.insert(0,str(HERE))
import revision_map_check as reader
import revision_map_check_fields as fields

TOKEN = 'MUST_STAY_HIDDEN'
D = reader.D
GOOD = dict(strategiya='S5',tf='H1',rezhim='otskok',portfel={TOKEN:TOKEN})
COUNTS = {'S5':(2,1),'S6':(1,1)}
LOG = 'prosmotry_c25_S5.csv'
BAD_HEADER = 'prosmotry_c025_x_S6.csv'
UNREADABLE = 'prosmotry_r39_author_S5.csv'


def encode(rows):
    f = io.StringIO(newline='')
    csv.writer(f).writerows(rows)
    return f.getvalue().encode()


def registry(parent='7',number='7'):
    def cells(strategy,no,slot,obj,repeat=''):
        row = dict(nomer=no,krug='25',nomer_v_kartochke=slot,strategiya=strategy,
                   hash='b'*16,opisanie=obj,povtor_stroki=repeat,pustoj='0',dopushchen='')
        return [row.get(k,TOKEN) for k in fields.HEADER]
    return encode([fields.HEADER,cells('S4',1,1,TOKEN),
                   cells('S5',number,2,json.dumps(GOOD)),cells('S6',9,1,json.dumps(dict(GOOD,strategiya='S6'))),
                   cells('S5',11,3,json.dumps(GOOD,indent=2),parent)])


def retro():
    return '\n'.join(f'## C{k}. X\n```text\nЦентр Ш Г М П Б Отказ\n'+'\n'.join(
        f'S{s}-{j} 1 1 1 1 1 '+('+' if j==3 or k==118 else 'ГМБ')
        for s in (5,6) for j in (1,2,3))+'\n```' for k in reader.ROUND)


def put(root,path,b):
    f = root/path
    f.parent.mkdir(parents=True,exist_ok=True)
    f.write_bytes(b)
    return reader.digest(b)


def fake(root,*,wrong=False,parent='7',number='7'):
    log = encode([fields.LOG_HEADER,[TOKEN]*8,[TOKEN+'\nX']*8,[],[TOKEN]*7,[],[TOKEN]*8])
    rec = put(root,D/'cel/reestr.csv',registry(parent,number))
    idx = dict(csv={LOG:[put(root,D/'cel'/LOG,log),4,0],BAD_HEADER:None,UNREADABLE:None},
               malformed={LOG:[[5,7]]},unreadable=[UNREADABLE],registry={'25/S5':[2,1],'25/S6':[1,1]})
    lines = []
    for i,path in enumerate(reader.INDICES):
        if i and wrong:
            idx['csv'][LOG][1] = 4.
        lines.append(put(root,path,json.dumps(idx,indent=i).encode()))
    for i in range(11):
        name = 'retro_centres.md' if i==0 else f'sample{i}.py'
        folder = D/'krugi' if i==0 else Path('scripts/diap')
        payload = retro().encode() if i==0 else TOKEN.encode()
        lines.append(put(root,folder/name,payload)+' '+name)
    card = put(root,D/'kartochki/REVISION_MAP.md','\n'.join(lines).encode())
    return card,rec,COUNTS


def test_generated(tmp_path,capsys):
    args = fake(tmp_path)
    assert reader.run(tmp_path,*args)
    where = tmp_path/reader.OUT
    payload = (where/'map.json').read_bytes()
    result = json.loads(payload)
    assert set(result)=={'registry','logs','centres','gaps','refs'}
    assert set(result['registry'])=={'7','9','11'}
    assert result['registry']['9']['first']==9
    assert result['registry']['11']==dict(record=5,krug=25,slot=3,strategy='S5',hash='b'*16,parent=7,first=7,
        changed=True,empty=0,legacy_admit=None,ops=dict(tf='H1',rezhim='otskok',portfel='PRESENT'),
        **{'class':'BOUNCE'})
    assert result['logs'][LOG]==dict(strategy='S5',round=25,context='RETURN',status='OK',
        ranges=[[2,3,'ROW'],[4,4,'BLANK'],[5,5,'BAD'],[6,6,'BLANK'],[7,7,'ROW']])
    assert result['logs'][BAD_HEADER]==dict(strategy='S6',round=25,context='UNKNOWN',status='HEADER',ranges=[])
    assert result['logs'][UNREADABLE]['status']=='UNREADABLE'
    assert result['logs'][UNREADABLE]['round'] is None
    assert BAD_HEADER not in result['refs'] and UNREADABLE not in result['refs']
    assert len(result['refs'])==13
    assert len(result['gaps'])==129
    assert result['gaps']['C25']==dict(registry=True,logs=True,control='UNKNOWN',centres=0,status='INDEX_ONLY')
    assert result['gaps']['C108']['status']=='STRUCTURAL'
    assert result['gaps']['C111']['status']=='STRUCTURAL'
    assert result['gaps']['C127']['status']=='UNKNOWN'
    assert result['gaps']['C128']['control']=='REPORTED'
    m = result['centres']
    assert len(m)==141 and m['C109:S6-1']['technical']=='REJECTED'
    assert m['C117:S5-3']['later']=='CORRELATION'
    assert m['C118:S5-1']['later']=='NEIGHBOUR'
    assert m['C100:S5-3']['later']==m['C100:S5-3']['technical']=='UNKNOWN'
    assert m['C100:S5-2']['failed']=='ГМБ'
    assert m['C124:S5-1']['economic']=='INCONCLUSIVE' and m['C124:S5-2']['economic']=='FAIL'
    assert m['C125:S5-2']['economic']=='FAIL' and m['C125:S6-2']['economic']=='INCONCLUSIVE'
    assert m['C126:S6-1']['failed']=='МПБ'
    assert m['C128:S6-1']=={'source':'c128_report.md','class':'WAIT','scope':'VARIANT','failed':'МБ',
        'economic':'INCONCLUSIVE','later':'BLOCKED','technical':'UNKNOWN'}
    journal = (where/'journal.jsonl').read_text()
    events = list(map(json.loads,journal.splitlines()))
    assert [z['status'] for z in events]==['START','SUCCESS']
    assert events[1]['sha256']==reader.digest(payload)
    assert TOKEN not in payload.decode()+journal+str(capsys.readouterr())
    with pytest.raises(FileExistsError):
        reader.run(tmp_path,*args)
    assert (where/'map.json').read_bytes()==payload


@pytest.mark.parametrize('bad',['sha','parent','number','index','link'])
def test_stop(tmp_path,bad,capsys):
    args = fake(tmp_path,wrong=bad=='index',parent='9' if bad=='parent' else '7',
                number='n7' if bad=='number' else '7')
    path = tmp_path/D/'cel'/LOG
    if bad=='sha':
        path.write_text(TOKEN)
    if bad=='link':
        alt = tmp_path/'foreign'
        path.rename(alt)
        path.symlink_to(alt)
    assert not reader.run(tmp_path,*args)
    where = tmp_path/reader.OUT
    journal = (where/'journal.jsonl').read_text()
    assert TOKEN not in journal+str(capsys.readouterr())
    assert [json.loads(r)['status'] for r in journal.splitlines()]==['START','ERROR']
    assert not (where/'map.json').exists()


@pytest.mark.parametrize('bad',['{','null','NaN','{"a":1,"a":2}','{"a": {"b":1,"b":2}}',
                               '{"strategiya":"S5","v":1e9999}','{"strategiya":"S6","top_n":false}'])
def test_malformed(bad):
    assert fields.project(bad,'S5') is None


@pytest.mark.parametrize('bad',[{},dict(strategiya='S6')])
def test_wrong_strategy(bad):
    with pytest.raises(fields.Rejected,match='strategy'):
        fields.project(json.dumps(bad),'S5')


@pytest.mark.parametrize('field,value',[
    ('tf','M11'),('perenos',0),('top_n',18),('top_n',True),('predel_nochi',1.0),('filtr_obem',0),
    ('cel_atr',False),('razmer',0),('razmer',1.1),('urovni',['P','P']),('urovni',[{}]),
    ('vhod_s','23:60'),('vhod_s','٠٠:١٠'),('vremya_vyhoda','24:00'),
    ('okno_vhoda',['11:00','11:00']),('okno_vhoda',['14:10','13:30'])])
def test_bad_ops(field,value):
    assert fields.project(json.dumps(dict(GOOD,**{field:value})),'S5') is None


@pytest.mark.parametrize('present',[False,0,'',[],{}])
def test_project(present):
    raw = dict(strategiya='S6',tf='M10',rezhim='proboj',razmer=.5,perenos=False,portfel=present,
               vybor=None,stop_pct=.2,urovni=['P','R1'],okno_vhoda=['00:00','23:59'],top_n=17,extra=TOKEN)
    assert fields.project(json.dumps(raw),'S6')==dict(tf='M10',rezhim='proboj',razmer='PART',perenos=False,
               portfel='PRESENT',stop_pct=True,urovni=['P','R1'],okno_vhoda=['00:00','23:59'],top_n=17)
    assert fields.project('{"strategiya":"S5","razmer":1}','S5')=={'razmer':'FULL'}


def test_malformed_meta():
    name = 'prosmotry_c118_x_S5.csv'
    idx = dict(csv={name:['sha',1,0]},malformed={})
    with pytest.raises(fields.Rejected,match='log_counts'):
        fields.log_entry(name,idx,encode([fields.LOG_HEADER,['malformed']]),set())
    for name in ('prosmotry_c11_8_S5.csv','prosmotry_c0118_S5.csv','prosmotry_c118_x_S5.csv'):
        r=fields.log_entry(name,dict(csv={name:None},unreadable=[]),None,{118})
        assert r['context']=='UNKNOWN'
    with pytest.raises(fields.Rejected,match='filename'):
        fields.log_entry('../prosmotry_c118_S5.csv',idx,None,{118})


@pytest.mark.parametrize('before,after',[('S5-2','S5-1'),('ГМБ','БГМ'),('C117.','C118.')])
def test_bad_centres(before,after):
    with pytest.raises(fields.Rejected):
        reader.centres(retro().replace(before,after,1))


def test_presence_and_positive():
    for k in fields.PRESENT:
        for v in (False,0,'',[],{},[TOKEN]):
            assert fields.project(json.dumps({'strategiya':'S6',k:v}),'S6')=={k:'PRESENT'}
    for k in fields.POSITIVE:
        assert fields.project(json.dumps({'strategiya':'S6',k:1}),'S6')=={k:True}
        for v in (False,True,0,-1,'1'):
            assert fields.project(json.dumps({'strategiya':'S6',k:v}),'S6') is None


def test_bad_projection_keeps_identity():
    data = registry().replace(b'otskok',b'unknown')
    rows = fields.registry(data,{'registry':{'25/S5':[2,1],'25/S6':[1,1]}},COUNTS)
    assert rows['11']['first']==7 and rows['11']['changed']
    assert all(r['class']=='UNKNOWN' and r['ops'] is None for r in rows.values())
