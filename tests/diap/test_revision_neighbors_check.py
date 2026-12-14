"""Generated publications only."""
import sys
import json
from pathlib import Path
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
import revision_neighbors_check as a


def encode(data):
    return json.dumps(data).encode()


def generate(root, monkeypatch, fault=''):
    def save(name, raw):
        p = root/name
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_bytes(raw)
        return a.digest(raw)
    monkeypatch.setattr(a,'LOCK',save(a.CARD,b'generated'))
    rows = {k:[a.GOAL,None,None,[1.,2.]] for k in a.NEIGHBORS[117]+a.NEIGHBORS[118]}
    for id in ['C109:S5-1','C104:S5-1','C103:S5-2','C112:S5-1','C118:S6-2']:
        rows[id] = [a.GOAL,None,None,[dict(ekspoziciya_pct=0. if id.startswith('C112') else 1.)]]
    source = dict(rows=rows,sets={'full/S5/neighbors/128':[5]})
    monkeypatch.setattr(a,'SHA',save(a.BASE,encode(source)))
    for n in a.NEIGHBORS:
        records = [dict(status='RUN_START')]
        directory = f'data/run/diap_c{n}_pair_independent_01/'
        for i,k in enumerate(a.NEIGHBORS[n]):
            uid = f'a{n}{i}'
            identity = dict(name=k,strategy='S5',attempt_id=uid,run_id='r',provenance_sha256='p')
            values = dict(zip(a.FIELDS,a.GOAL),R1=1.,R2=2.)
            values['sharpe_ew'] += (1 if i else -1)*1e-13
            path = f'id_{k.encode().hex()}_{uid}/manifest.json'
            m = dict(identity,views={'primary':dict(metrics=values)})
            if fault=='role':
                m['strategy'] = 'S6'
            if fault=='r1':
                values['R1'] = 1.+1e-8
            if fault=='extra':
                m['views']['other'] = {}
            payload = encode(m)
            if fault=='duplicate':
                payload = b'{"name":"old",'+payload[1:]
            sha = save(directory+path,payload)
            if fault=='link':
                f = root/(directory+path)
                f.symlink_to(f.rename(f.with_suffix('.copy')))
            if fault=='path':
                path = '../wrong'
            if fault=='sha':
                sha = 'x'
            records.append(dict(identity,status='START'))
            if fault=='twice':
                records.append(records[-1])
            records.append(dict(identity,status='SUCCESS',manifest=path,manifest_sha256=sha))
        records.append(dict(status='RUN_SUCCESS'))
        digest = save(directory+'lifecycle.jsonl',b'\n'.join(map(encode,records)))
        monkeypatch.setitem(a.LIFE,n,digest if fault!='lifecycle' else 'bad')


def test_simultaneous(tmp_path, monkeypatch):
    generate(tmp_path,monkeypatch)
    a.run(tmp_path)
    folder = tmp_path/a.OUT
    diary = [json.loads(v) for v in (folder/'journal.jsonl').read_text().splitlines()]
    assert [r['status'] for r in diary]==['START','SUCCESS']
    raw = (folder/'result.json').read_bytes()
    assert a.digest(raw)==diary[-1]['sha256']
    result = a.decode(raw)
    assert len(result['rows'])==4
    expected = []
    for key in result['rows']:
        s = -1 if '-' in key.split(':')[-1] else 1
        for other in ['GOAL','C104:S5-1',*result['rows']]:
            if other in result['rows'] and ('-' in other.split(':')[-1])==(s==-1):
                continue
            expected.append([key,other,0,0,s])
    assert result['differences']==sorted(expected)
    with pytest.raises(FileExistsError):
        a.run(tmp_path)


@pytest.mark.parametrize('bad',['role','r1','extra','duplicate','path','sha','twice','lifecycle','link'])
def test_stop(tmp_path,monkeypatch,bad):
    generate(tmp_path,monkeypatch,bad)
    with pytest.raises((ValueError,OSError)):
        a.run(tmp_path)
    folder = tmp_path/a.OUT
    assert [json.loads(r)['status'] for r in (folder/'journal.jsonl').read_text().splitlines()]==['START','ERROR']
    assert not (folder/'result.json').exists()


@pytest.mark.parametrize('v',[None,True,float('inf'),float('nan'),'3'])
def test_number(v):
    with pytest.raises(ValueError):
        a.number(v)
