"""Run the complete matrix04 callback against two fabricated 39-table CSV packets."""
import builtins
import csv
import dis
import io
import inspect
import json
from types import CodeType
import pytest

from peer606 import matrix03, matrix04 as m
from peer606.mock_packet import fake
from peer606.universe import TABLES
from peer606.packet import Seal


def packet(funded):
    seals, data={},{}
    for t,rows in fake(funded).items():
        out=io.StringIO(newline='')
        columns=tuple(rows[0] if rows else TABLES[t].split())
        writer=csv.DictWriter(out,fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
        data[t]=out.getvalue().encode()
        seals[t]=Seal(m.digest(data[t]),len(rows),columns,len(data[t]))
    return seals,data


def unresolved(module):
    def walk(code):
        for op in dis.get_instructions(code):
            if op.opname=='LOAD_GLOBAL' and op.argval not in vars(module) and not hasattr(builtins,op.argval):
                yield op.argval
        for c in code.co_consts:
            if isinstance(c,CodeType):
                yield from walk(c)
    return {s for v in vars(module).values() if inspect.isfunction(v) and v.__module__==module.__name__
            for s in walk(v.__code__)}


def test_missing_natural():
    assert unresolved(matrix03)=={'natural'}
    assert unresolved(m)==set()
    m.unchanged()
    for name in ('evaluation','audit','work','unchanged'):
        assert inspect.getsource(getattr(m,name))==inspect.getsource(getattr(matrix03,name))


@pytest.mark.parametrize('funded',[False,True])
def test_full_path(monkeypatch, tmp_path, funded):
    pins,data=packet(funded)
    read=[]
    def mock(path):
        start,=(tmp_path/'matrix04.jsonl').read_text().splitlines()
        assert json.loads(start)['event']=='START' and path.parent==tmp_path
        read.append(path.stem)
        return data[path.stem]
    monkeypatch.setattr(m,'DIRECTORY',tmp_path)
    monkeypatch.setattr(m,'HERE',tmp_path)
    monkeypatch.setattr(m,'inputs',lambda:{'mock':'1'*64})
    monkeypatch.setattr(m,'seals',lambda source:pins)
    monkeypatch.setattr(m,'grants',lambda:'no file')
    monkeypatch.setattr(m,'read',mock)
    digest=m.run()
    raw=(tmp_path/'matrix04.jsonl').read_bytes()
    assert digest==m.digest(raw) and len(read)==len(set(read))==39
    start,last=map(json.loads,raw.splitlines())
    assert start['calls']==last['calls']==0 and last['event']=='SUCCESS'
    r=last['result']
    assert len(r['files'])==39 and len(r['D'])==24
    assert r['D']['A/Z/R1']['value'] is None
    assert r['D']['E_C/E_CU/R2']['value']==0
    assert r['boundaries']['fractional']==16 and r['boundaries']['partitions']==480
    assert len(r['decisions'])==3 and r['tables']['tests']==202
    assert r['tables']['masks']==17856 and r['tables']['sensitivity']==516
    assert r['checks']>46000 and r['max_error']<=2e-12
    if funded:
        assert r['day']['A/R']['buys']==14
        assert r['night']['E_C/R']['buys']==7
        assert r['replacement']['E_B']['count']['sold_day']==7
    else:
        assert r['day']['A/R']['unit'] is None
    with pytest.raises(FileExistsError):
        m.run()
