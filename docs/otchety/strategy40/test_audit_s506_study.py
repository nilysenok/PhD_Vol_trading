from fractions import Fraction

import pytest

from audit_s506_study import FOLDER, check, decisions, graph, lines, read, verify


PINS=[
    "200c9d8604a26b6263b4bd4c2fef865150b790f83981f59a1daf36cb192286c5",
    "7400caa34fc390381bc4834fd22c37c6e3be419dc71c159e6012b458c6ff8ac2",
    "c9f3bff67ca5627b332cec70e1cc71d6aa0e87ae6e93bc950ab065037b90ecbd"
]


def test_complete(capsys):
    assert check(PINS)==6922240
    captured=capsys.readouterr().out
    for line in ('cash 35 14445 0 ', 'positive 35 15332 44 ', 'matrix 35 19951 134 '):
        assert line in captured


def terminal():
    return lines(read(FOLDER/'study506_matrix_02.jsonl',PINS[2]))[-1]


def test_scope_and_order():
    with pytest.raises(ValueError,match='artificial scope'):
        verify('R',PINS[0],0)
    with pytest.raises(ValueError,match='cumulative'):
        verify('positive',PINS[1],0)


def test_empty_is_not_zero():
    r=terminal()
    r['signs']['support']['000']-=1
    r['signs']['support']['absent']=1
    with pytest.raises(ValueError,match='zero comparisons'):
        decisions('matrix',r)


def test_edge():
    rows=terminal()['graph']
    rows[0]['edge']=not rows[0]['edge']
    with pytest.raises(ValueError,match='dominance'):
        graph(rows)


def test_nonadditive_differences():
    rows=terminal()['graph']
    row=next(r for r in rows if r['signs'][0])
    other=next(r for r in rows if r['a']==row['b'] and r['b']==row['a'])
    for item in (row,other):
        item['independent'][0]=str(2*Fraction(item['independent'][0]))
    with pytest.raises(ValueError,match='not additive'):
        graph(rows)


def test_axis_sign():
    rows=terminal()['graph']
    row=next(r for r in rows if r['signs'][0])
    row['author'][0]='0'
    with pytest.raises(ValueError,match='axis'):
        graph(rows)
