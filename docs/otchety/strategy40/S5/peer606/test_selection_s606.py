from peer606.invariants import Compare
from peer606.universe import D_KEYS, YEARS, support_keys
from peer606.selection import (
    check_selection, active_axes, omission_keys, groups, support_result, read_row,
)
import pytest

SYMBOLS = tuple('t'+str(i) for i in range(17))


def selection_row(n):
    v = dict(weight=str(n), stable='True' if n else '')
    for k in ('original','fresh','exact'):
        v.update({k:'-0.25',k+'_num':'-1',k+'_den':'4',k+'_m1':'0.5',k+'_m2':'0.75',
                  k+'_sign':'-1.0'})
    return v if n else {k: (x if k=='weight' else '') for k, x in v.items()}


def generate():
    data = {}
    for i, key in enumerate(D_KEYS):
        factor = int(i > 1)
        n = len(YEARS[key[-1]])
        for t in SYMBOLS:
            data[(*key,t)] = selection_row(16*n*factor)
        for y in YEARS[key[-1]]:
            data[(*key,str(y))] = selection_row(17*(n-1)*factor)
        data[(*key,'all')] = selection_row(17*n*factor)
    return data


def test_all_516():
    data = generate()
    bases, by_symbol, counts = check_selection(data, SYMBOLS, 'weight', Compare())
    assert len(bases)==len(by_symbol)==24 and counts['undefined']==43
    assert counts['minus']==473
    assert counts['all']==24 and counts['omitted']==492


@pytest.mark.parametrize('bad', ['stable','weight','original_sign','original_num','fresh','exact_m2'])
def test_tamper(bad):
    data = generate()
    item = data[(*D_KEYS[3],SYMBOLS[4])]
    item[bad] = {'stable':'False','weight':'50','original_sign':'1',
                 'original_num':'1','fresh':'','exact_m2':'1'}[bad]
    with pytest.raises(ValueError):
        check_selection(data, SYMBOLS, 'weight', Compare())


def test_year_scope():
    data = generate()
    data[(*D_KEYS[0],'2021')] = data.pop((*D_KEYS[0],'2015'))
    with pytest.raises(ValueError):
        check_selection(data, SYMBOLS, 'weight', Compare())


def test_grid_activity():
    data = {k:{'active':str(k[-2]=='P' or int(k[-1]) in YEARS[k[2]])}
            for k in omission_keys(SYMBOLS)}
    assert len(data)==2976
    active_axes(data, SYMBOLS)
    next(v for v in data.values() if v['active']=='False')['active']='True'
    with pytest.raises(ValueError):
        active_axes(data, SYMBOLS)


def test_support():
    tests = {(a,j):True for a,n in [('A',62),('B',70),('C',70)] for j in range(n)}
    rows = {k:{'d':'20.0','t':'5','ok':'PASS'} for k in support_keys()}
    groups(rows, tests)
    for key in [('A','T','R1','left'),('B','T','R2','both')]:
        rows[key].update({'d':'19' if key[0]=='A' else '21','t':'4' if key[0]=='B' else '6','ok':'INSUFFICIENT'})
    counts, rejected = support_result(rows, 'd', 't', 'ok')
    assert counts == {'A':85,'B':101,'C':102} and len(rejected)==2
    rows[rejected[0]]['ok']='PASS'
    with pytest.raises(ValueError):
        support_result(rows, 'd', 't', 'ok')


def test_missing_direction():
    d = selection_row(0)
    d['exact_sign'] = '0'
    with pytest.raises(ValueError):
        read_row(d,'weight',Compare(),'unknown')
