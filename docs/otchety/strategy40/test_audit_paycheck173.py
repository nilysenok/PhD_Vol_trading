import pytest

from audit_paycheck173 import BASE, EXPECTED, LOG, MAIN, TIMES, collect, group, verify


def examples():
    rows = []
    for rule, t in sorted(EXPECTED):
        x = dict(held=0, orders=0, fills=0)
        if rule.startswith(('134', '135', '136', '137', 'X1', '147')):
            x['weight'] = int(rule == '134A' and t == 'both')
        x['orders'] = int(rule == '108A')
        x['held'] = int(rule == 'X1A')
        rows.append(dict(event='DELTA', rule=rule, scenario=t, indicators={'rights': 0}, changes=x))
    return rows


def test_guard_changes_in_size_only_or_delayed_only():
    out = collect(examples())
    assert group(out, MAIN, ['main'])['execution_or_size'] == ['X1A']
    all_times = group(out, MAIN, TIMES)
    assert all_times['execution_or_size'] == ['134A', 'X1A']
    assert all_times['orders'] == ['108A']


def test_missing_or_duplicated_rule():
    rows = examples()
    with pytest.raises(ValueError, match='coverage'):
        collect(rows[1:])
    with pytest.raises(ValueError, match='key'):
        collect(rows[1:] + rows[1:2])


def test_require_size_and_valid_counts():
    rows = examples()
    row = next(r for r in rows if r['rule'] == '134A')
    del row['changes']['weight']
    with pytest.raises(ValueError, match='size'):
        collect(rows)
    row['changes']['weight'] = -1
    with pytest.raises(ValueError, match='invalid count'):
        collect(rows)


def test_original_controls_requiring_special_execution():
    rows = examples()
    row = next(r for r in rows if r['rule'] == '108A1')
    row['indicators']['rights'] = 1
    row['changes']['fills'] = 12
    assert collect(rows)['108A1', 'main'] == {'signals': True}


def test_disclosure_audit_of_signed_log():
    out = verify((BASE/'logPAY173.jsonl').read_bytes(), LOG)
    assert out['cases'] == 149
    assert out['primary']['main'] == out['any_scenario']
    assert len(out['primary']['main']['positions']) == 7
    assert len(out['any_scenario']['execution_or_size']) == 11
    assert len(out['controls']['execution_or_size']) == 10
    assert not any(out['other'].values())
    assert {k for k, n in out['original_hits'].items() if n == 4} == {
        '134A', '134B', '134C', '135A', '136C'}
