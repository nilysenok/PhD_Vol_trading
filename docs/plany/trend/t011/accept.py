"""One pair, one stream, two windows. No market data or model calls."""
from pathlib import Path
import math
import hashlib
import json

HERE = Path(__file__).resolve().parent
R50 = HERE.parent / 'proverki/round50/opening131'
GOAL = {'S3': (.62,16.4,34.9,51.6), 'S4': (.92,14.8,28.,52.2)}
FIELDS = ('sharpe','ret_calendar','dd','wr_orig')


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def count(periods):
    gaps = {}
    for w in ('main','2022_2025'):
        for name, targets in GOAL.items():
            for field, t in zip(FIELDS,targets):
                a = periods[w][name][field]
                if not math.isfinite(a):
                    raise ValueError(field)
                gaps[f'{w}/{name}/{field}'] = t-abs(a) if field == 'dd' else a-t
    return sum(g >= 0 for g in gaps.values()), gaps


def accept(periods, s4_file, identical_rules):
    if not identical_rules or sha(s4_file) != 'bc9218affa45efd9c52829694e8a1ebe622348fc6d1383512668e1d9d9cb3339':
        raise ValueError("pair mismatch")
    ref = json.loads((R50/'RESULT.json').read_text())['periods']
    if any(periods[w]['S4'] != ref[w]['S4'] for w in ('main','2022_2025')):
        raise ValueError("S4 mismatch")
    n, gaps = count(periods)
    return dict(passed=n,stop=n==16,margins=gaps)


if __name__ == '__main__':
    p = json.loads((R50/'RESULT.json').read_text())['periods']
    f = R50/'S4.parquet'
    base = accept(p,f,True)
    assert base['passed']==15 and not base['stop']
    print(base)
    p['2022_2025']['S3']['ret_calendar'] = 16.4
    assert accept(p,f,True)['stop']
    p['2022_2025']['S3']['ret_calendar'] = math.nextafter(16.4,0)
    assert not accept(p,f,True)['stop']
    for path,same in ((R50/'S3.parquet',True),(f,False)):
        try:
            accept(p,path,same)
        except ValueError:
            continue
        raise AssertionError("fail closed")
    print("PASS threshold boundary, both windows, frozen S4")
