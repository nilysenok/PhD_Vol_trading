"""Absolute development levels and robustness against K0 are different requirements."""
from pathlib import Path
import json
import sys


def stamp(rec):
    v = rec['metrics']['main']['full']
    return v['sharpe']>=.620 and v['ret']>=16.4 and v['dd']>=-34.9 and v['wr']>=51.6


def record(first,last):
    cases = {}
    for n in range(first,last+1):
        for k,r in json.loads(Path(f'out{n}.json').read_text())['candidates'].items():
            cases[str(n)+k] = r
    return cases


def count(first,last):
    all_cases = record(first,last)
    full = {k:v for k,v in all_cases.items() if stamp(v)}
    guards = {'K0_bootstrap','K0_omit_ticker','K0_omit_year'}
    print(first,last,len(all_cases),len(full),sum(guards<=set(r['fail']) for r in full.values()))
    if last-first<=3:
        print(*sorted(full))


if __name__=='__main__':
    count(int(sys.argv[1]),int(sys.argv[2]))
