"""Summarize the immutable four-triad blocks without opening a market source."""
import json
from pathlib import Path
import sys


def summary(first):
    for n in range(first,first+4):
        result = json.loads(Path(f'out{n}.json').read_text())
        for key,d in result['candidates'].items():
            c = d['controls']['K0']
            delta = c['trading_delta_pp']
            vals = list(delta['main'].values())
            days = [c['equal_exposure'][h]['delta_pp'] for h in ('h1','h2')]
            print(str(n)+key,*(round(x,2) for x in vals+days+[min(c['omit_year_pp'].values()),
                  min(c['omit_ticker_pp'].values()),delta['main_double_fee']['full'],
                  d['bootstrap']['q5']]), d['bootstrap']['nonpositive'])


if __name__=='__main__':
    summary(int(sys.argv[1]))
