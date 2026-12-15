"""Whole new historical executor, but exclusively on generated artificial rows."""
from pathlib import Path
from datetime import date, timedelta
import argparse
import json
import pandas as pd
from history_source import PrefixSource
from history_engine import CausalReplay
from s_synthetic import artificial

HERE = Path(__file__).resolve().parent


def run(directory, mode):
    start, boundary = date(2014, 1, 1), date(2015, 4, 1)
    rows = []
    day = start
    while day <= boundary:
        for ticker, rv in artificial(day).items():
            if mode == 'prefix' and day >= boundary:
                continue
            if mode == 'mutate' and day >= boundary:
                rv = 1.e20
            rows.append((ticker, pd.Timestamp(day), rv))
        day += timedelta(days=1)
    frame = pd.DataFrame(rows, columns=['ticker', 'date', 'rv'])
    # Broader invalid-row fixture is not a claim that the real locked source has invalid RV.
    source = PrefixSource(frame, boundary, verify=False)
    source.artificial = True
    blocks = [('2015Q1', date(2015, 1, 1), date(2015, 4, 1)),
              ('2015Q2', date(2015, 4, 1), date(2015, 4, 2))]
    result = CausalReplay(directory, 'E2016', source, blocks).run()
    assert result['actual_history_reads'] == result['evaluations'] == 0
    assert result['count']['issuance'] == result['count']['labels'] == 1547
    assert result['count']['active_S'] == 1
    assert result['count']['active_D'] == 1
    assert result['read_last'] == '2015-04-01'
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['base', 'prefix', 'mutate'], required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    output = Path(args.out).resolve()
    assert HERE in output.parents
    run(output, args.mode)
