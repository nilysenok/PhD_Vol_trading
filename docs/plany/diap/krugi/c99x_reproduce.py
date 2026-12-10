"""C99x development-only measurement; no registry writes."""
import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'scripts/diap'))
import c_dannye as D
import c_dvizhok as E
import c_ispolnenie as I
import c_pokazateli as P


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    market = D.zagruzit('razrabotka', 'M10', kesh=False)
    latest = max(b.vremya.max() for b in market['bary'].values())
    assert latest <= pd.Timestamp('2021-12-30 23:59:59')
    card = json.loads((ROOT / 'docs/plany/diap/kartochki/C14_varianty.json').read_text())
    ops = {'S5': next(x['opisanie'] for x in card['varianty'] if x['nomer'] == 1401)}
    with (ROOT / 'docs/plany/diap/cel/reestr.csv').open() as f:
        ops['S6'] = json.loads(next(r['opisanie'] for r in csv.DictReader(f) if r['nomer'] == '355'))
    ops['S6']['razmer'] = 1.0
    results = {'last_bar': str(latest), 'measurements': {}}
    window = (pd.Timestamp('2015-04-02'), D.GRANICA_RAZRABOTKI)
    for strat, op in ops.items():
        rez = E.poschitat(market, op, s_poziciyami=True)
        rows = {}
        for name, season, delay, extra in [('control',False,False,False), ('H1',True,False,True), ('H2',False,True,True), ('H3',True,True,True)]:
            frames = []
            for ticker, b in market['bary'].items():
                pos = rez['pozicii'].loc[rez['pozicii'].ticker == ticker, 'poz'].to_numpy().copy()
                if season:
                    active = pos != 0
                    starts = np.flatnonzero(active & ~np.r_[False,active[:-1]])
                    for start in starts:
                        date = b.vremya.iloc[start]
                        if (5,15) <= (date.month,date.day) <= (8,15):
                            end = start + 1
                            while end < len(pos) and active[end]:
                                end += 1
                            pos[start:end] = 0
                if delay:
                    pos = np.r_[0.0, pos[:-1]]
                frame = I.v_dni(b, pos, komissiya=I.KOMISSIYA + (0.0005 if extra else 0))
                frame.insert(0, 'ticker', ticker)
                frames.append(frame)
            days = pd.concat(frames, ignore_index=True)
            met = P.pokazateli(days, market['stavka'], window, market['bumagi'])
            full_row = P.ryad_portfelya(days,market['stavka'],window,market['bumagi'])
            years = {str(y): P.srez_goda(full_row,max(window[0],pd.Timestamp(f'{y}-01-01')),min(window[1],pd.Timestamp(f'{y}-12-31')))['sharpe_ew'] for y in range(2015,2022)}
            rows[name] = {k:float(met[k]) for k in P.KLYUCHI}
            rows[name]['years'] = years
            days.to_parquet(out / f'{strat}_{name}_days.parquet')
            print(strat, name, rows[name], flush=True)
        results['measurements'][strat] = rows
    (out / 'result.json').write_text(json.dumps(results,indent=2,sort_keys=True))

if __name__ == '__main__':
    main()
