"""Reproduce the existing BI03 development control with date-limited references."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import replace
from datetime import date
from pathlib import Path

KONTR = Path(__file__).resolve().parents[5] / 'PhD_Vol_trading_gl3v_kontr'
DOC = KONTR / 'docs/plany/kontr/pravila'
sys.path.insert(0, str(KONTR))
from moex_volatility.kontr.pravila import dannye_tf as bars, dividendy, krug
from moex_volatility.kontr.pravila import pokazateli_schet as ps, sborka_zagruzka
from moex_volatility.kontr.pravila import sborka_schet as assembly
from moex_volatility.kontr.pravila import stavka_klyuchevaya as rate

END = date(2021, 12, 30)


def bounded(file, target, keys):
    with file.open(encoding='utf-8-sig', newline='') as src, target.open(
        'x', encoding='utf-8', newline=''
    ) as dst:
        r = csv.DictReader(src, strict=True)
        w = csv.DictWriter(dst, fieldnames=r.fieldnames, lineterminator='\n')
        w.writeheader()
        for row in r:
            if all(date.fromisoformat(row[k]) <= END for k in keys):
                w.writerow(row)
    return hashlib.sha256(target.read_bytes()).hexdigest()


@contextmanager
def inputs():
    if not __debug__ or ps.RAZRABOTKA.konec.date() != END or bars.RAZRABOTKA_KONEC.date() != END:
        raise RuntimeError('invalid cutoff or disabled checks')
    with tempfile.TemporaryDirectory(prefix='s2dev-') as tmp:
        events, rates = Path(tmp) / 'div.csv', Path(tmp) / 'rates.csv'
        digests = dict(
            dividends=bounded(dividendy.CSV, events, ('record_date', 'last_cum_date')),
            rates=bounded(rate.FAKT, rates, (rate.KOLONKA_DATY,)),
        )
        source = krug.istochnik(
            lambda tf: bars.zagruzit(tf, 'razrabotka'),
            lambda tf: bars.zagruzit_indeks(tf, 'razrabotka'),
            sobytiya_tablica=dividendy.zagruzit(ps.RAZRABOTKA.konec, events),
        )

        def rf(days):
            if len(days) and days.max().date() > END:
                raise ValueError('rate cutoff')
            return rate.stavka(days, rates)

        yield source, rf, digests


def s2_only(source, rf, variant):
    """Reproduce the two published rows without instantiating the other strategy."""
    stocks = tuple(ps.variant.BUMAGI)
    modes = (0, 1)
    per = ps.RAZRABOTKA
    legs = variant.S2
    if len(legs) != 2 or any(c.strategiya != 'S2' for c in legs):
        raise ValueError('unexpected leg')
    start = max(ps._nachalo(c.variant.S2, per) for c in legs)
    years = ps.pokazateli.let_perioda(*ps.kalendar(start, per))
    runs = [assembly._bary_chlena(source, c, 'S2', modes, per, stocks, ps.KOMISSIYA,
                                  False, 0, start, variant.dividendy) for c in legs]
    out = {}
    for mode in modes:
        rows, trades, dates = assembly._sloj(legs, runs, stocks, mode)
        daily, metrics = ps.pokazateli.portfel_ryadov(rows, stocks, rf, years)
        out[mode] = ps.RezStr(daily, metrics, ps.pokazateli.shest(daily, metrics, years),
                              ps.np.vstack(list(trades.values())), trades, stocks, rows, 1, dates)
    return out


def baseline():
    conf = DOC / 'varianty/BI03.json'
    variant = replace(sborka_zagruzka.zagruzit(conf), dividendy=True)
    with inputs() as (source, rf, digests):
        results = s2_only(source, rf, variant)
    with (DOC / 'KRUG_57.csv').open(encoding='utf-8', newline='') as f:
        ref = {r['ispolnenie']: r for r in csv.DictReader(f) if r['variant'] == 'BI03'}
    errors = []
    for i, method in enumerate(('zakrytie_t', 'otkrytie_t1')):
        row = results[i]
        days = row.port.index
        if len(set(row.bumagi)) != 17 or len(days.unique()) != len(days) or len(days) != 1709:
            raise ValueError('invalid development universe')
        if days.min().date() != date(2015, 3, 27) or days.max().date() != END:
            raise ValueError('invalid development dates')
        if len(row.shest) != 6:
            raise ValueError('six metrics required')
        for key, x in row.shest.items():
            error = abs(float(x) - float(ref[method]['S2_' + key]))
            if not math.isfinite(error) or error > 5e-7:
                raise ValueError((method, key, error))
            errors.append(error)
    return results, dict(max_error=max(errors), comparisons=len(errors), inputs=digests,
                         metrics=results[0].shest)


if __name__ == '__main__':
    print(json.dumps(baseline()[1], ensure_ascii=False))
