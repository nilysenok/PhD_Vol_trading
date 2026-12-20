"""One-way export of development reference rows. No trading logic or market tape."""
from __future__ import annotations

import csv
import hashlib
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'data/run/strategy40/references'
K = ROOT.parent / 'PhD_Vol_trading_gl3v_kontr'
T = ROOT.parent / 'PhD_Vol_trading_gl3v_trend'
END = date(2021, 12, 30)
SOURCES = {
    's2_events.csv': (K / 'moex_volatility/kontr/pravila/dividendy.csv', ('record_date', 'last_cum_date')),
    's2_rates.csv': (K / 'docs/plany/kontr/fakty/klyuchevaya_stavka.csv', ('data_vstupleniya',)),
    's3_events.csv': (T / 'docs/issledovaniya/div_sverka_svod.csv', ('record_date',)),
}


def export(src, dst, keys):
    with src.open(encoding='utf-8-sig', newline='') as f, dst.open('x', encoding='utf-8', newline='') as out:
        r = csv.reader(f, strict=True)
        header = next(r)
        if len(set(header)) != len(header):
            raise ValueError('duplicate header')
        ix = [header.index(k) for k in keys]
        w = csv.writer(out, lineterminator='\n')
        w.writerow(header)
        count = 0
        for row in r:
            if len(row) != len(header):
                raise ValueError('reference row length')
            if all(date.fromisoformat(row[k]) <= END for k in ix):
                w.writerow(row)
                count += 1
        if not count:
            raise ValueError('empty reference')
    return count, hashlib.sha256(dst.read_bytes()).hexdigest()


def prepare():
    OUT.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        bundle = Path(tmp) / 'references'
        bundle.mkdir()
        for name, (source, keys) in SOURCES.items():
            n, digest = export(source, bundle / name, keys)
            print(name, n, digest)
        if OUT.exists():
            if any((OUT / name).read_bytes() != (bundle / name).read_bytes() for name in SOURCES):
                raise ValueError('local slice differs, review before replacing')
        else:
            bundle.rename(OUT)


if __name__ == '__main__':
    prepare()
