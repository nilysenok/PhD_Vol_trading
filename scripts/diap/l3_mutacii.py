#!/usr/bin/env python3
"""L3: подложенные ошибки. Копирует scripts/diap и tests/diap во временный каталог, портит копию
и запускает тесты L3: на исходной копии — зелёные, на каждой мутации — должны падать.
Без аргументов: python3 scripts/diap/l3_mutacii.py
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
L = "scripts/diap/legacy_c22a4b3/"
MUTACII = [
    ("M1 сдвиг прогноза на день вперёд", "scripts/diap/l3_dvizhok.py",
     'idx = np.searchsorted(vp_dates, bar_dates, side="right") - 1',
     'idx = np.minimum(np.searchsorted(vp_dates, bar_dates, side="right"), len(vp_dates) - 1)'),
    ("M2a вход pivot-движка не по close", L + "s5_rerun.py",
     "cp = 1.0; ep = close[t]; be_active = False", "cp = 1.0; ep = high[t]; be_active = False"),
    ("M2b вход VWAP-движка не по close", L + "s5s6_rerun.py",
     "cp = 1.0; ep = close[t]; be_active = False", "cp = 1.0; ep = high[t]; be_active = False"),
    ("M2c выход не по close бара", L + "s5_rerun.py",
     "trades[nt, 4] = close[t]", "trades[nt, 4] = low[t]"),
    ("M3a уровни pivot по текущей неделе", L + "s5_rerun.py",
     "prev_wk = unique_weeks[i - 1]", "prev_wk = unique_weeks[i]"),
    ("M3b уровни pivot по текущему месяцу", L + "s5_rerun.py",
     "prev_mo = unique_months[i - 1]", "prev_mo = unique_months[i]"),
    ("M4 подмена прогнозов при том же манифесте", "scripts/diap/l3_proverka.py",
     'for k in ("prognozy_sha256", "ohlcv_daily_sha256", "kod_sha256"):',
     'for k in ("ohlcv_daily_sha256", "kod_sha256"):'),
    ("M5 даты после 03.02.2026 не отсекаются", "scripts/diap/l3_proverka.py",
     'if df["date"].max() > POSLEDNYAYA_DATA:', "if False:"),
    ("M6 знак S5: long выше S1", L + "s5_rerun.py",
     "entry_l = ~np.isnan(S1) & (close < S1)", "entry_l = ~np.isnan(S1) & (close > S1)"),
    ("M7 знак S6: long выше полосы VWAP", L + "s5s6_rerun.py",
     "entry_l = ~np.isnan(vwap) & (close < vwap - dev_mult * dev)",
     "entry_l = ~np.isnan(vwap) & (close > vwap - dev_mult * dev)"),
]


def kopiya():
    tmp = Path(tempfile.mkdtemp(prefix="l3_mut_"))
    ign = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache")
    shutil.copytree(ROOT / "scripts/diap", tmp / "scripts/diap", ignore=ign)
    (tmp / "tests/diap").mkdir(parents=True)
    for f in (ROOT / "tests/diap").glob("test_l3_*.py"):
        shutil.copy(f, tmp / "tests/diap" / f.name)
    return tmp


def prognat(tmp):
    r = subprocess.run([sys.executable, "-m", "pytest", "tests/diap", "-q", "-x", "-p",
                        "no:cacheprovider", "-k", "l3 and not integr"],
                       cwd=tmp, capture_output=True, text=True)
    return r.returncode, r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-200:]


def main():
    tmp = kopiya()
    kod, itog = prognat(tmp)
    print(f"исходная копия: код {kod}: {itog}")
    if kod != 0:
        return 1
    zhivye = []
    for nazv, fajl, staroe, novoe in MUTACII:
        p = tmp / fajl
        text = p.read_text()
        assert staroe in text, f"{nazv}: фрагмент не найден в {fajl}"
        p.write_text(text.replace(staroe, novoe, 1))
        kod, itog = prognat(tmp)
        p.write_text(text)
        print(f"{nazv}: {'ПОЙМАНА' if kod != 0 else 'НЕ ПОЙМАНА'} ({itog})")
        if kod == 0:
            zhivye.append(nazv)
    shutil.rmtree(tmp)
    print("ИТОГ:", "все мутации пойманы" if not zhivye else f"не пойманы: {zhivye}")
    return 1 if zhivye else 0


if __name__ == "__main__":
    sys.exit(main())
