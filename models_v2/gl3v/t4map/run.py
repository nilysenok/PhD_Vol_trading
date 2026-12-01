"""Р11-MAP: расчёт таблиц карты и проверки гейтов G1–G4.

  python3 -W ignore -m models_v2.gl3v.t4map.run --inputs-check    G1: входы, sha, границы данных (только чтение)
  python3 -W ignore -m models_v2.gl3v.t4map.run --repro-check     G2: М17 dev гибрида и соперников против манифеста/ARH13 (только чтение)
  python3 -W ignore -m models_v2.gl3v.t4map.run --shock-check     G3: шок — 62 даты, строки, чувствительности (только чтение)
  python3 -W ignore -m models_v2.gl3v.t4map.run --identity-check  G4: тождество разложения, размеры таблиц (только чтение)
  python3 -W ignore -m models_v2.gl3v.t4map.run --tables-check    пересчёт и побайтная сверка CSV на диске (только чтение)
  python3 -W ignore -m models_v2.gl3v.t4map.run --write           записать MAP_*.csv (единственная запись этого модуля)
Описание, не отбор: гипотез и p-значений нет, в `REESTR.csv` ничего не регистрируется. Потоки 2.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "2"

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

from ..common.data import ROOT  # noqa: E402
from . import frames as Fr, inputs as In, regime as Rg, tables as Tb  # noqa: E402

OUT = ROOT / "docs/otchety/gl3v/T4/MAP"
CSV = {"tick": "MAP_TICK.csv", "year": "MAP_YEAR.csv", "cell": "MAP_CELL.csv", "regime": "MAP_REGIME.csv", "shock": "MAP_SHOCK.csv"}
EXPECT_M17 = {  # (h, ряд): значение из задания (G2) — ARH13 разд. 1 и манифест R12
    (5, "F"): 0.36094, (22, "F"): 0.49577, (5, "HAR-J"): 0.37389, (5, "XGBoost"): 0.37742, (5, "LightGBM"): 0.36801,
    (5, "HAR-C"): 0.37079, (5, "GRU"): 0.40785, (22, "GRU"): 0.60436, (22, "HAR-C"): 0.49677}
EXPECT_MAN = {(5, "HAR-J"): 0.37389365836638794, (5, "XGBoost"): 0.3774208954440446, (5, "LightGBM"): 0.36800554091273596,
              (5, "HAR-C"): 0.37079321689684225, (5, "F"): 0.36093755958391577, (22, "HAR-J"): 0.5322341892863182,
              (22, "XGBoost"): 0.5348865326525375, (22, "LightGBM"): 0.5264684408309565}  # `numbers.m17_dev` манифестов R12
N_ROWS = {5: 21386, 22: 21097}


def worlds(root=ROOT) -> dict:
    """h → таблица потерь dev с режимами PIT (потери гибрида, 5 соперников, год t⁺, sig3/jsh3/spike/mk3)."""
    st = Rg.states(Rg.panel_dev(root))
    return {h: Rg.attach(Fr.load(h, root), st) for h in (5, 22)}


def build(W: dict) -> dict:
    """Все таблицы карты по основному окну «вне шока»."""
    out = {k: [] for k in CSV}
    for h, L in W.items():
        m = Tb.masks(L)
        out["tick"].append(Tb.tick_table(h, L, m["main"]))
        out["year"].append(Tb.year_table(h, L, m["main"]))
        out["cell"].append(Tb.cell_table(h, L, m["main"]))
        out["regime"].append(Tb.regime_table(h, L, m["main"], Rg.LABELS))
        out["shock"].append(Tb.shock_table(h, L))
    return {k: pd.concat(v, ignore_index=True) for k, v in out.items()}


def to_csv_text(df: pd.DataFrame) -> str:
    return df.to_csv(index=False, float_format="%.12g", lineterminator="\n")


def inputs_check() -> int:
    bad = In.sha_problems() + [f"запрещённый путь во входах: {r}" for r in In.INPUTS if In.forbidden(r)]
    dev = {f"гибрид h{h}": Fr.hybrid_dev(h) for h in (5, 22)}
    bad += In.lock_problems(dev)
    if bad:
        print("ОТКАЗ: " + "; ".join(bad))
        return 1
    mx = max(pd.to_datetime(d["tp"]).max() for d in dev.values())
    print(f"входы: ok, sha совпали, ничего ≥ 2026-03-02 ({len(In.INPUTS)} файлов; max t⁺ строк dev {mx.date()})")
    return 0


def repro_check() -> int:
    W, bad = worlds(), []
    for h, L in W.items():
        if len(L) != N_ROWS[h]:
            bad.append(f"h{h}: ключей {len(L)} ≠ {N_ROWS[h]}")
        for c in ["F", *Fr.NAMES]:
            v = Tb.m17(L, c, pd.Series(True, index=L.index))
            print(f"h{h} {c:9s} М17 dev {v:.6f}")
            if (h, c) in EXPECT_M17 and abs(v - EXPECT_M17[(h, c)]) > 5e-6:
                bad.append(f"h{h} {c}: {v:.6f} ≠ {EXPECT_M17[(h, c)]}")
            if (h, c) in EXPECT_MAN and abs(v - EXPECT_MAN[(h, c)]) > 1e-6:
                bad.append(f"h{h} {c}: {v:.8f} ≠ манифест {EXPECT_MAN[(h, c)]:.8f}")
    full = pd.Series(True, index=W[5].index)
    d = Tb.total(W[5], full, "HAR-C")[2]
    print(f"Δ HAR-C h5 = {d:+.2f} %")
    if abs(d - (-2.73)) > 0.005:
        bad.append(f"Δ HAR-C h5 {d:+.4f} ≠ −2,73")
    if bad:
        print("ОТКАЗ: " + "; ".join(bad))
        return 1
    print(f"М17 dev воспроизведён (допуск 5e-6 к заданию, 1e-6 к манифесту); ключи {N_ROWS[5]} (h5) и {N_ROWS[22]} (h22)")
    return 0


def shock_check() -> int:
    W, parts = worlds(), []
    tab = pd.read_csv(OUT / CSV["shock"]) if (OUT / CSV["shock"]).exists() else None
    for h, L in W.items():
        m = Tb.masks(L)
        nd, nr = int(L.loc[~m["main"], "date"].nunique()), int((~m["main"]).sum())
        if nd != 62:
            print(f"ОТКАЗ: h{h}: исключённых дат {nd} ≠ 62")
            return 1
        parts.append(f"h{h} {nr}")
    if tab is None or not {"a", "b", "main", "dev", "shock"} <= set(tab["window"]):
        print("ОТКАЗ: в MAP_SHOCK.csv нет окон dev, main, a, b, shock")
        return 1
    if set(tab["h"]) != {5, 22} or set(tab["S"]) != set(Fr.NAMES):
        print("ОТКАЗ: MAP_SHOCK.csv не по двум h и пяти соперникам")
        return 1
    print(f"шок: 62 даты, строк {', '.join(parts)}, чувствительности а, б присутствуют")
    return 0


def identity_check() -> int:
    W, worst = worlds(), 0.0
    for h, L in W.items():
        m = Tb.masks(L)["main"]
        worst = max(worst, Tb.identity(h, L, m, Rg.VARS))
        T = build({h: L})
        want = {"tick": 17 * 6, "year": 5 * 6, "cell": 85 * 6}
        for k, n in want.items():
            if len(T[k]) != n:
                print(f"ОТКАЗ: h{h} {k}: строк {len(T[k])} ≠ {n}")
                return 1
        if sorted(T["regime"]["var"].unique()) != sorted(Rg.VARS):
            print("ОТКАЗ: режимы не все")
            return 1
    if worst >= 1e-12:
        print(f"ОТКАЗ: тождество нарушено, max |Σ вкладов − Δ| = {worst:.3e}")
        return 1
    print(f"тождество разложения: ok (|разность| < 1e-12; max {worst:.2e})")
    return 0


def tables_check() -> int:
    T, bad = build(worlds()), []
    for k, name in CSV.items():
        p = OUT / name
        if not p.exists() or p.read_text(encoding="utf-8") != to_csv_text(T[k]):
            bad.append(name)
    if bad:
        print("ОТКАЗ: расходятся с пересчётом: " + ", ".join(bad))
        return 1
    print("таблицы совпадают с пересчётом: " + ", ".join(CSV.values()))
    return 0


def write() -> int:
    T = build(worlds())
    OUT.mkdir(parents=True, exist_ok=True)
    for k, name in CSV.items():
        (OUT / name).write_text(to_csv_text(T[k]), encoding="utf-8")
        print(f"записано {name}: {len(T[k])} строк")
    return 0


CMDS = {"--inputs-check": inputs_check, "--repro-check": repro_check, "--shock-check": shock_check,
        "--identity-check": identity_check, "--tables-check": tables_check, "--write": write}


def main(argv: list) -> int:
    if len(argv) != 1 or argv[0] not in CMDS:  # неизвестный флаг — отказ без записи (класс № 212 в)
        print(__doc__)
        return 2
    return CMDS[argv[0]]()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
