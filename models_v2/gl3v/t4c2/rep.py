"""Цикл 2 гибрида, h5: таблицы и отчёт `C2_DEV.md` из сохранённой единицы `T4C2.unit_h5_C.pkl` и рядов full каналов (только чтение).

  python3 -W ignore -m models_v2.gl3v.t4c2.rep          # пишет таблицы и отчёт (только новые файлы; иное содержимое — отказ)
  python3 -W ignore -m models_v2.gl3v.t4c2.rep --check  # пересобирает в памяти и сверяет с файлами, ничего не пишет

Full: F — цепочка принятых ступеней. Пока цепочка пуста, F ≡ B0 (канал H = HAR-C + КЛ1): ряд F на full = ряд H, нового расчёта нет, числа
сверяются с `FIX_h5.json`. Непустая цепочка на full здесь не реализована (`SystemExit`). Каналы X, L на full — среднее потерь по зёрнам (как в `KAL3_FULL.csv`).
N программы — на день регистрации цикла 2 (последняя строка `T4C2.*` реестра), не из живого реестра (класс № 178/215).
"""
from __future__ import annotations

import json
import pickle
import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, m17 as M17, reestr, stats
from models_v2.gl3v.common.m17_table import TOL_EQ, WINDOWS
from models_v2.gl3v.t4c2 import chan, reg

DOC, UNIT = chan.C2_DOC, chan.ROOT / "data/regen/gl3v/T4/T4C2.unit_h5_C.pkl"
FIX = chan.ROOT / "docs/otchety/gl3v/FIX/FIX_h5.json"
GOAL, YEARS, H, M_FAMILY = 0.600, WINDOWS["full"], reg.H, 9
NAMES = dict(ladder="C2_R1", dev="C2_DEV_TABLE", full="C2_FULL", tick="C2_FULL_TICK", stats="C2_FULL_STATS")


def n_registered() -> int:
    """N программы на день регистрации цикла 2: пары реестра до последней строки `T4C2.*` включительно + априорное число."""
    rows = [r for r in reestr.read() if r["kind"] == "reg"]
    last = max(i for i, r in enumerate(rows) if r["id"].startswith(reg.PREFIX))
    return len({(r["id"], r.get("h")) for r in rows[: last + 1] if r["scope"] in reestr.COUNTED_SCOPES}) + reestr.n_prior()


def full_losses(chans: dict | None = None) -> pd.DataFrame:
    """Широкая таблица потерь full: H (одно зерно), X, L (среднее потерь по зёрнам), F = H при пустой цепочке."""
    chans = chans or chan.load_manifest(H)
    fr, seeds = {}, {}
    for r, c in chans.items():
        d = pd.read_parquet(str(c.path).replace(".dev.", ".full."))
        cols = sorted(x for x in d.columns if x.startswith("f_s"))
        seeds[r] = [f"{r}{i}" for i in range(len(cols))]
        for n, col in zip(seeds[r], cols):
            fr[n] = d[["date", "ticker", "rv"]].assign(f=d[col])
    L = evalq.align(fr)
    for r in chans:
        L[r] = L[seeds[r]].mean(axis=1)
    L["F"] = L["H"]
    return L.drop(columns=[c for s in seeds.values() for c in s])


def check_fix(m: pd.Series) -> None:
    """Числа full каналов совпадают с `FIX_h5.json` (рекомендованные версии, 4 знака)."""
    v = {x["series_id"]: x["m17_full_cal"] for x in json.loads(FIX.read_text(encoding="utf-8"))["versions"] if x["recommended"]}
    man = json.loads(chan.manifest_path(H).read_text(encoding="utf-8"))["channels"]
    for r in "HXL":
        if abs(round(float(m[r]), 4) - v[man[r]["series_id"]]) > 1e-9:
            raise SystemExit(f"full {r}: {m[r]:.6f} не совпал с FIX_h5.json {v[man[r]['series_id']]}")


def full_tables(L: pd.DataFrame) -> dict:
    names, ml = ["F", "H", "X", "L"], ["H", "X", "L"]
    T, T22 = M17.per_ticker(L, names, YEARS), M17.per_ticker(L, names, [y for y in YEARS if y != 2022])
    m, m22 = M17.m17(T), M17.m17(T22)
    check_fix(m)
    yr, _ = M17.m17_by_year(L, names, YEARS)
    full = [dict(series=n, m17_full=m[n], m17_no2022=m22[n], vs_goal_pct=100 * (m[n] / GOAL - 1), vs_harc_pct=100 * (m[n] / m["H"] - 1),
                 **{f"y{y}": yr.loc[y, n] for y in yr.index}) for n in names]
    st = []
    for b in ml:
        d = T[b] - T["F"]
        dm = stats.dm(L, b, "F", H)["nw"]
        d22 = T22[b] - T22["F"]
        st.append(dict(base=b, n_better=int((d > TOL_EQ).sum()), n_worse=int((d < -TOL_EQ).sum()), n_eq=int((d.abs() <= TOL_EQ).sum()),
                       years_better=int((yr["F"] < yr[b]).sum()), n_years=len(yr), adv_pct=100 * (1 - m["F"] / m[b]), adv_no2022_pct=100 * (1 - m22["F"] / m22[b]),
                       n_better_no2022=int((d22 > TOL_EQ).sum()), n_worse_no2022=int((d22 < -TOL_EQ).sum()),
                       t_nw=dm["t"] if np.isfinite(dm["t"]) else 0.0, p1=dm["p1"] if np.isfinite(dm["p1"]) else 1.0))
    adj = stats.holm([r["p1"] for r in st], M_FAMILY)
    for r, a in zip(st, adj):
        r.update(p_holm_m9=float(a), same_series=bool(np.array_equal(L["F"].to_numpy(), L[r["base"]].to_numpy())))
    tick = [dict(ticker=t, **{n: T.loc[t, n] for n in names}) for t in T.index]
    return dict(full=pd.DataFrame(full), tick=pd.DataFrame(tick), stats=pd.DataFrame(st))


def dev_tables(u: dict) -> dict:
    rows = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (dict, list, np.ndarray))} for r in u["rows"]])
    dev = pd.DataFrame([dict(series=k, m17_dev=v["m17"], d1_dev=v["d1"]) for k, v in u["scores"].items()])
    return dict(ladder=rows, dev=dev)


def tables() -> dict:
    with open(UNIT, "rb") as f:
        u = pickle.load(f)
    if u["chain"]:
        raise SystemExit("цепочка не пуста: full для F с принятыми ступенями здесь не реализован")
    return dict(unit=u, n_prog=n_registered(), **dev_tables(u), **full_tables(full_losses()))


def _t(d: pd.DataFrame, nd: int = 4) -> str:
    return d.round(nd).to_markdown(index=False)


def md(t: dict) -> str:
    u, fu, st = t["unit"], t["full"], t["stats"]
    f = fu.set_index("series")
    txt = ["# Гибрид (команда 4), цикл 2, h = 5: счёт dev по М17 и итог на full", "",
           "Статус: **исследовательский результат**; dev 2017–2021 (выбор ступеней), full 2017–2025 — чтение рядов каналов, F ≡ B0 (ни одна ступень не принята). "
           "Карточка `C2_CARD.md` (↺ 1: решения по М17 dev, толкование (34)); каналы — `CHANNELS_h5.json` (HAR-C + КЛ1, `T2U.Kv.r2` + КЛ1, `T3c5.U5` + КЛ1; L по (37)). "
           f"N программы на день регистрации: {t['n_prog']}.", "",
           f"**Итог.** Гибрид h5 = {f.loc['F', 'm17_full']:.4f} на М17 full: цель {GOAL:.3f} не достигнута ({f.loc['F', 'vs_goal_pct']:+.2f} %); "
           f"против HAR-C + КЛ1 ({f.loc['H', 'm17_full']:.4f}) разницы нет (F ≡ B0). Принятых ступеней: {int(t['ladder']['accepted'].sum())} из {len(t['ladder'])} строк правила R1.", "",
           f"## 1. Каналы и итог на dev (шкала С; B0 = {u['b0']})", _t(t["dev"]), "",
           "## 2. Правило R1 по М17 dev (база слота — B0, т.к. принятых нет)", _t(t["ladder"][["slot", "name", "role", "m17_base", "m17_alt", "adv", "adv_d1", "years_better",
                                                                                           "year_worst", "tickers_better", "p_dm", "sign_diverge", "pass", "reason"]], 5), "",
           "Контроль к2 (C2k) и абляции F не считались: нет принятых ступеней состояния (`final.compute`). F_min пуст.", "",
           "## 3. Full: М17 (2017–2025), без 2022 и по годам", _t(t["full"]), "",
           "## 4. F против каждой самостоятельной модели (DM Ньюи–Уэст лаг 4, одностор.; Холм по m = 9)", _t(st, 6), "",
           "F ≡ H: строка H — тождество (p = 1), «лучше / хуже» — 0 / 0. Строки X и L — HAR-C + КЛ1 против этих моделей, не вклад гибрида.", "",
           "## 5. По бумагам (QLIKE full 2017–2025)", _t(t["tick"])]
    return "\n".join(txt) + "\n"


def outputs(t: dict) -> dict:
    return {**{f"{NAMES[k]}.csv": t[k].to_csv(index=False) for k in NAMES}, "C2_DEV.md": md(t)}


def main(argv: list) -> None:
    out = outputs(tables())
    bad = []
    for n, s in out.items():
        p = DOC / n
        if "--check" in argv:
            if not p.exists() or p.read_text(encoding="utf-8") != s:
                bad.append(n)
        elif p.exists() and p.read_text(encoding="utf-8") != s:
            bad.append(n)
        elif not p.exists():
            p.write_text(s, encoding="utf-8")
    if bad:
        raise SystemExit(f"расхождение с файлами: {bad}")
    print("ok", "(только проверка)" if "--check" in argv else "(записано)")


if __name__ == "__main__":
    main(sys.argv[1:])
