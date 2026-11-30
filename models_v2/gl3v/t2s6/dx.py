"""T2S6: диагностика устойчивости `T2S4.Kc` (раздел 1 `S6_CARD.md`): откуда может исчезнуть запас 4,3 % до цели (М17 full 1,0532 при цели 1,100). Только просмотр (71): ничего не отбирает.

Таблицы пишутся в `docs/otchety/gl3v/T2/S6/DX_*.csv`; ряды в памяти (`mem.py`), метрики те же, что у решений (42). `python3 -W ignore -m models_v2.gl3v.t2s6.dx --register|--compute|--check`.
  DX1 зёрна: М17 dev и full по зёрнам 42–61 для `Kc` (глубина 3) и для глубины 6 (`K3`); DX2 годы; DX3 бумаги (LOTO); DX4 число деревьев и ES-потолок; DX5 сдвиг переоценки на 0–3 мес. назад;
  DX6 запас: блочный бутстрап по датам М17 full и сдвиг уровня прогноза; DX7 множитель КЛ3 на начало лет.
"""
from __future__ import annotations

import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.kal import pit
from models_v2.gl3v.stat import boot
from models_v2.gl3v.t2s4 import reg
from models_v2.gl3v.t2s6 import calc, mem, spec as S
from models_v2.gl3v.t2ust import calc as ucalc

SEEDS20, SEEDS5, CAPS, SHIFTS, MULTS = tuple(range(42, 62)), tuple(range(42, 47)), (30, 40, 51, 80, 150, 400), (0, 1, 2, 3), (0.8, 0.9, 1.0, 1.1, 1.25, 1.5)
B_BOOT = 2000
NAMES = ("DX1_seeds", "DX2_years", "DX3_tickers", "DX4_trees", "DX5_shift", "DX6_margin", "DX7_kl3c")
PATH = {n: S.DOC / f"{n}.csv" for n in NAMES}
DEEP = replace(S.BASE_CFG, depth=6)  # K3 для сравнения (глубина 6)


def pair(raw: list) -> tuple:
    L = mem.loss_table(raw)
    return mem.m17_of(L, "dev"), mem.m17_of(L, "full")


def dx1(cx) -> pd.DataFrame:
    rows = []
    for name, cfg in (("Kc", S.BASE_CFG), ("K3", DEEP)):
        raw = mem.raws(cx, cfg, SEEDS20, mem.ALL)
        for tag, rr in [(s, [r]) for s, r in zip(SEEDS20, raw)] + [("mean3", raw[:3]), ("mean20", raw)]:
            d, f = pair(rr)
            rows.append({"spec": name, "seed": tag, "m17_dev": d, "m17_full": f})
    return pd.DataFrame(rows)


def contribution(L: pd.DataFrame) -> pd.Series:
    """Вклад года в М17 full: Σ_бумаг (сумма потерь бумаги за год / число строк бумаги) / 17 — вклады лет дают М17 full."""
    return L.groupby(["ticker", "year"])["a"].sum().div(L.groupby("ticker")["a"].size(), level="ticker").groupby("year").sum() / 17


def dx2(cx) -> pd.DataFrame:
    raw = mem.raws(cx, S.BASE_CFG, SEEDS20, mem.ALL)
    per = [mem.by_year(mem.loss_table([r]), "full") for r in raw]
    contrib = contribution(mem.loss_table(raw))
    return pd.DataFrame([{"year": y, "m17_mean": float(np.mean([p[y] for p in per])), "m17_min": float(min(p[y] for p in per)), "m17_max": float(max(p[y] for p in per)),
                          "contribution_to_m17_full": float(contrib[y])} for y in mem.ALL])


def dx3(cx) -> pd.DataFrame:
    L = mem.loss_table(mem.raws(cx, S.BASE_CFG, SEEDS20, mem.ALL))
    full, dev = mem.by_ticker(L, "full"), mem.by_ticker(L, "dev")
    t = ucalc.loto_rows(full).set_index("ticker")
    t["q_dev"] = dev
    return t.rename(columns={"q": "q_full", "m17_without": "m17_full_without", "contribution": "contribution_full"}).reset_index()


def dx4(cx) -> pd.DataFrame:
    rows = []
    for cap in CAPS:
        cfg, trees, raw = replace(S.BASE_CFG, cap=cap), [], []
        for s in SEEDS5:
            df, inf = calc.series(cx, cfg, s, mem.ALL)
            raw.append(mem.to_raw(df))
            trees += [m["trees"] for m in inf]
        d, f = pair(raw)
        rows.append({"cap": cap, "trees_min": min(trees), "trees_max": max(trees), "trees_mean": float(np.mean(trees)), "m17_dev": d, "m17_full": f})
    return pd.DataFrame(rows)


def dx5(cx) -> pd.DataFrame:
    rows = []
    for sh in SHIFTS:
        raw = mem.raws(cx, replace(S.BASE_CFG, shift=sh), SEEDS5, mem.ALL)
        L = mem.loss_table(raw)
        rows.append({"shift_months": sh, "m17_dev": mem.m17_of(L, "dev"), "m17_full": mem.m17_of(L, "full"), "m17_2022": mem.by_year(L, "full")[2022]})
    return pd.DataFrame(rows)


def boot_m17(L: pd.DataFrame, B: int = B_BOOT, seed: int = boot.SEED) -> np.ndarray:
    """М17 full по выборкам: стационарный блочный бутстрап по датам (как (45)), средняя потеря бумаги по выбранным датам, затем среднее по бумагам."""
    A, _, P, _ = boot.wide(L.assign(b=L["a"]))
    T, rng, out = len(A), np.random.default_rng(seed), []
    for s in range(0, B, 500):
        idx = boot.stationary_indices(T, boot.mean_block(S.H), min(500, B - s), rng)
        W = np.stack([np.bincount(r, minlength=T) for r in idx]).astype(float)
        out.append(((W @ A) / (W @ P)).mean(axis=1))
    return np.concatenate(out)


def dx6(cx) -> pd.DataFrame:
    raw20 = mem.raws(cx, S.BASE_CFG, SEEDS20, mem.ALL)
    rows = []
    for tag, rr in (("Kc зерно 42", raw20[:1]), ("Kc среднее 20 зёрен", raw20)):
        L = mem.loss_table(rr)
        m = boot_m17(L)
        rows.append({"what": f"бутстрап по датам, {tag}", "key": "P(М17 full ≥ цели)", "value": float((m >= S.GOAL).mean())})
        rows += [{"what": f"бутстрап по датам, {tag}", "key": f"процентиль {q}", "value": float(np.percentile(m, q))} for q in (5, 50, 95)]
    L = mem.loss_table(raw20[:1])
    rows.append({"what": "рост потери года 2022, стирающий запас, %", "key": "Kc зерно 42", "value": float(100 * (S.GOAL - mem.m17_of(L, "full")) / contribution(L)[2022])})
    for c in MULTS:
        Lc = mem.loss_table([r.assign(f=r["f"] * c) for r in raw20[:1]])
        rows += [{"what": f"множитель уровня прогноза {c}", "key": "М17 dev", "value": mem.m17_of(Lc, "dev")}, {"what": f"множитель уровня прогноза {c}", "key": "М17 full", "value": mem.m17_of(Lc, "full")}]
    return pd.DataFrame(rows)


def dx7(cx) -> pd.DataFrame:
    r = mem.raws(cx, S.BASE_CFG, (42,), mem.ALL)[0]
    c = pd.Series(pit.factor(r, "KL3"), index=pd.to_datetime(r["date"]).to_numpy())
    return pd.DataFrame([{"year": y, "c_kl3_first_date": float(c[c.index.year == y].iloc[0]), "c_min": float(c[c.index.year == y].min()), "c_max": float(c[c.index.year == y].max())} for y in mem.ALL])


FUNCS = {"DX1_seeds": dx1, "DX2_years": dx2, "DX3_tickers": dx3, "DX4_trees": dx4, "DX5_shift": dx5, "DX6_margin": dx6, "DX7_kl3c": dx7}


def params_sha() -> str:
    return reg.sha_obj({"spec": asdict(S.BASE_CFG), "deep": asdict(DEEP), "seeds20": SEEDS20, "seeds5": SEEDS5, "caps": CAPS, "shifts": SHIFTS, "mults": MULTS, "B": B_BOOT, "tables": NAMES})


def code_sha() -> str:
    d = Path(__file__).parent
    return reg.sha_obj([reg.sha_files([d / n for n in ("dx.py", "mem.py", "calc.py", "cal.py")]), S.C.engine_sha()])


def register() -> int:
    i = f"{S.PREFIX}.DX"
    if i in reg.have(S.H):
        return 0
    reestr.register(i, S.TEAM, S.CYCLE, "full", code_sha(), params_sha(), "диагностика устойчивости T2S4.Kc (DX1–DX7): зёрна, годы, бумаги, деревья, сдвиг переоценки, запас; просмотр (71), без отбора", h=S.H)
    return 1


def compute() -> None:
    reg.registered(S.PREFIX, "DX", S.H, params_sha(), code_sha())
    ex = [p.name for p in PATH.values() if p.exists()]
    if ex:
        raise SystemExit(f"таблицы уже записаны, перезапись запрещена: {ex}")
    cx = calc.make_ctx(S.H)
    for n, fn in FUNCS.items():
        fn(cx).to_csv(PATH[n], index=False)
        print("записан", PATH[n].name)


def check() -> int:
    rr = [r for r in reestr.read() if r["kind"] == "reg" and r["id"] == f"{S.PREFIX}.DX"]
    ok = all(p.exists() for p in PATH.values()) and bool(rr) and rr[0]["params_sha"] == params_sha()
    print("DX1–DX7:", "таблицы есть, ключ реестра совпал" if ok else "РАСХОДИТСЯ")
    return 0 if ok else 1


def main(a: list) -> int:
    if a == ["--register"]:
        print("новых строк:", register())
        return 0
    if a == ["--compute"]:
        compute()
        return 0
    if a == ["--check"]:
        return check()
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
