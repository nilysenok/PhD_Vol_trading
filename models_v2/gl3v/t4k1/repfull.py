"""Р8-K1: отчёт full принятых h — `K1_FULL.csv`, `K1_FULL.md`. Full 2017–2025 — **просмотр** (повторного выбора по full нет); строка 2022–2025 — отдельно, со своим MDE (карточка, решение (131)).

Четыре семейства, в каждом m = 3 (по числу h; Холм по объявленному m, не по числу строк), отдельно для окон full и 2022–2025:
A «K1 против базы гибрида», B «база гибрида против сильнейшей самостоятельной» (до K1), C «K1-гибрид против сильнейшей самостоятельной», D «модель + K1 против модели» (справочно).
Сильнейшая самостоятельная — точная версия, выбранная по М17 dev (run.strongest_dev). p — DM по STAT_CARD (HLN, Бартлетт), p бутстрапа и статус — `stat.final_stat` (оба p Холма < 0,05 — подтверждена). Все числа — из файлов рядов full."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import stats
from models_v2.gl3v.stat import core, final_rows as FR, final_stat as FS, r11_calc as RC
from models_v2.gl3v.t4k1 import io as IO, iofull as IOF, ladder as LD, repdev as RD

PART = (2022, 2023, 2024, 2025)
FAM = {"A": ("K1-гибрид", "базой гибрида (без K1)"), "B": ("база гибрида (без K1)", "сильнейшей самостоятельной"), "C": ("K1-гибрид", "сильнейшей самостоятельной"), "D": ("сильнейшая самостоятельная + K1", "ей же без K1")}
M = 3


def names() -> dict:
    """h -> сильнейшая точная (по именам файлов full на диске)."""
    out = {}
    for h in LD.HS:
        for n in ("HARJ", "HARC", "XGB", "LGBM"):
            if IO.path_of(h, f"X.{n}", "full").exists() and IO.path_of(h, "K1", "full").exists():
                out[h] = n
    return out


def available() -> bool:
    return bool(names())


def fr(key, lnf, tag):
    return [pd.DataFrame({"date": key["date"], "ticker": key["ticker"], "rv": key["y"], "f": np.exp(np.asarray(lnf, float))})]


def frames(u: dict) -> dict:
    key = u["key"]
    return {"B0": fr(key, key["lb0"], "b"), "K1": fr(key, u["lnf"], "k"), "M": [fr(key, a, "m")[0] for a in u["ref"]["lnf0"]], "MK": [fr(key, a, "mk")[0] for a in u["ref"]["lnf"]]}


PAIRS = {"A": ("K1", "B0"), "B": ("B0", "M"), "C": ("K1", "M"), "D": ("MK", "M")}


def rows() -> list:
    out = []
    for h, n in names().items():
        u = IOF.load_full(h, n)
        F = frames(u)
        for fam, (a, b) in PAIRS.items():
            r = FR.compare({"family": fam, "h": h, "model": n}, lambda a=a: F[a], lambda b=b: F[b], h, "full", keep_L=True)
            L = r.pop("_L")
            for w, Lw in (("full", L), ("2022-2025", L[L["year"].isin(PART)].reset_index(drop=True))):
                s = FS.pair_stats(Lw, h)
                mde = RC.mde_pct(Lw, h, s["m17_base"], m=M)
                out.append(dict(family=fam, h=h, model=n, window=w, T=s["T"], m17_new=s["m17_new"], m17_base=s["m17_base"], delta_pct=s["delta_pct"], dm_hln=s["dm_hln"], p1=s["p1"], p_boot=s["p_boot"],
                                ci_lo=s["ci_lo"], ci_hi=s["ci_hi"], mde50_pct=mde["mde50_pct"], mde80_pct=mde["mde80_pct"], mde80_holm_pct=mde["mde80_holm_pct"]))
    df = pd.DataFrame(out)
    for fam in PAIRS:
        for w in ("full", "2022-2025"):
            ix = df.index[(df["family"] == fam) & (df["window"] == w)]
            df.loc[ix, "p_holm"] = stats.holm(df.loc[ix, "p1"].to_numpy(float), M)
            df.loc[ix, "p_boot_holm"] = stats.holm(df.loc[ix, "p_boot"].to_numpy(float), M)
    df["status"] = [FS.status_of(a, b) for a, b in zip(df["p_holm"], df["p_boot_holm"])]
    df["power_note"] = [RC.power_note(d, a, b, p) for d, a, b, p in zip(df["delta_pct"], df["mde50_pct"], df["mde80_pct"], df["p_holm"])]
    return df.sort_values(["family", "window", "h"], ignore_index=True)


def build() -> dict:
    df = rows()
    f = RD.f
    md = ["# K1_FULL — ступень S-K1 на full 2017–2025 (просмотр) и на 2022–2025", "",
          "Статус: **просмотр** (full считается только для принятых R1 на dev; повторного выбора по full нет), исследовательская; окно 2022–2025 — отдельной строкой со своим MDE (решение (131)).",
          "Холм: четыре семейства по три гипотезы (m = 3 — по h), отдельно для full и 2022–2025. Δ — улучшение М17, % (плюс — первое лучше второго); p — DM по STAT_CARD; статус — оба p Холма < 0,05.", ""]
    for fam, (a, b) in FAM.items():
        md += [f"## Семейство {fam}: {a} — сравнение с {b}", "", "| h | модель | окно | T | М17 новый | М17 база | Δ, % | p DM | p Холма | p бутстрапа | p бут. Холма | MDE(0,5), % | MDE(0,8), % | статус |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in df[df["family"] == fam].itertuples():
            md.append(f"| {r.h} | {r.model} | {r.window} | {r.T} | {f(r.m17_new, 5)} | {f(r.m17_base, 5)} | {f(r.delta_pct)} | {r.p1:.2e} | {r.p_holm:.2e} | {r.p_boot:.2e} | {r.p_boot_holm:.2e} | {f(r.mde50_pct)} | {f(r.mde80_pct)} | {r.status} |")
        md.append("")
    md += ["## Мощность окна 2022–2025", "", "| семейство | h | Δ, % | MDE(0,5) | MDE(0,8) | примечание |", "|---|---|---|---|---|---|"]
    md += [f"| {r.family} | {r.h} | {f(r.delta_pct)} | {f(r.mde50_pct)} | {f(r.mde80_pct)} | {r.power_note} |" for r in df[df["window"] == "2022-2025"].itertuples()]
    md += ["", "Строк t⁺ = гэп на full: " + "; ".join(f"h{h}: {int((IOF.load_full(h, n)['g2'] > 0).sum())}" for h, n in names().items()) + ". Строка MGNT 2021-12-29 получает слой по календарю full (на dev он выпадает): dev-часть full ≠ dev-ряду ровно на таких строках."]
    return {"K1_FULL.md": "\n".join(md) + "\n", "K1_FULL.csv": df.to_csv(index=False, float_format="%.10g")}
