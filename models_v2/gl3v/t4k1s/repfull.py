"""Р8d-K1S: отчёт full принятых h — `K1S_FULL.csv`, `K1S_FULL.md`. Full 2017–2025 — **просмотр** (повторного выбора по full нет); строка 2022–2025 — отдельно, со своим MDE.

Семейства (толкование (133), `K1S_CARD.md` разд. 4), в каждом m = 3 (по числу h; Холм по объявленному m, не по числу строк), отдельно для окон full и 2022–2025, блочный бутстрап (`stat.final_stat`):
A «гибрид + K1s против базы гибрида»; **B «гибрид + K1s против модели + K1s»** — основное для утверждения о превосходстве гибрида при K1s; C «база гибрида без K1 против модели без K1» (как в выпуске);
M «гибрид + K1s против модели без K1» — только справочно: смешивает эффект K1 и гибрида, не цитировать как превосходство; D «модель + K1s против модели» — справочно.
Сильнейшая самостоятельная — точная версия, выбранная по М17 dev (`run.strongest_dev`). Защита: `validate_pairs` отказывает, если в основных семействах B, C стороны с разным состоянием K1 (мутант «B с моделью без K1»)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import stats
from models_v2.gl3v.stat import final_rows as FR, final_stat as FS, r11_calc as RC
from models_v2.gl3v.t4k1s import io as IO, ladder as LD
from models_v2.gl3v.t4k1s.repdev import f

PART = (2022, 2023, 2024, 2025)
FAM = {"A": ("гибрид + K1s", "базой гибрида (без K1)"), "B": ("гибрид + K1s", "самостоятельной + K1s (основное)"), "C": ("база гибрида (без K1)", "самостоятельной (без K1)"),
       "M": ("гибрид + K1s", "самостоятельной без K1 (справочно: смешивает эффект K1 и гибрида, не цитировать как превосходство)"), "D": ("самостоятельная + K1s", "ей же без K1 (справочно)")}
PAIRS = {"A": ("K1", "B0"), "B": ("K1", "MK"), "C": ("B0", "M"), "M": ("K1", "M"), "D": ("MK", "M")}
HAS_K1 = {"K1": True, "MK": True, "B0": False, "M": False}      # ряд со слоем K1s или без
MAIN_SAME_K1 = ("B", "C")                                       # основные семейства: у обеих сторон одно и то же состояние K1
M_FAM = 3


class FamilyError(Exception):
    """Семейство собрано не по объявленной схеме (например, B с моделью без K1)."""


def validate_pairs(pairs: dict = None) -> None:
    pairs = PAIRS if pairs is None else pairs
    if set(pairs) != set(FAM):
        raise FamilyError(f"семейства {sorted(pairs)} ≠ объявленным {sorted(FAM)}")
    for fam in MAIN_SAME_K1:
        a, b = pairs[fam]
        if HAS_K1[a] != HAS_K1[b]:
            raise FamilyError(f"семейство {fam}: стороны {a} и {b} с разным состоянием K1 — это смешение эффекта K1 и гибрида")
    if pairs["B"] != ("K1", "MK") or pairs["C"] != ("B0", "M") or pairs["A"] != ("K1", "B0"):
        raise FamilyError("семейства A, B, C собраны не по карточке")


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


def fr(key, lnf):
    return pd.DataFrame({"date": key["date"], "ticker": key["ticker"], "rv": key["y"], "f": np.exp(np.asarray(lnf, float))})


def frames(u: dict) -> dict:
    key = u["key"]
    return {"B0": [fr(key, key["lb0"])], "K1": [fr(key, u["lnf"])], "M": [fr(key, a) for a in u["ref"]["lnf0"]], "MK": [fr(key, a) for a in u["ref"]["lnf"]]}


def check_layer_state(F: dict, g2) -> None:
    """Ряды пар соответствуют состоянию K1: «+K1s» отличается от «без K1» на строках слоя и равен им вне слоя."""
    on = np.asarray(g2) > 0
    for plus, base in (("K1", "B0"), ("MK", "M")):
        if len(F[plus]) != len(F[base]):
            raise FamilyError(f"{plus} и {base}: разное число зёрен")
        for a, b in zip(F[plus], F[base]):
            if not (a["f"].to_numpy()[on] != b["f"].to_numpy()[on]).all() or not np.array_equal(a["f"].to_numpy()[~on], b["f"].to_numpy()[~on]):
                raise FamilyError(f"{plus} против {base}: слой K1s не соответствует строкам гэпа")


def rows() -> list:
    validate_pairs()
    out = []
    for h, n in names().items():
        u = IO.load_full(h, n)
        F = frames(u)
        check_layer_state(F, u["g2"])
        for fam, (a, b) in PAIRS.items():
            r = FR.compare({"family": fam, "h": h, "model": n}, lambda a=a: F[a], lambda b=b: F[b], h, "full", keep_L=True)
            L = r.pop("_L")
            for w, Lw in (("full", L), ("2022-2025", L[L["year"].isin(PART)].reset_index(drop=True))):
                s = FS.pair_stats(Lw, h)
                mde = RC.mde_pct(Lw, h, s["m17_base"], m=M_FAM)
                out.append(dict(family=fam, h=h, model=n, window=w, T=s["T"], m17_new=s["m17_new"], m17_base=s["m17_base"], delta_pct=s["delta_pct"], dm_hln=s["dm_hln"], p1=s["p1"], p_boot=s["p_boot"],
                                ci_lo=s["ci_lo"], ci_hi=s["ci_hi"], mde50_pct=mde["mde50_pct"], mde80_pct=mde["mde80_pct"], mde80_holm_pct=mde["mde80_holm_pct"]))
    return out


def table() -> pd.DataFrame:
    df = pd.DataFrame(rows())
    for fam in PAIRS:
        for w in ("full", "2022-2025"):
            ix = df.index[(df["family"] == fam) & (df["window"] == w)]
            df.loc[ix, "p_holm"] = stats.holm(df.loc[ix, "p1"].to_numpy(float), M_FAM)
            df.loc[ix, "p_boot_holm"] = stats.holm(df.loc[ix, "p_boot"].to_numpy(float), M_FAM)
    df["status"] = [FS.status_of(a, b) for a, b in zip(df["p_holm"], df["p_boot_holm"])]
    df["power_note"] = [RC.power_note(d, a, b, p) for d, a, b, p in zip(df["delta_pct"], df["mde50_pct"], df["mde80_pct"], df["p_holm"])]
    return df.sort_values(["family", "window", "h"], ignore_index=True)


def build() -> dict:
    df = table()
    hs = sorted(names())
    md = ["# K1S_FULL — ступень K1s (строгая замена K1) на full 2017–2025 (просмотр) и на 2022–2025", "",
          "**K1 (по дате рекомендации СД) — дефект PIT, заменён K1s** (толкование (133), `K1_ZAMENA.md`). Прежний `K1_FULL.md` остаётся как «до исправления» и не цитируется.", "",
          "Статус: **просмотр** (full считается только для принятых R1 на dev; повторного выбора по full нет), исследовательская; окно 2022–2025 — отдельной строкой со своим MDE.",
          f"Раскрытие (114): {LD.DISCLOSE}. Full считается для h: {', '.join(f'h{h}' for h in hs)}; h5 (99 строк < 100) и h22 (0 строк) на dev «не исполняются», full для них не считается (порог не менялся).",
          "Холм: пять семейств по три гипотезы (m = 3 — по числу h), отдельно для full и 2022–2025; считается только h из списка выше, остальные h в семействе не заполнены, m не уменьшается. "
          "Δ — улучшение М17, % (плюс — первое лучше второго); p — DM по STAT_CARD; статус — оба p Холма < 0,05.", ""]
    for fam, (a, b) in FAM.items():
        md += [f"## Семейство {fam}: {a} — сравнение с {b}", "", "| h | модель | окно | T | М17 новый | М17 база | Δ, % | p DM | p Холма | p бутстрапа | p бут. Холма | MDE(0,5), % | MDE(0,8), % | статус |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in df[df["family"] == fam].itertuples():
            md.append(f"| {r.h} | {r.model} | {r.window} | {r.T} | {f(r.m17_new, 5)} | {f(r.m17_base, 5)} | {f(r.delta_pct)} | {r.p1:.2e} | {r.p_holm:.2e} | {r.p_boot:.2e} | {r.p_boot_holm:.2e} | {f(r.mde50_pct)} | {f(r.mde80_pct)} | {r.status} |")
        md.append("")
    md += ["## Мощность окна 2022–2025", "", "| семейство | h | Δ, % | MDE(0,5) | MDE(0,8) | примечание |", "|---|---|---|---|---|---|"]
    md += [f"| {r.family} | {r.h} | {f(r.delta_pct)} | {f(r.mde50_pct)} | {f(r.mde80_pct)} | {r.power_note} |" for r in df[df["window"] == "2022-2025"].itertuples()]
    md += ["", "Строк t⁺ = гэп на full: " + "; ".join(f"h{h}: {int((IO.load_full(h, n)['g2'] > 0).sum())}" for h, n in names().items()) + ". Строка MGNT 2021-12-29 получает слой по календарю full (на dev он выпадает): dev-часть full ≠ dev-ряду ровно на таких строках.",
           "Семейство M (K1s-гибрид против модели без K1) смешивает эффект K1 и гибрида и не цитируется как превосходство; превосходство гибрида при K1s — семейство B, без K1 — семейство C."]
    return {"K1S_FULL.md": "\n".join(md) + "\n", "K1S_FULL.csv": df.to_csv(index=False, float_format="%.10g")}
