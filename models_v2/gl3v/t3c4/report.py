"""T3, цикл 4: отчёты C4_DEV.md и C4_FULL.md из рядов и реестра (генератор; числа — только из рядов).

python3 -W ignore -m models_v2.gl3v.t3c4.report --write|--check dev|full   (--check ничего не пишет; неизвестный флаг — rc 2 без записи)
Решения — `post.compare` + `post.r2_pass` (R2 карточки). Счётчики реестра — только строки T3c4.* своей области (класс № 215).
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, reestr
from models_v2.gl3v.t3 import post
from models_v2.gl3v.t3c3.report import CMP_HEAD, _f, _t, cmp_row, table_main, table_years
from models_v2.gl3v.t3c4 import fit

S, DEV_Y, FULL_Y = fit.SEEDS, tuple(range(2017, 2022)), tuple(range(2017, 2026))
NAME = {"NR2": "NR2 (h22): NOES + RG2 против NOES", "SHR": "SHR (h22): сжатие формы F3 против F3", "FS": "FS (h1): отбор 60 признаков против RG4 (K1p)"}


def _rd(n):
    return pd.read_parquet(fit.OUT / f"{n}.parquet")


def _mean(L, pre):
    return L[[f"{pre}{s}" for s in S]].mean(axis=1)


def load(h: int):
    if h == 22:
        fr = {f"NOES{s}": _rd(f"T3c3.NOES.h22.s{s}") for s in S} | {f"NR2{s}": _rd(f"T3c4.NR2.h22.s{s}") for s in S}
        fr |= {"F3": _rd("T3c3.F3.h22.s0"), "NR2av": _rd("T3c4.NR2av.h22.s0"), "SHR": _rd("T3c4.SHR.h22.s0"), "F2": _rd("T3c2.F2.h22.s0"),
               "S0": _rd("T3.S0.h22.s42"), "C1": _rd("T3c2.C1.c2.h22.s0")}
        L = evalq.align(fr)
        L["NOES"], L["NR2"] = _mean(L, "NOES"), _mean(L, "NR2")
    else:
        fr = {f"RG4{s}": _rd(f"T3c2.RG4.h1.s{s}") for s in S} | {f"FS{s}": _rd(f"T3c4.FS.h1.s{s}") for s in S}
        fr |= {"F2": _rd("T3c2.F2.h1.s0"), "FSav": _rd("T3c4.FSav.h1.s0"), "S0": _rd("T3.S0.h1.s42"), "C1": _rd("T3c2.C1.c2.h1.s0")}
        L = evalq.align(fr)
        L["RG4"], L["FS"] = _mean(L, "RG4"), _mean(L, "FS")
    return L, fr


def decide(step: str, fr: dict):
    h = 1 if step == "FS" else 22
    base, cand = {"NR2": ("NOES", "NR2"), "FS": ("RG4", "FS"), "SHR": (None, None)}[step]
    if step == "SHR":
        m = post.compare({0: fr["F3"]}, {0: fr["SHR"]}, h)
    else:
        m = post.compare({s: fr[f"{base}{s}"] for s in S}, {s: fr[f"{cand}{s}"] for s in S}, h)
    conds = [("(а) эффект ≥ 1,0 %", f"{m['gain_pct']:+.2f} %", m["gain_pct"] >= 1.0),
             ("(б) лет лучше ≥ 3 и худший год ≥ −5 %", f"{m['years_better']} из 5, худший {m['worst_year_pct']:+.2f} %", m["years_better"] >= 3 and m["worst_year_pct"] >= -5.0),
             ("(в) бумаг лучше ≥ 10 из 17", f"{m['tickers_better']}", m["tickers_better"] >= 10),
             ("(г) DM NW p1 < 0,10", _f(m["dm_nw_p1"], 4), m["dm_nw_p1"] < 0.10)]
    if m["seeds_all_better"] is not None:
        conds.append(("(д) лучше на каждом из 3 зёрен", str(m["seeds_all_better"]), bool(m["seeds_all_better"])))
    return m, post.r2_pass(m), conds


def accepted() -> dict:
    out = {}
    for h, steps in ((22, ("NR2", "SHR")), (1, ("FS",))):
        _, fr = load(h)
        out.update({s: decide(s, fr)[1] for s in steps})
    return out


def counts(scope):
    rows = [r for r in reestr.read() if r["id"].startswith("T3c4.") and r["scope"] == scope]
    return sum(r["kind"] == "reg" for r in rows), sum(r["kind"] == "res" for r in rows)


def build_dev() -> str:
    reg, res = counts("dev")
    meta = json.loads((fit.OUT / "T3c4.FS.h1.s42.json").read_text())
    out = ["# C4_DEV — T3 (LightGBM), цикл 4, dev 2017–2021: h = 22 (NR2, SHR) и h = 1 (FS)", "",
           "Статус: исследовательский результат; dev 2017–2021 (строго t⁺ ≤ 31.12.2021) — «потолок». Раскрытие: гипотезы из анализа остатков на dev, **dev просмотрен до регистрации** (`C4_CARD.md` §1). "
           f"Карточка `C4_CARD.md`; регистрация до счёта; строки реестра T3c4.* области dev: reg {reg}, res {res}. Код ряда sha `{meta['code_sha'][:12]}`, данные sha `{meta['data_sha'][:12]}`, "
           f"lightgbm {meta['lightgbm']}. Ряды `data/regen/gl3v/T3/T3c4.*`. М17 и D1 — отдельными столбцами.", ""]
    for h, steps, names, lab, base in (
            (22, ("NR2", "SHR"), ["F3", "NR2av", "SHR", "F2", "NOES", "NR2", "S0", "C1"],
             {"F3": "F3 = NOES, геом. среднее (итог цикла 3, база)", "NR2av": "NR2av = геом. среднее зёрен NR2", "SHR": "SHR = сжатие формы F3", "F2": "F2 (итог цикла 2)",
              "NOES": "NOES, среднее потерь 3 зёрен", "NR2": "NR2, среднее потерь 3 зёрен", "S0": "S0 (dart, воспроизведение)", "C1": "к1 цикла 2"}, "F3"),
            (1, ("FS",), ["F2", "FSav", "RG4", "FS", "S0", "C1"],
             {"F2": "F2 = RG4 + AV (итог цикла 2, база)", "FSav": "FSav = геом. среднее зёрен FS", "RG4": "RG4 (K1p), среднее потерь 3 зёрен",
              "FS": "FS (K1p), среднее потерь 3 зёрен", "S0": "S0 (dart, воспроизведение)", "C1": "к1 цикла 2"}, "F2")):
        L, fr = load(h)
        out += [f"## h = {h}", ""]
        for st in steps:
            m, ok, conds = decide(st, fr)
            out += [f"### {NAME[st]}", ""] + _t(CMP_HEAD, [cmp_row(NAME[st], m)]) + [""]
            out += _t(["условие R2", "значение", "выполнено"], [[c, v, "да" if p else "нет"] for c, v, p in conds]) + [""]
            out += [f"**Решение: {'ПРИНЯТА' if ok else 'ОТКЛОНЕНА'}** (`post.r2_pass`; порог не двигается, R7). " + ("Full — считать." if ok else "Full не считается."), ""]
        tab, _ = table_main(L, names, lab, DEV_Y, base)
        tab = [ln.replace("(итог цикла 2)", f"(база таблицы: {base})") for ln in tab]  # подпись общего помощника t3c3 — «итог цикла 2» — здесь неверна
        out += ["### М17 и D1 dev", ""] + tab + ["", "### По годам: средний QLIKE года / М17 года", ""] + table_years(L, names, lab, DEV_Y) + [""]
        if h == 22:
            b = fr["SHR"].merge(fr["F3"], on=["date", "ticker"], suffixes=("", "_b"))
            out += [f"Среднее |ln(F'/F)| у SHR: {float(np.abs(np.log(b['f'] / b['f_b'])).mean()):.4f} (диагностика сжатия).", ""]
    dec = {s: decide(s, load(1 if s == "FS" else 22)[1])[0] for s in ("NR2", "SHR", "FS")}
    out += ["## Итог цикла 4 и следующая гипотеза", "",
            f"Принятых ступеней: {sum(accepted().values())} из 3 (R2). Эффекты на D1 dev: NR2 {dec['NR2']['gain_pct']:+.2f} %, SHR {dec['SHR']['gain_pct']:+.2f} %, FS {dec['FS']['gain_pct']:+.2f} %. "
            "Состояние не меняется: h = 22 — F3, h = 1 — итог цикла 2 (dev) / F1 (full, текущий), h = 5 — КЛ4. «Почти прошла» не принимается (R7).",
            "Гипотеза G1 опровергнута: усиление регуляризации (RG2) без остановки ухудшает 2020–2021 (режимные годы) — переразброс формы не лечится жёсткостью листьев. "
            "SHR уменьшает потери в 2018–2021, но хуже в 2017 (мало закрытых пар) и не проходит (б), (в), (г). "
            "Следующая содержательная гипотеза (цикл 5, ждёт решения; не запускалась): режимные годы требуют адаптивности, а не сжатия — кусочно-линейные листья (`linear_tree`) по лагам RV "
            "позволяют экстраполяцию за диапазон обучения; dev-прокси — 2020 и 2021. Если эффект есть, он нужен прежде всего на 2022 (full), чего dev проверить не может.", "",
            "## Не делалось", "h = 5 (цель достигнута калибровкой КЛ4, `KAL.md`); плато и к2 цикла 4; сетки HP; данные ≥ 2022 на этом этапе.", ""]
    return "\n".join(out)


def build_full() -> str:
    """Full — только для принятых ступеней (карточка разд. 3). Принятых нет — отчёт фиксирует это; при принятой ступени генератор отказывает, пока не добавлена таблица full."""
    acc = accepted()
    if any(acc.values()):
        raise SystemExit(f"принятые ступени {[k for k, v in acc.items() if v]}: таблица full ещё не реализована в генераторе")
    rows = [[NAME[k], "ОТКЛОНЕНА (R2, dev)", "full не считался"] for k in ("NR2", "SHR", "FS")]
    return "\n".join(["# C4_FULL — T3 (LightGBM), цикл 4: full 2017–2025 не считался", "",
                      "Правило карточки (разд. 3): full — только для принятых ступеней. На dev по R2 не принята ни одна ступень (`C4_DEV.md`), поэтому ряды `T3c4.*.full` не регистрировались и не считались; "
                      "данные ≥ 2022 в цикле 4 не читались. Текущие значения М17 full остаются прежними: h = 1 0,384 (F1, K1p), h = 5 0,847 (с КЛ4 0,768), h = 22 0,928 (F3).", ""] + _t(["ступень", "решение", "full"], rows) + [""])


BUILD = {"dev": build_dev, "full": build_full}
PATH = {"dev": fit.DOC / "C4_DEV.md", "full": fit.DOC / "C4_FULL.md"}


def main(a: list) -> int:
    if len(a) == 2 and a[0] in ("--write", "--check") and a[1] in BUILD:
        text = BUILD[a[1]]()
        if a[0] == "--write":
            PATH[a[1]].write_text(text)
            print(f"записан {PATH[a[1]].name}")
            return 0
        same = PATH[a[1]].exists() and PATH[a[1]].read_text() == text
        print(f"{PATH[a[1]].name}: " + ("совпадает с пересборкой" if same else "РАСХОДИТСЯ с пересборкой"))
        return 0 if same else 1
    print("python3 -m models_v2.gl3v.t3c4.report --write|--check dev|full")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
