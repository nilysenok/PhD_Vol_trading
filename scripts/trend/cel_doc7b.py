"""Т-004, Л25: вспомогательные разделы CEL_KRUG7.md — основы без ансамбля рядом с точками семейств, эффект ансамбля (волатильность портфеля, просадка портфеля, Шарп, доходность против основы
или среднего по членам набора), сводка по семействам и наборам, сравнение AG с AD (E2) и AE. Всё считается из реестра и `cel/vol_krug7.json`; ничего не печатается руками."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_doc as DOC  # noqa: E402
import cel_grid7 as G7  # noqa: E402

ENS = ("AD", "AE", "AG")


def stem(name):
    return name.split("+")[0]


def components(pt):
    """Имена одиночных точек, с которыми сравнивается точка ансамбля: AD — её основа (одно окно 63); AE, AG — члены набора параметров при том же N (окно 63)."""
    if pt.fam == "AD":
        return [pt.base]
    return G7.member_names(pt.strat, pt.pset, pt.o("top"))


def ag_parts(pt):
    """Для AG: (AD с окнами E2 на основе AG, AE того же набора параметров) при том же N."""
    n, base = pt.o("top"), pt.base.split("+")[0]
    return f"{base}+ew{G7.wname(G7.WSETS['E2'])}top{n}wNu", f"{G7.ae_stem(pt.strat, pt.pset)}+lm63top{n}wNu"


def refs_of(pt):
    """Имена строк «рядом» для точки семейства: основа или члены набора; у AG — ещё AD (E2) и AE; у AF — основа."""
    if pt.fam == "AF":
        return [pt.base]
    if pt.fam == "AG":
        return [*components(pt), *ag_parts(pt)]
    return components(pt)


def family_order(d):
    """Точки семейства в порядке «основа / набор → число бумаг → номер»: рядом точки одного N."""
    return d.assign(_s=[stem(n) for n in d["name"]], _n=[G7.all_by_name7()[n].o("top") for n in d["name"]]).sort_values(["_s", "_n", "num"])


def family_rows(df, fam, row, allp=None):
    """Строки таблицы семейства: перед точками одного (основа / набор, N) — строки основ (один раз), затем сами точки; `row(r, ref)` формирует строку."""
    allp = allp or G7.all_by_name7()
    by, seen, rows = {r["name"]: r for _, r in df.iterrows()}, set(), []
    for _, r in family_order(df[(df["krug"] == 7) & (df["fam"] == fam)]).iterrows():
        for ref in refs_of(allp[r["name"]]):
            if ref not in seen and ref in by:
                seen.add(ref)
                rows.append(row(by[ref], True))
        rows.append(row(r, False))
    return rows


def metrics(df_by, vol, name):
    r = df_by[name]
    return {"vol": vol.get(name, np.nan), "dd": r["dd_port"], "sharpe": r["sharpe"], "ret": r["ret"]}


def effect(df, vol, pt):
    """Метрики точки ансамбля и эталона (AD — основа; AE, AG — среднее по членам набора параметров при окне 63), число членов, которых точка превосходит по Шарпу."""
    by = {r["name"]: r for _, r in df.iterrows()}
    me = metrics(by, vol, pt.name)
    mem = [metrics(by, vol, n) for n in components(pt)]
    ref = {k: float(np.mean([m[k] for m in mem])) for k in me}
    return me, ref, sum(me["sharpe"] > m["sharpe"] for m in mem), len(mem)


def effect_rows(df, vol, fam):
    allp, out = G7.all_by_name7(), []
    for _, r in family_order(df[(df["krug"] == 7) & (df["fam"] == fam)]).iterrows():
        me, ref, beat, n = effect(df, vol, allp[r["name"]])
        out.append([r["name"], f"{me['vol']:.2f} / {ref['vol']:.2f}", f"{100 * (me['vol'] / ref['vol'] - 1):+.1f}", f"{me['dd']:.1f} / {ref['dd']:.1f}", f"{me['dd'] - ref['dd']:+.1f}",
                    f"{me['sharpe']:.3f} / {ref['sharpe']:.3f}", f"{me['sharpe'] - ref['sharpe']:+.3f}", f"{me['ret']:.2f} / {ref['ret']:.2f}", f"{me['ret'] - ref['ret']:+.2f}", f"{beat} из {n}"])
    return out


EFFECT_HEAD = ["точка", "вол. портф. %/год (точка / эталон)", "Δ вол. %", "просадка портфеля % (точка / эталон)", "Δ п.п.", "Шарп (точка / эталон)", "Δ Шарп", "дох. %/год (точка / эталон)", "Δ п.п.",
               "лучше членов по Шарпу"]


def summary_rows(df, vol):
    """По семействам ансамблей и наборам окон / параметров: число точек, у скольких ниже волатильность, меньше по модулю просадка портфеля, выше Шарп и доходность; медианные изменения."""
    allp, rows = G7.all_by_name7(), []
    d = df[(df["krug"] == 7) & df["fam"].isin(ENS)]
    for (fam, strat, grp), g in d.groupby([d["fam"], d["strat"], [allp[n].pset or G7.wname(allp[n].wins) for n in d["name"]]]):
        eff = [effect(df, vol, allp[n]) for n in g["name"]]
        dv = np.array([100 * (e[0]["vol"] / e[1]["vol"] - 1) for e in eff])
        dd = np.array([e[0]["dd"] - e[1]["dd"] for e in eff])
        ds = np.array([e[0]["sharpe"] - e[1]["sharpe"] for e in eff])
        dr = np.array([e[0]["ret"] - e[1]["ret"] for e in eff])
        rows.append([fam, strat, grp, len(g), int((dv < 0).sum()), int((dd > 0).sum()), int((ds > 0).sum()), int((dr > 0).sum()), f"{np.median(dv):+.1f}", f"{np.median(dd):+.1f}",
                     f"{np.median(ds):+.3f}", f"{np.median(dr):+.2f}"])
    return rows


SUMMARY_HEAD = ["семейство", "стратегия", "набор окон / параметров", "точек", "вол. ниже", "просадка портфеля меньше", "Шарп выше", "доходность выше", "медиана Δ вол. %",
                "медиана Δ просадки п.п.", "медиана Δ Шарпа", "медиана Δ доходности п.п."]


def ag_rows(df, vol):
    """AG рядом со своими составляющими при том же N: AD (E2) на основе AG, AE того же набора параметров, одиночная основа."""
    by, allp, rows = {r["name"]: r for _, r in df.iterrows()}, G7.all_by_name7(), []
    for _, r in df[(df["krug"] == 7) & (df["fam"] == "AG")].iterrows():
        ad, ae = ag_parts(allp[r["name"]])
        for lab, n in (("AG", r["name"]), ("AD (E2)", ad), ("AE", ae), ("одиночная основа", allp[r["name"]].base)):
            m = metrics(by, vol, n)
            rows.append([r["name"] if lab == "AG" else "", lab, f"{m['vol']:.2f}", f"{m['dd']:.1f}", f"{m['sharpe']:.3f}", f"{m['ret']:.2f}"])
    return rows


def effect_text(df, vol):
    out = ["## Эффект ансамбля: разброс, просадка портфеля, Шарп и доходность против эталона", "",
           "Эталон: AD — основа без ансамбля (одно окно 63 при том же N); AE и AG — среднее по членам набора параметров при окне 63 (каждый член — одиночная точка кругов 4 и 6). "
           "Волатильность — годовая, портфель 1/17 после комиссии (`cel/vol_krug7.json`); просадка портфеля — `dd_port`.", "",
           DOC.table(SUMMARY_HEAD, summary_rows(df, vol)), ""]
    for fam in ENS:
        out += [f"### {fam}: по точкам", "", DOC.table(EFFECT_HEAD, effect_rows(df, vol, fam)), ""]
    out += ["### AG рядом с AD (E2), AE и одиночной основой (то же N)", "", DOC.table(["AG", "ряд", "вол. портф. %/год", "просадка портфеля %", "Шарп", "дох. %/год"], ag_rows(df, vol)), ""]
    return out
