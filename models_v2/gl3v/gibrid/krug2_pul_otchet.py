"""Таблицы для OTCHET.md листа П (ширина ≤ 60 знаков) — из записанных `krug_2/pul/*.csv`; сверка чисел отчёта с таблицами."""
from __future__ import annotations

import re

import pandas as pd

from . import pravila_p as PP, puti

OUT_T = puti.REPO / "docs/plany/gibrid/krug_2/pul"
PER = {"full": "full", "full_bez2022": "без2022", "T2019": "т2019"}


def _csv(name: str) -> pd.DataFrame:
    return pd.read_csv(OUT_T / f"{name}.csv")


def _p(x) -> str:
    return "" if pd.isna(x) else (f"{x:.4f}" if x >= 1e-3 else f"{x:.1e}")


def shest_chisel(m: pd.DataFrame) -> list:
    L = ["Число       Цель   Факт     Откл.     Статус"]
    for per in ("full", "T2019"):
        for x in m[m["period"] == per].itertuples():
            L.append(f"h{x.h:<2} {PER[per]:<7} {x.cel:.3f}  {x.m17:.6f} {x.ot_celi_pct:+5.1f} %  {'взята' if x.m17 <= x.cel else 'не взята'}")
    return L


def k_osnove_i_luchshej(m: pd.DataFrame) -> list:
    L = ["К основе A2:", "Число        Основа    P_мета    Откл."]
    L += [f"h{x.h:<2} {PER[x.period]:<8} {x.m17_osnovy:.6f}  {x.m17:.6f} {x.ot_osnovy_pct:+6.2f} %" for x in m.itertuples()]
    L += ["", "К лучшей базовой компоненте:", "Число        Лучшая  М17 лучш.  Откл."]
    L += [f"h{x.h:<2} {PER[x.period]:<8} {x.luchshaya:<5}  {x.m17_luchshej:.6f} {x.ot_luchshej_pct:+6.2f} %  {'ниже' if x.m17 < x.m17_luchshej else 'выше'}" for x in m.itertuples()]
    return L


def vse_pravila(r: pd.DataFrame) -> list:
    L = []
    for per in ("full", "T2019"):
        L += [f"{PER[per]}: М17      h1        h5        h22"]
        t = r[r["period"] == per].pivot(index="pravilo", columns="h", values="m17")
        L += [f"{p:<13}{t.loc[p, 1]:.6f}  {t.loc[p, 5]:.6f}  {t.loc[p, 22]:.6f}" for p in PP.IMENA + [PP.META]] + [""]
    return L[:-1]


def znachimost(z: pd.DataFrame) -> list:
    L = ["Срез        p дв.   p од.   HLN дв. Холм 3 Холм 9"]
    for x in z[z["pravilo"] == PP.META].itertuples():
        L.append(f"h{x.h:<2} {PER[x.period]:<8}{_p(x.p2):<8}{_p(x.p1):<8}{_p(x.p2_hln):<8}{_p(x.p2_holm3):<7}{_p(x.p2_holm9)}")
    return L


def luchshie(lu: pd.DataFrame) -> list:
    L = ["Срез        Правило       М17      К осн.  К лучш."]
    L += [f"h{x.h:<2} {PER[x.period]:<8}{x.pravilo:<13} {x.m17:.6f} {x.ot_osnovy_pct:+5.1f}% {x.ot_luchshej_pct:+5.1f}%" for x in lu.itertuples()]
    return L


def bez_odnoj(b: pd.DataFrame, h: int) -> list:
    f, t = b[(b["h"] == h) & (b["period"] == "full")].set_index("komponenta"), b[(b["h"] == h) & (b["period"] == "T2019")].set_index("komponenta")
    L = [f"h{h}: Компонента      Вес    Δ full     Δ т2019"]
    for c in f.index:
        d19 = f"{t.loc[c, 'delta']:+.6f}" if c in t.index else "нет ряда"
        L.append(f"{c:<16} {f.loc[c, 'ves_sredn']:.3f} {f.loc[c, 'delta']:+.6f} {d19}")
    return L


def vklad_dat(v: pd.DataFrame, h: int) -> list:
    x = v[(v["h"] == h) & (v["ryad"] == PP.META)].head(10)
    return [f"h{h}: Дата        Вклад    Доля"] + [f"{r.data}  {r.vklad:.6f} {100 * r.dolya:5.2f} %" for r in x.itertuples()]


def po_godam(g: pd.DataFrame) -> list:
    y = g[(g["mes"] == 0) & g["ryad"].isin(["f_P_meta", "f_A2"])].pivot_table(index="god", columns=["h", "ryad"], values="vklad")
    L = ["Год    h1       h5       h22   (P_мета − A2, вклад в М17)"]
    L += [f"{god}  " + " ".join(f"{y.loc[god, (h, 'f_P_meta')] - y.loc[god, (h, 'f_A2')]:+.4f}" for h in (1, 5, 22)) for god in y.index]
    L.append("сумма " + " ".join(f"{(y[(h, 'f_P_meta')] - y[(h, 'f_A2')]).sum():+.4f}" for h in (1, 5, 22)))
    return L


def vybor_meta(s: pd.DataFrame) -> list:
    m = s[["h", "period", "mesyac", "vybor_meta"]].drop_duplicates()
    L = []
    for per in ("full", "T2019"):
        t = m[m["period"] == per].groupby(["vybor_meta", "h"]).size().unstack(1).fillna(0).astype(int)
        L += [f"{PER[per]}: месяцев  h1  h5  h22"] + [f"{p:<13}{t.loc[p].get(1, 0):>3} {t.loc[p].get(5, 0):>3} {t.loc[p].get(22, 0):>4}" for p in t.index] + [""]
    return L[:-1]


def tablicy() -> str:
    r, z = _csv("REZ"), _csv("ZNACH")
    m = r[r["pravilo"] == PP.META]
    b, v, g, s = _csv("BEZ_ODNOJ"), _csv("VKLAD_DATY"), _csv("VKLAD_GOD_MES"), _csv("VESA")
    blocks = [shest_chisel(m), k_osnove_i_luchshej(m), vse_pravila(r), znachimost(z), luchshie(_csv("LUCHSHIE"))]
    blocks += [bez_odnoj(b, h) for h in (1, 5, 22)] + [vklad_dat(v, h) for h in (5, 22)] + [po_godam(g), vybor_meta(s)]
    return "\n\n".join("\n".join(x) for x in blocks)


def sverka_otcheta() -> list:
    """Числа с шестью знаками в OTCHET.md, которых нет в таблицах листа (после округления до шести знаков): пустой список — все из таблиц."""
    chisla = set()
    for f in OUT_T.glob("*.csv"):
        d = pd.read_csv(f)
        for c in d.select_dtypes("number"):
            chisla |= {f"{abs(x):.6f}" for x in d[c].dropna()}
    t = (OUT_T / "OTCHET.md").read_text(encoding="utf-8")
    return sorted({m for m in re.findall(r"(?<![\d.])\d\.\d{6}(?!\d)", t)} - chisla)
