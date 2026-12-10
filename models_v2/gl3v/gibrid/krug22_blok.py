"""Блок чисел отчёта круга 22 (К25, Z49): шесть чисел и сводки из записанных таблиц `docs/plany/gibrid/krug_22/*.csv`; блок между метками в `OTCHET.md` пересобирается кодом, строки не шире 60 знаков."""
from __future__ import annotations

import textwrap

import numpy as np
import pandas as pd

from .krug1 import GOR
from .krug22_tabl import BEZ, IMYA, KONTROL, NAZV, SLOI, SPRAV
from .krug7_tabl import _status

OTCHET, METKA_OT, METKA_DO, SHIRINA = "OTCHET.md", "<!-- CHISLA:k22 -->", "<!-- /CHISLA:k22 -->", 60
PER_IMYA = {"full": "full", "T2019": "т2019", "full_bez2022": "б.2022"}


def _f(x, fmt: str) -> str:
    return "—" if x != x else format(x, fmt)


def _est(r: pd.DataFrame, k: str) -> bool:
    return bool((r["pravilo"] == k).any())


def shest_chisel(out_t) -> str:
    """Шесть чисел Г21, слоёв, контролей, справочных вариантов и Г22 (цель / факт / отклонение / к Г21 / к лучшей / статус) и без 2022 — из записанного `REZ.csv`."""
    r, s = pd.read_csv(out_t / "REZ.csv"), []
    for imya in ("G21", *[x for l in SLOI for x in (IMYA[l], KONTROL[l])], *SPRAV.values(), "G22", *[k for k in ("G22r", "S22r") if _est(r, k)]):
        g = r[r["pravilo"] == imya]
        s.append(f"{imya}: Число        Цель   Факт     Откл.   К Г21   К лучш.  Статус")
        for per in ("full", "T2019", "full_bez2022"):
            for h in GOR:
                x = g[(g["h"] == h) & (g["period"] == per)].iloc[0]
                o = r[(r["pravilo"] == "G21") & (r["h"] == h) & (r["period"] == per)].iloc[0]["m17"]
                cel = f"{x['cel']:.3f}" if x["cel"] == x["cel"] else "  —  "
                s.append(f"h{h:<2} {per:<12} {cel}  {x['m17']:.6f} {x['ot_celi_pct'] if x['cel'] == x['cel'] else float('nan'):+6.1f} % {100 * (x['m17'] / o - 1):+6.2f} % {x['ot_luchshej_pct']:+6.2f} %  {_status(x)}")
    return "\n".join(s)


def _shest(r: pd.DataFrame, imya: str) -> list:
    L = ["", f"{imya}: h период цель  факт     откл.  к Г21"]
    for per in PER_IMYA:
        for h in GOR:
            x = r[(r["pravilo"] == imya) & (r["h"] == h) & (r["period"] == per)].iloc[0]
            o = r[(r["pravilo"] == "G21") & (r["h"] == h) & (r["period"] == per)].iloc[0]["m17"]
            L.append(f"h{h:<2} {PER_IMYA[per]:<6} {_f(x['cel'], '.3f'):>5} {x['m17']:.6f} {_f(x['ot_celi_pct'], '+5.1f'):>6}% {100 * (x['m17'] / o - 1):+6.2f}%")
    return L


def _sohranenie(s: pd.DataFrame) -> list:
    """Сколько выигрыша варианта без условия сохраняет условие (приращение слоя / приращение варианта, full) и что с тестом 2019 (приращение слоя / варианта без условия)."""
    L = ["", "Условие против варианта без условия (приращение М17 к Г21;", "доля — при выигрыше варианта без условия больше 0,001):", "слой  h  full усл/без     доля   т2019 усл/без"]
    for l in SLOI:
        for h in GOR:
            p = lambda ryad, per: s[(s["ryad"] == ryad) & (s["h"] == h) & (s["period"] == per)].iloc[0]["prirashchenie"]
            i = SPRAV[BEZ[l]]
            a, b, ta, tb = p(IMYA[l], "full"), p(i, "full"), p(IMYA[l], "T2019"), p(i, "T2019")
            L.append(f"{NAZV[l]:<5} {h:<2} {a:+.5f}/{b:+.5f} {_f(a / b if b < -1e-3 else np.nan, '5.0%')} {ta:+.5f}/{tb:+.5f}")
    return L


def _uslovie(u0: pd.DataFrame) -> list:
    u = u0[u0["panel"] == "full"]
    t = u0[u0["panel"] == "T2019"]
    L = ["", "Панель т2019 (решение принимается на ней), 2019 год:", "слой h дат с широтой ≥ 0,5 / строк слоя / без усл."]
    L += [f"{x.sloj:<5} {x.h:<2} {int(x.n_dat_shirota):>3} {int(x.n_srab):>6} {int(x.n_srab_bez):>6}" for x in t.itertuples()]
    L +=["", "Широта ≥ 0,5: дат / строк слоя / без усл. / насыщение"]
    for l in (*SLOI, "oh", "rs"):
        for h in GOR:
            m = u[(u["sloj"] == NAZV[l]) & (u["h"] == h)]
            nas = l in ("ohsh", "ohn", "oh")
            L += [f"{NAZV[l]} h{h} год: дат  слой / без усл." + (" / нас. / нас.+x>τ" if nas else ""),
                  *[f"  {int(x.god)} {int(x.n_dat_shirota):>4} {int(x.n_srab):>6} {int(x.n_srab_bez):>6}" + (f" {int(x.n_nas):>5} {int(x.n_nas_hvost):>5}" if nas else "") for x in m[m["god"] > 0].itertuples()],
                  "  всего " + " ".join(str(int(m[m["god"] == 0].iloc[0][c])) for c in (("n_dat_shirota", "n_srab", "n_srab_bez") + (("n_nas", "n_nas_hvost") if nas else ())))]
    for l in SLOI:
        for god in (2019, 2020, 2022):
            for h in GOR:
                x = u[(u["sloj"] == NAZV[l]) & (u["h"] == h) & (u["god"] == god)].iloc[0]
                for nm, c in (("широта ≥ 0,5", "daty_shirota"), ("слой сработал", "daty_srab")):
                    t = x[c] if isinstance(x[c], str) and x[c] else "нет"
                    L += textwrap.wrap(f"{NAZV[l]} h{h} {god}, {nm}: {t}", SHIRINA, subsequent_indent="  ")
    return L


def blok(out_t) -> str:
    """Блок чисел отчёта из записанных таблиц: принятие слоёв, приращения к Г21, шесть чисел, доля сохранённого выигрыша, условия по годам, даты срабатывания 2019, 2020 и 2022, значимость против HAR-J, 2026 год."""
    r, s, u, z, p = (pd.read_csv(out_t / f"{k}.csv") for k in ("REZ", "SLOI", "USLOVIYA", "ZNACH", "PERIOD_2026"))
    L = []
    for l in SLOI:
        x = s[(s["ryad"] == IMYA[l]) & (s["h"] == 1) & (s["period"] == "full")].iloc[0]
        L += [f"{NAZV[l]} (правило К25, У-15): " + x["prinyat"], *textwrap.wrap("Причина: " + x["prichina"], SHIRINA)]
    L += textwrap.wrap(s[s["ryad"] == "G22"].iloc[0]["prichina"], SHIRINA) + ["", "Приращение М17 к Г21 (минус — ниже основы)", "h   ряд      full       б.2022     т2019"]
    ryady = [(x, n) for l in SLOI for x, n in ((IMYA[l], NAZV[l]), (KONTROL[l], NAZV[l] + " к."))] + [(SPRAV[i], NAZV[i] + " без") for i in SPRAV] + [("G22", "Г22")] + [(k, n) for k, n in (("G22r", "Г22р"), ("S22r", "С22р")) if (s["ryad"] == k).any()]
    for h in GOR:
        for ryad, nm in ryady:
            v = [s[(s["h"] == h) & (s["ryad"] == ryad) & (s["period"] == per)].iloc[0]["prirashchenie"] for per in ("full", "full_bez2022", "T2019")]
            L.append(f"h{h:<2} {nm:<8} " + " ".join(f"{x:+.6f}" for x in v))
    for imya in ("G21", *IMYA.values(), *SPRAV.values(), "G22", *[k for k in ("G22r", "S22r") if _est(r, k)]):
        L += _shest(r, imya)
    L += _sohranenie(s) + _uslovie(u)
    imena = ("G21", *IMYA.values(), "G22", *[k for k in ("G22r", "S22r") if (z["pravilo"] == k).any()], *[f"{x}_vs_G21" for x in (*IMYA.values(), "G22") if (z["pravilo"] == f"{x}_vs_G21").any()])
    L += ["", "Против HAR-J (У-08, full) и пары против Г21:", "p двусторонний / HLN / Холм 3"]
    for h in GOR:
        for imya in imena:
            x = z[(z["pravilo"] == imya) & (z["period"] == "full") & (z["h"] == h)].iloc[0]
            L.append(f"h{h:<2} {imya:<16} {x['p2']:.4f} {x['p2_hln']:.4f} {x['p2_holm3']:.4f}")
    L += ["", "05.01–03.02.2026 (пул 2026), М17:", "Г21 / Ох-ш / Ох-н / Рс-ш / Г22"]
    for h in GOR:
        x = [p[(p["h"] == h) & (p["pul"] == "urezannyj") & (p["srez"] == "2026_yan_fev") & (p["ryad"] == k)].iloc[0]["m17"] for k in ("G21", *IMYA.values(), "G22")]
        L.append(f"h{h:<2} " + " ".join(f"{v:.6f}" for v in x))
    return "\n".join(L)


def obnovit_otchet(out_t) -> None:
    """Пересобирает блок между метками в `OTCHET.md` из записанных таблиц; нет файла или меток — `FileNotFoundError`."""
    f = out_t / OTCHET
    if not f.exists() or METKA_OT not in f.read_text() or METKA_DO not in f.read_text():
        raise FileNotFoundError(f"{f}: нет файла или меток блока чисел")
    t = f.read_text()
    f.write_text(t[: t.index(METKA_OT) + len(METKA_OT)] + "\n```\n" + blok(out_t) + "\n```\n" + t[t.index(METKA_DO):])
