"""Блок чисел отчёта круга 21 (К24, Z48): шесть чисел и сводки из записанных таблиц `docs/plany/gibrid/krug_21/*.csv`; блок между метками в `OTCHET.md` пересобирается кодом, строки не шире 60 знаков."""
from __future__ import annotations

import textwrap

import numpy as np
import pandas as pd

from .krug1 import GOR
from .krug21_tabl import IMYA, ISHODNYE, KONTROL, NAZV, NAZV_ISH, SLOI
from .krug7_tabl import _status

OTCHET, METKA_OT, METKA_DO, SHIRINA = "OTCHET.md", "<!-- CHISLA:k21 -->", "<!-- /CHISLA:k21 -->", 60
PER_IMYA = {"full": "full", "T2019": "т2019", "full_bez2022": "б.2022"}


def _f(x, fmt: str) -> str:
    return "—" if x != x else format(x, fmt)


def shest_chisel(out_t) -> str:
    """Шесть чисел Г19д, слоёв, исходных слоёв и Г21 (цель / факт / отклонение / к Г19д / к лучшей / статус) и без 2022 — из записанного `REZ.csv`."""
    r, s = pd.read_csv(out_t / "REZ.csv"), []
    for imya in ("G19d", *[x for l in SLOI for x in (IMYA[l], KONTROL[l])], *ISHODNYE.values(), "G21"):
        g = r[r["pravilo"] == imya]
        s.append(f"{imya}: Число        Цель   Факт     Откл.   К Г19д   К лучш.  Статус")
        for per in ("full", "T2019", "full_bez2022"):
            for h in GOR:
                x = g[(g["h"] == h) & (g["period"] == per)].iloc[0]
                o = r[(r["pravilo"] == "G19d") & (r["h"] == h) & (r["period"] == per)].iloc[0]["m17"]
                cel = f"{x['cel']:.3f}" if x["cel"] == x["cel"] else "  —  "
                s.append(f"h{h:<2} {per:<12} {cel}  {x['m17']:.6f} {x['ot_celi_pct'] if x['cel'] == x['cel'] else float('nan'):+6.1f} % {100 * (x['m17'] / o - 1):+6.2f} % {x['ot_luchshej_pct']:+6.2f} %  {_status(x)}")
    return "\n".join(s)


def _shest(r: pd.DataFrame, imya: str) -> list:
    L = ["", f"{imya}: h период цель  факт     откл.  к Г19д"]
    for per in PER_IMYA:
        for h in GOR:
            x = r[(r["pravilo"] == imya) & (r["h"] == h) & (r["period"] == per)].iloc[0]
            o = r[(r["pravilo"] == "G19d") & (r["h"] == h) & (r["period"] == per)].iloc[0]["m17"]
            L.append(f"h{h:<2} {PER_IMYA[per]:<6} {_f(x['cel'], '.3f'):>5} {x['m17']:.6f} {_f(x['ot_celi_pct'], '+5.1f'):>6}% {100 * (x['m17'] / o - 1):+6.2f}%")
    return L


def _sohranenie(s: pd.DataFrame) -> list:
    """Сколько выигрыша исходного слоя сохраняет условие (приращение слоя / приращение исходного, full) и сколько ущерба тесту 2019 снимает (1 − приращение слоя / приращение исходного, т2019; при ущербе исходного > 0)."""
    L = ["", "Условие против исходного слоя (приращение М17 к Г19д;", "доля — при выигрыше исходного слоя больше 0,001):", "слой h  full усл/исх   доля   т2019 усл/исх"]
    for l in SLOI:
        i = {"ogsh": "G21_og", "ogu": "G21_og", "lpsh": "G21_lp"}[l]
        for h in GOR:
            if l != "lpsh" and h == 1:
                continue
            p = lambda ryad, per: s[(s["ryad"] == ryad) & (s["h"] == h) & (s["period"] == per)].iloc[0]["prirashchenie"]
            a, b, ta, tb = p(IMYA[l], "full"), p(i, "full"), p(IMYA[l], "T2019"), p(i, "T2019")
            L.append(f"{NAZV[l]:<5} {h:<2} {a:+.5f}/{b:+.5f} {_f(a / b if b < -1e-3 else np.nan, '5.0%')} {ta:+.5f}/{tb:+.5f}")
    return L


def _shirota(sh: pd.DataFrame) -> list:
    L = ["", "Широта ≥ 0,5: дат / строк слоя / строк исходного"]
    for l in SLOI:
        for h in GOR:
            if l != "lpsh" and h == 1:
                continue
            m = sh[(sh["sloj"] == NAZV[l]) & (sh["h"] == h)]
            L += [f"{NAZV[l]} h{h} год: дат  слой / исх.", *[f"  {int(x.god)} {int(x.n_dat_shirota):>4} {int(x.n_srab):>6} {int(x.n_srab_ishodnyj):>6}" for x in m[m["god"] > 0].itertuples()],
                  "  всего " + " ".join(str(int(m[m["god"] == 0].iloc[0][c])) for c in ("n_dat_shirota", "n_srab", "n_srab_ishodnyj"))]
    for l in SLOI:
        for god in (2019, 2022):
            for h in GOR:
                if l != "lpsh" and h == 1:
                    continue
                x = sh[(sh["sloj"] == NAZV[l]) & (sh["h"] == h) & (sh["god"] == god)].iloc[0]
                for nm, c in (("широта ≥ 0,5", "daty_shirota"), ("слой сработал", "daty_srab")):
                    t = x[c] if isinstance(x[c], str) and x[c] else "нет"
                    L += textwrap.wrap(f"{NAZV[l]} h{h} {god}, {nm}: {t}", SHIRINA, subsequent_indent="  ")
    return L


def blok(out_t) -> str:
    """Блок чисел отчёта из записанных таблиц: принятие слоёв, приращения к Г19д, шесть чисел, доля сохранённого выигрыша, широта по годам, даты срабатывания 2019 и 2022, значимость против HAR-J, 2026 год."""
    r, s, sh, z, p = (pd.read_csv(out_t / f"{k}.csv") for k in ("REZ", "SLOI", "SHIROTA", "ZNACH", "PERIOD_2026"))
    L = []
    for l in SLOI:
        x = s[(s["ryad"] == IMYA[l]) & (s["h"] == 1) & (s["period"] == "full")].iloc[0]
        L += [f"{NAZV[l]} (правило К24, У-15): " + x["prinyat"], *textwrap.wrap("Причина: " + x["prichina"], SHIRINA)]
    L += textwrap.wrap(s[s["ryad"] == "G21"].iloc[0]["prichina"], SHIRINA) + ["", "Приращение М17 к Г19д (минус — ниже основы)", "h   ряд      full       б.2022     т2019"]
    ryady = [(x, n) for l in SLOI for x, n in ((IMYA[l], NAZV[l]), (KONTROL[l], NAZV[l] + " к."))] + [(ISHODNYE[i], NAZV_ISH[i] + " исх.") for i in ISHODNYE] + [("G21", "Г21")] + [(k, n) for k, n in (("G21r", "Г21р"), ("S21r", "С21р")) if (s["ryad"] == k).any()]
    for h in GOR:
        for ryad, nm in ryady:
            v = [s[(s["h"] == h) & (s["ryad"] == ryad) & (s["period"] == per)].iloc[0]["prirashchenie"] for per in ("full", "full_bez2022", "T2019")]
            L.append(f"h{h:<2} {nm:<8} " + " ".join(f"{x:+.6f}" for x in v))
    for imya in ("G19d", *IMYA.values(), *ISHODNYE.values(), "G21", *[k for k in ("G21r", "S21r") if (r["pravilo"] == k).any()]):
        L += _shest(r, imya)
    L += _sohranenie(s) + _shirota(sh)
    imena = ("G19d", *IMYA.values(), "G21", *[k for k in ("G21r", "S21r") if (z["pravilo"] == k).any()], *[f"{x}_vs_G19d" for x in (*IMYA.values(), "G21") if (z["pravilo"] == f"{x}_vs_G19d").any()])
    L += ["", "Против HAR-J (У-08, full) и пары против Г19д:", "p двусторонний / HLN / Холм 3"]
    for h in GOR:
        for imya in imena:
            x = z[(z["pravilo"] == imya) & (z["period"] == "full") & (z["h"] == h)].iloc[0]
            L.append(f"h{h:<2} {imya:<16} {x['p2']:.4f} {x['p2_hln']:.4f} {x['p2_holm3']:.4f}")
    L += ["", "05.01–03.02.2026 (пул 2026), М17:", "Г19д / Ог-ш / Ог-у / Лп-ш / Г21"]
    for h in GOR:
        x = [p[(p["h"] == h) & (p["pul"] == "urezannyj") & (p["srez"] == "2026_yan_fev") & (p["ryad"] == k)].iloc[0]["m17"] for k in ("G19d", *IMYA.values(), "G21")]
        L.append(f"h{h:<2} " + " ".join(f"{v:.6f}" for v in x))
    return "\n".join(L)


def obnovit_otchet(out_t) -> None:
    """Пересобирает блок между метками в `OTCHET.md` из записанных таблиц; нет файла или меток — `FileNotFoundError`."""
    f = out_t / OTCHET
    if not f.exists() or METKA_OT not in f.read_text() or METKA_DO not in f.read_text():
        raise FileNotFoundError(f"{f}: нет файла или меток блока чисел")
    t = f.read_text()
    f.write_text(t[: t.index(METKA_OT) + len(METKA_OT)] + "\n```\n" + blok(out_t) + "\n```\n" + t[t.index(METKA_DO):])
