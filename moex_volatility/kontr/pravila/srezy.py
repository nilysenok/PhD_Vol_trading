"""K20: три среза результата ворот за один расчёт и таблицы ворот (`PRAVILA_2.md`, дополнение 06.12.2026 16:00, пп. 1–2).

Расчёт один — 03.01.2022–03.02.2026, позиции и сделки непрерывны. Срез = выбор дней готовых дневных рядов (позиция, идущая через границу года,
продолжается), сделка относится к срезу по дню входа; шкала «в год» — календарная, G среза = календарные дни среза / 365,25:
`osnovnoj` (01.01.2022–03.02.2026), `2022_2025` (по 31.12.2025), `2026_01_02` (01.01.2026–03.02.2026; по нему ничего не выбирается).
Файл `VOROTA_<id>.csv` (и `_bezdiv`): строка = срез × исполнение; для `2026_01_02` — шесть показателей и столбцы `otrezok_*` без пересчёта в год.
"""
import numpy as np
import pandas as pd

from .. import metriki
from . import krug, pokazateli, pokazateli_schet as ps

OSNOVNOJ, DO_2025, JAN_FEV_2026 = "osnovnoj", "2022_2025", "2026_01_02"
SREZY = (OSNOVNOJ, DO_2025, JAN_FEV_2026)
GRANICY = {OSNOVNOJ: (ps.VOROTA.kal_nachalo, ps.VOROTA.kal_konec),
           DO_2025: (ps.VOROTA.kal_nachalo, pd.Timestamp("2025-12-31")),
           JAN_FEV_2026: (pd.Timestamp("2026-01-01"), ps.VOROTA.kal_konec)}
KOLONKI_OTREZKA = ["otrezok_dohodnost_pct_S1", "otrezok_dohodnost_pct_S2", "otrezok_sdelok_S1", "otrezok_sdelok_S2", "otrezok_dnej"]
PUSTO_V_2026 = [k for k in krug.kolonki_kruga() if k.startswith(("otst_", "sr_sdelka_", "sdelok_vsego_"))] + ["mera", "planka", "malo_sdelok", "korrelyaciya"]


def _srez_strategii(rs, a, b, let):
    a64, b64 = np.datetime64(a, "D"), np.datetime64(b, "D")
    ry, sd, dv = {}, {}, {}
    for t in rs.bumagi:
        r = rs.ryady[t]
        m = (r["dni"] >= a64) & (r["dni"] <= b64)
        ry[t] = {k: x[m] for k, x in r.items()}
        d = rs.dni_vhoda[t]
        ms = (d >= a64) & (d <= b64)
        sd[t], dv[t] = rs.sdelki_tik[t][ms], d[ms]
    port = rs.port[(rs.port.index >= a) & (rs.port.index <= b)]
    met = [metriki.metriki_bumagi(ry[t]["q"], ry[t]["net"], let) for t in rs.bumagi]
    return ps.RezStr(port, met, pokazateli.shest(port, met, let), np.vstack(list(sd.values())), sd, rs.bumagi, ry, rs.n_chlenov, dv)


def srez(r, imya):
    """Rezultat среза `imya` из Rezultat основного периода (календарная шкала). `osnovnoj` — сам расчёт без изменений."""
    if r.shkala != "kalendarnaya":
        raise ValueError("срезы ворот считаются только в календарной шкале")
    if imya == OSNOVNOJ:
        return r
    a, b = GRANICY[imya]
    let = pokazateli.let_perioda(a, b)
    s1, s2 = (_srez_strategii(getattr(r, s), a, b, let) for s in ("S1", "S2"))
    u = s1.port.index.union(s2.port.index)
    korr = metriki.korrelyaciya(s1.port["trading_ret"].reindex(u, fill_value=0.0).values, s2.port["trading_ret"].reindex(u, fill_value=0.0).values)
    return ps.Rezultat(r.e, f"{a:%d.%m.%Y}-{b:%d.%m.%Y}", s1, s2, korr, {"S1": {}, "S2": {}}, "kalendarnaya", (a, b), let)


def srezy(rez):
    """{срез: {e: Rezultat}} из {e: Rezultat} основного периода."""
    return {imya: {e: srez(rez[e], imya) for e in rez} for imya in SREZY}


def kolonki_vorot():
    k = krug.kolonki_kruga()
    return k[:2] + ["srez"] + k[2:] + KOLONKI_OTREZKA


def _otrezok(r):
    """Доходность за отрезок % (среднее по бумагам суммы net·100, без пересчёта в год), сделки и дни среза."""
    dh = [float(np.mean([x["net"].sum() for x in getattr(r, s).ryady.values()])) * 100 for s in ("S1", "S2")]
    sd = [pokazateli.chislo_sdelok(getattr(r, s).sdelki, getattr(r, s).n_chlenov) for s in ("S1", "S2")]
    return dict(zip(KOLONKI_OTREZKA, dh + sd + [len(r.S1.port.index.union(r.S2.port.index))]))


def tablicy(v, rez):
    """(строки `VOROTA_<id>.csv`, строки `_gody`, строки `_tikery`) по срезам × исполнениям; `rez` — {e: Rezultat} основного периода."""
    stroki, tik = [], []
    for imya, re_ in srezy(rez).items():
        a, _, c = krug.tablicy(v, re_)
        for row, e in zip(a, sorted(re_)):
            row["srez"] = imya
            if imya == JAN_FEV_2026:
                row.update({k: None for k in PUSTO_V_2026})
                row.update(_otrezok(re_[e]))
            stroki.append(row)
        if imya != JAN_FEV_2026:
            tik += [{"variant": x["variant"], "ispolnenie": x["ispolnenie"], "srez": imya, **{k: y for k, y in x.items() if k not in ("variant", "ispolnenie")}}
                    for x in c]
    return stroki, krug.tablicy(v, rez)[1], tik
