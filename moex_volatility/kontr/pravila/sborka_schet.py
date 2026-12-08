"""K29: расчёт сборки — сумма стратегий других вариантов (`sborka_zagruzka.py`; контракт — `KARTOCHKA_19.md`, прочтения — `DVIZHOK.md`, «Дополнение K29»).

Каждый член считается обычным кодом (`pokazateli_schet.barnye_ryady`: правила, ансамбль, блоки, ТФ и `den` члена) с определением дивидендов сборки и тем же
исполнением; бары члена → дневные ряды члена по бумаге (`dni_chlena`). Сложение — по бумагам и ДНЯМ (бары у членов разные): объединение дат членов, нет дня — ноль.
- net, доход до комиссии и комиссия дня = Σ ves · значение члена (каждый член платит по своим сделкам, взаимозачёта нет);
- знаковая позиция дня члена = среднее позиции по барам дня; |позиция сборки| = |Σ ves · знаковая| + Σ ves · (среднее |позиции| члена − |знаковая|): без внутридневных
  разворотов у членов — ровно |Σ ves · знаковая позиция|; при одном члене — ровно его собственная средняя |позиция| (поэтому сборка из одного члена = вариант);
- сделки — все сделки всех членов, пятый столбец — ves (число сделок = Σ ves · число сделок члена, `pokazateli.chislo_sdelok`).
Дальше прежний код: портфель 1/17, шесть показателей, Шарп по годам, корреляция S1/S2.
"""
import dataclasses

import numpy as np
import pandas as pd

from .. import metriki
from . import pokazateli, pokazateli_schet as ps

KLYUCHI_DNYA = ("dni", "net", "q", "poz", "kom", "gro")


def dni_chlena(t_ns, pos, gro, kom, a, b):
    """Дневные ряды члена по одной бумаге, бары [a, b): ключи `dnevnoj` + `znak` (среднее знаковой позиции), `kom` и `gro` (комиссия и доход до комиссии за день)."""
    r = pokazateli.dnevnoj(t_ns, pos, gro, kom, a, b)
    dni_b = np.asarray(t_ns)[a:b].astype("datetime64[ns]").astype("datetime64[D]")
    _, obr = np.unique(dni_b, return_inverse=True)
    k = len(r["dni"])
    n = np.maximum(np.bincount(obr, minlength=k), 1)
    return {**r, "znak": np.bincount(obr, weights=np.asarray(pos, float)[a:b], minlength=k) / n,
            "kom": np.bincount(obr, weights=np.asarray(kom, float)[a:b], minlength=k),
            "gro": np.bincount(obr, weights=np.asarray(gro, float)[a:b], minlength=k)}


def slozhit_bumagu(chleny):
    """[(ves, дневные ряды члена)] одной бумаги → дневные ряды сборки {dni, net, q, poz, kom, gro}. Объединение дат; у члена нет дня — ноль."""
    dni = np.unique(np.concatenate([d["dni"] for _, d in chleny]))
    z = {k: np.zeros(len(dni)) for k in ("net", "kom", "gro", "abs", "znak", "abs_znak")}
    est = np.zeros(len(dni), dtype=bool)
    for ves, d in chleny:
        i = np.searchsorted(dni, d["dni"])
        z["net"][i] += ves * d["net"]
        z["kom"][i] += ves * d["kom"]
        z["gro"][i] += ves * d["gro"]
        z["abs"][i] += ves * d["poz"]
        z["znak"][i] += ves * d["znak"]
        z["abs_znak"][i] += ves * np.abs(d["znak"])
        est[i] |= d["q"] > 0
    poz = z["abs"] - (z["abs_znak"] - np.abs(z["znak"]))
    q = np.where(est & (poz == 0), pokazateli.EPS_POZ, poz)
    return {"dni": dni, "net": z["net"], "q": q, "poz": poz, "kom": z["kom"], "gro": z["gro"]}


def _bary_chlena(ist, c, sid, es, per, bumagi, comm, yakor, razgon, nach, div):
    """{e: ({тикер: дневные ряды члена}, {тикер: сделки (k, 4)}, {тикер: день входа})} одного члена.
    K61b: у члена с `ispolnenie` все исполнения сборки `e` берут его собственное (счёт один, ряды общие для обоих столбцов)."""
    if c.ispolnenie is not None:
        e0 = {v: k for k, v in ps.ISPOLNENIYA.items()}[c.ispolnenie]
        x = _bary_chlena(ist, dataclasses.replace(c, ispolnenie=None), sid, (e0,), per, bumagi, comm, yakor, razgon, nach, div)
        return {e: x[e0] for e in es}
    p, den = getattr(c.variant, c.strategiya), c.variant.den
    pos, gro, kom, sdel = ps.barnye_ryady(ist, c.strategiya, p, es, per, bumagi, comm, yakor, razgon, nach, None, div, den)
    vh = {t: ist.ryad(p.tf_vhoda, p.sessii, t, False, den) for t in bumagi}
    dni = {t: np.asarray(vh[t].t).astype("datetime64[ns]").astype("datetime64[D]") for t in bumagi}
    out = {}
    for e in es:
        ry, sd, dv = {}, {}, {}
        for t in bumagi:
            a, b = ps._granicy(dni[t], nach, per.konec)
            ry[t] = dni_chlena(vh[t].t, pos[e][t], gro[e][t], kom[e][t], a, b)
            sd[t] = np.vstack(sdel[e][t]) if sdel[e][t] else np.zeros((0, 4))
            dv[t] = dni[t][sd[t][:, 0].astype(int)]
        out[e] = (ry, sd, dv)
    return out


def _sloj(chleny, rez, bumagi, e):
    """Дневные ряды, сделки (с весом) и дни входа сборки одной стратегии и исполнения e из списка членов `chleny` и их расчётов `rez`."""
    ry, sd, dv = {}, {}, {}
    for t in bumagi:
        ry[t] = slozhit_bumagu([(c.ves, x[e][0][t]) for c, x in zip(chleny, rez)])
        sd[t] = np.vstack([np.column_stack([x[e][1][t], np.full(len(x[e][1][t]), c.ves)]) for c, x in zip(chleny, rez)])
        dv[t] = np.concatenate([x[e][2][t] for x in rez])
    return ry, sd, dv


def schitat(ist, v, per, stavka_fn, es, bumagi, comm, yakor, razmetka, razgon, shkala):
    """{e: Rezultat} сборки `v` (`sborka_zagruzka.Sborka`) — как `pokazateli_schet.schitat_variant`; `razmetka` у сборки только «realizaciya»."""
    if razmetka != "realizaciya":
        raise ValueError("сборка считается только с razmetka = realizaciya")
    nach = max(max(ps._nachalo(c.variant.S1, per), ps._nachalo(c.variant.S2, per)) for sid in ("S1", "S2") for c in getattr(v, sid))
    kal = ps.kalendar(nach, per) if shkala == "kalendarnaya" else None
    let = None if kal is None else pokazateli.let_perioda(*kal)
    rez = {sid: [_bary_chlena(ist, c, c.strategiya, es, per, bumagi, comm, yakor, razgon, nach, v.dividendy) for c in getattr(v, sid)] for sid in ("S1", "S2")}
    out = {}
    for e in es:
        rs = {}
        for sid in ("S1", "S2"):
            chleny = getattr(v, sid)
            ry, sd, dv = _sloj(chleny, rez[sid], bumagi, e)
            port, met = pokazateli.portfel_ryadov(ry, bumagi, stavka_fn, let)
            ports = {c.metka(): pokazateli.portfel_ryadov(x[e][0], bumagi, stavka_fn, let)[0] for c, x in zip(chleny, rez[sid])}
            rs[sid] = ps.RezStr(port, met, pokazateli.shest(port, met, let), np.vstack(list(sd.values())), sd, bumagi, ry, 1, dv, ports)
        u = rs["S1"].port.index.union(rs["S2"].port.index)
        korr = metriki.korrelyaciya(rs["S1"].port["trading_ret"].reindex(u, fill_value=0.0).values,
                                    rs["S2"].port["trading_ret"].reindex(u, fill_value=0.0).values)
        out[e] = ps.Rezultat(e, ps._opisat(nach, per.konec), rs["S1"], rs["S2"], korr,
                             {s: pokazateli.po_godam(rs[s].port, kal) for s in ("S1", "S2")}, shkala, kal, let)
    return out
