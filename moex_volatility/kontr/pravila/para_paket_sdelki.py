"""K66 (К-071 п. 2): подробные сделки основной пары S1 = сторона S1 сборки BG11, S2 = сторона S2 сборки BI03 и строки «капитал» и «заём» по сделкам. Режим ворот.
`python3 -m moex_volatility.kontr.pravila.para_paket_sdelki --s1 BG11 --s2 BI03 --out docs/plany/kontr/pravila`.

Порядок: (1) оба варианта числятся в `VOROTA_REESTR.csv`, `sha_dannyh` = записанному (иначе `Otkaz`, код 2); (2) в `PROSMOTRY.csv` ДО чтения данных — по строке на каждое имя
(`para_stroka`: `kapital_*`, `zaem_*`, `zaem_porog`) у обоих вариантов; (3) счёт основной пары на открытом периоде и на разработке теми же функциями движка (K65: `para_paket.raschitat`) с захватом сделок;
(4) ТОЖДЕСТВО: дневные ряды S1 и S2, собранные из подробных сделок, равны `PARA_<s1>_<s2>_ryady.csv` (торговый результат) с расхождением ≤ 1e-12 по каждому дню, иначе `Rashozhdenie`, код 3, строки не считаются;
(5) `para_paket_kapital.py`, `para_paket_zaem.py`; запись трёх файлов. Существующие модули не правятся: сделки берутся подменой `sborka_schet._bary_chlena`, `vnutridnevnye.raschet`, `avtomat.zapusk`, `ves_dnya.vesa`
на время счёта (как `para_paket_pozzhe.py`). Реестры попыток и открытий не пишутся; данные с датой ≥ 2026-03-02 не читаются (граница `dannye_tf`).
"""
import argparse
import contextlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import avtomat, dannye_tf as d, dolya_oborota as dob, para_smesh as pm, pokazateli, pokazateli_schet as ps, sborka_schet as ss, srezy, variant, vnutridnevnye as vn, ves_dnya as vd2
from . import vorota, vorota_ustoj as vu
from . import para_paket as pa, para_paket_stroki as pst

E, SUTKI, MIN, TOCHNOST = 1, vn.SUTKI, 60 * 10 ** 9, 1e-12
STOLBCY = ["period", "strategiya", "chlen", "bumaga", "storona", "data_vhoda", "vremya_vhoda", "cena_vhoda", "data_vyhoda", "vremya_vyhoda", "cena_vyhoda", "prichina_vyhoda", "ves_itogo",
           "rezultat_do_komissii", "komissiya", "plata_plecho", "nochej", "oborot_bar1", "do_perioda"]
Otkaz, Rashozhdenie = vorota.Otkaz, pa.Rashozhdenie


def imena_prosmotrov():
    """Имена строк (`chto`) в `PROSMOTRY.csv` (`vid = para_stroka`): капитал 3 × 2, заём 6 уровней, порог."""
    from . import para_paket_kapital as pk, para_paket_zaem as pz
    return pk.imena() + pz.imena()


@contextlib.contextmanager
def zahvat(sink):
    """На время контекста: каждый член сборки (`_bary_chlena`) дописывает в `sink` словарь {ist, c, es, per, bumagi, comm, nach, div, kadr, x, e}: `kadr` — вызовы движка члена (`raschet` — внутридневной член,
    `zapusk` автомата — дневной; теневые расчёты веса `ves_dnya.vesa` не берутся), `x` — его результат {e: (ряды, сделки, дни входа)}, `e` — исполнение пары (K61b: `ispolnenie` члена либо E)."""
    st = {"kadry": [], "teni": 0, "glub": 0, "poslednij": None}
    orig = (ss._bary_chlena, vn.raschet, avtomat.zapusk, vd2.vesa)
    rasch, zap, vesa = orig[1:]

    def r_(vh, sdelki, comm):
        x = rasch(vh, sdelki, comm)
        if st["kadry"] and not st["teni"]:
            st["kadry"][-1].append(("r", vh, list(sdelki), x))
        return x

    def a_(nab, dop, a, b, par):
        x = zap(nab, dop, a, b, par)
        if st["kadry"]:
            st["kadry"][-1].append(("a", nab, par, x))
        return x

    def v_(*a, **kw):
        st["teni"] += 1
        try:
            return vesa(*a, **kw)
        finally:
            st["teni"] -= 1

    def chlen(ist, c, sid, es, *a, **kw):
        kadr = []
        st["kadry"].append(kadr)
        st["glub"] += 1
        try:
            x = orig[0](ist, c, sid, es, *a, **kw)
        finally:
            st["glub"] -= 1
            st["kadry"].pop()
        if c.ispolnenie is None:
            st["poslednij"] = dict(ist=ist, c=c, es=tuple(es), per=a[0], bumagi=tuple(a[1]), comm=a[2], nach=a[5], div=a[6], kadr=kadr, x=x)
        if st["glub"] == 0:
            z = dict(st["poslednij"])
            z["e"] = E if c.ispolnenie is None else {v: k for k, v in ps.ISPOLNENIYA.items()}[c.ispolnenie]
            sink.append(z)
        return x
    ss._bary_chlena, vn.raschet, avtomat.zapusk, vd2.vesa = chlen, r_, a_, v_
    try:
        yield
    finally:
        ss._bary_chlena, vn.raschet, avtomat.zapusk, vd2.vesa = orig


def _den(t, i):
    return str(np.datetime64(int(t[i]) // SUTKI, "D"))


def _vremya(t, i):
    m = int(t[i] % SUTKI) // MIN
    return f"{m // 60:02d}:{m % 60:02d}"


def _dni_sdelki(daty, a, b, bary, chasti):
    """(даты, (k, 5)): по дням периода [a, b) суммы по барам: net, комиссия, доход, |позиция| и знаковая позиция (деленные на число баров дня — как `dni_chlena`); `chasti` — (доход, комиссия, позиция) по барам `bary`."""
    uniq, obr, kol = np.unique(daty[a:b], return_inverse=True, return_counts=True)
    g, k, p = chasti
    v = (bary >= a) & (bary < b)
    if not v.any():
        return uniq[:0], np.zeros((0, 5))
    j = np.searchsorted(uniq, daty[bary[v]])
    z = np.zeros((len(uniq), 5))
    for i, x in enumerate((g[v] - k[v], k[v], g[v], np.abs(p[v]) / kol[j], p[v] / kol[j])):
        z[:, i] = np.bincount(j, weights=x, minlength=len(uniq))
    m = np.abs(z).sum(axis=1) > 0
    return uniq[m], z[m]


def _raspredelit(rest, ie, kon, g):
    """Доход сделки по барам ie…kon: бары до kon — остаток общего ряда `rest` (бар выхода предыдущей сделки уже отдал свою долю), бар kon — итог сделки g минус взятое."""
    gp = np.array(rest[ie:kon + 1], float)
    gp[-1] = g - gp[:-1].sum()
    rest[ie:kon] = 0.0
    rest[kon] -= gp[-1]
    return gp


def _sdelki_vnutridnevnye(vh, kadr_t, m, comm, daty, ab):
    pos, gro, kom, tr = kadr_t[3]
    sd, rest, out = kadr_t[2], np.array(kadr_t[3][1], float), {}
    if len(tr) != len(sd):
        raise ValueError("сделка с несколькими частями (cel2 / добор) не поддержана")
    for i in sorted(range(len(sd)), key=lambda i: sd[i][0]):
        ie, pe, ix, px, s, *vv = sd[i]
        if len(vv) > 1 and vv[1]:
            raise ValueError("сделка с несколькими частями (cel2 / добор) не поддержана")
        w = vv[0] if vv else 1.0
        kon = len(vh.t) - 1 if ix is None else ix
        bary = np.arange(ie, kon + 1)
        kp, pp = np.zeros(len(bary)), np.full(len(bary), w * s)
        kp[0] += w * comm
        if ix is not None:
            kp[-1] += w * comm
            pp[-1] = 0.0
        gp = _raspredelit(rest, ie, kon, tr[i][2])
        dt, vals = _dni_sdelki(daty, *ab, bary, (m * gp, m * kp, m * pp))
        prichina = "не закрыта" if ix is None else ("цель" if px != vh.c[ix] else "время")
        out[ie] = dict(ie=ie, storona=int(s), ves_chlena=m * w, p_vhoda=pe, ix=ix, p_vyhoda=px, prichina=prichina, t_vhoda=_vremya(vh.t, ie), t_vyhoda="" if ix is None else _vremya(vh.t, ix), dni=dt, vals=vals)
    return out


def _sdelki_dnevnye(nab, par, rez, p, e, vh, comm, daty, ab):
    pos, gro, kom, tr = rez
    y = p.vyhod
    if y.stop_atr or y.cel_atr or y.chastichnyj or p.vhod_limit is not None:
        raise ValueError("дневной член со стопом, целью, частичным выходом или лимитным входом не поддержан")
    rest, out, n = np.array(gro, float), {}, len(nab.c)
    for i in range(len(tr)):
        tbar, g, tk = int(tr[i, 0]), tr[i, 2], tr[i, 3]
        sgn = pos[tbar]
        idx = np.flatnonzero(pos[tbar + 1:] != sgn)
        ex = tbar + 1 + int(idx[0]) if len(idx) else None
        if i + 1 < len(tr) and (ex is None or int(tr[i + 1, 0]) < ex):
            ex = int(tr[i + 1, 0])
        kon = n - 1 if ex is None else ex
        bary = np.arange(tbar, kon + 1)
        kp, pp = np.zeros(len(bary)), np.full(len(bary), sgn)
        kp[0] += comm * abs(sgn)
        if ex is not None:
            kp[-1] += tk - comm * abs(sgn)
            pp[-1] = 0.0
        gp = _raspredelit(rest, tbar, kon, g)
        dt, vals = _dni_sdelki(daty, *ab, bary, (gp, kp, pp))
        vyh = None if ex is None else bool(nab.vyh[ex if e == 0 else ex - 1])
        out[tbar] = dict(ie=tbar, storona=int(np.sign(sgn)), ves_chlena=abs(sgn), p_vhoda=nab.c[tbar] if e == 0 else nab.o[tbar], ix=ex, t_vhoda="", t_vyhoda="",
                         p_vyhoda=None if ex is None else (nab.c[ex] if e == 0 else nab.o[ex]), prichina="не закрыта" if ex is None else ("иное" if vyh else "время"), dni=dt, vals=vals)
    return out


def sdelki_chlena(z):
    """Подробные сделки члена `z` (запись `zahvat`) по бумагам: {тикер: [сделка]}; сделка — словарь (поля — `STOLBCY`, `dni`, `vals` — вклад по дням периода на единицу веса члена, `ves_chlena`).
    Сделки входа в периоде [a, b) сверяются с итоговым массивом сделок члена (бар входа, результат, комиссия)."""
    c, ist, e, bumagi = z["c"], z["ist"], z["e"], z["bumagi"]
    p = getattr(c.variant, c.strategiya)
    if len(variant.chleny(p)) != 1:
        raise ValueError("член-ансамбль не поддержан")
    den, ei, m = c.variant.den, z["es"].index(e), 1.0 if p.ves is None else p.ves.mnozhitel
    vhd = {t: ist.ryad(p.tf_vhoda, p.sessii, t, False, den) for t in bumagi}
    daty = {t: np.asarray(vhd[t].t).astype("datetime64[ns]").astype("datetime64[D]") for t in bumagi}
    vidy = {k[0] for k in z["kadr"]}
    if len(vidy) != 1:
        raise ValueError(f"член {c.metka()}: вызовы движка разных видов {vidy}")
    vid = vidy.pop()
    if vid == "r":
        vhm = {id(ist.ryad(p.tf_vhoda, p.sessii, t, z["div"], den)): t for t in bumagi}
        vyz = {t: [] for t in bumagi}
        for k in z["kadr"]:
            vyz[vhm[id(k[1])]].append(k)
    else:
        if len(z["kadr"]) != len(bumagi) * len(z["es"]):
            raise ValueError(f"член {c.metka()}: число вызовов автомата {len(z['kadr'])}")
        vyz = {t: [z["kadr"][i * len(z["es"]) + j] for j in range(len(z["es"]))] for i, t in enumerate(bumagi)}
    out = {}
    for t in bumagi:
        ab = ps._granicy(daty[t], z["nach"], z["per"].konec)
        k = vyz[t][ei]
        vh = vhd[t]
        sd = (_sdelki_vnutridnevnye(k[1], k, m, z["comm"], daty[t], ab) if vid == "r" else _sdelki_dnevnye(k[1], k[2], k[3], p, e, vh, z["comm"], daty[t], ab))
        fin = z["x"][e][1][t]
        vhodnye = [x for ie, x in sorted(sd.items()) if ab[0] <= ie < ab[1]]
        if [x["ie"] for x in vhodnye] != list(fin[:, 0].astype(int)):
            raise ValueError(f"член {c.metka()}, {t}: бары входа сделок не совпали с итоговым массивом движка")
        pered = [x for ie, x in sorted(sd.items()) if ie < ab[0] and len(x["dni"])]
        for x, row in zip(vhodnye, fin):
            x["gross"], x["kom"] = c.ves * row[2], c.ves * row[3]
        for x in pered + vhodnye:
            x.update(do_perioda=int(x["ie"] < ab[0]), bumaga=t, chlen=c.metka(), strategiya=c.strategiya, zakryta=x["ix"] is not None and x["ix"] < ab[1])      # zakryta — выход внутри периода
            x.setdefault("gross", c.ves * x["vals"][:, 2].sum()), x.setdefault("kom", c.ves * x["vals"][:, 1].sum())
            x["ves"] = c.ves * x["ves_chlena"]
            _dopolnit(x, vh.t)
        out[t] = pered + vhodnye
    return out


def _dopolnit(x, t):
    """Даты, цены в строки; число ночей (календарные сутки выхода − входа)."""
    x["d_vhoda"], x["d_vyhoda"] = _den(t, x["ie"]), "" if x["ix"] is None else _den(t, x["ix"])
    x["nochej"] = 0 if x["ix"] is None else int(t[x["ix"]] // SUTKI - t[x["ie"]] // SUTKI)
    x["dx64"] = None if x["ix"] is None else np.datetime64(int(t[x["ix"]]) // SUTKI, "D")
    x["d64"] = np.datetime64(int(t[x["ie"]]) // SUTKI, "D")


def sobrat(sink, period):
    """[{sid, c, ves, ry {тикер: ряды члена}, sdelki {тикер: [сделка]}, bumagi, x}] — члены пары для периода `period` из записей `zahvat`."""
    out = []
    for z in sink:
        sd = sdelki_chlena(z)
        for t in sd:
            for x in sd[t]:
                x["period"] = period
        out.append(dict(sid=z["c"].strategiya, c=z["c"], ves=z["c"].ves, ry=z["x"][z["e"]][0], sdelki=sd, bumagi=z["bumagi"], x=z["x"][z["e"]], ist=z["ist"], z=z))
    return out


def oborot_pervogo_bara(ist, t, kesh):
    """{сутки: рублёвый оборот первого 10-минутного бара основной сессии дня} по бумаге: закрытие без поправки × объём первого бара (`dolya_oborota.oborot_pervogo_bara`, `oborot_rang.oborot_dnej`)."""
    if (id(ist), t) not in kesh:
        vh = ist.ryad("10m", "osnovnaya", t, False, "fajl")
        dn = vn.Dni(vh)
        kesh[(id(ist), t)] = dict(zip((vh.t[dn.nach] // SUTKI).tolist(), dob.oborot_pervogo_bara(vh, dn, t).tolist())) if dn.n else {}
    return kesh[(id(ist), t)]


def dobavit_oborot(chleny):
    """В каждую сделку — `V` (оборот первого бара дня входа; NaN — нет бара или объёма)."""
    kesh = {}
    for m in chleny:
        for t, spisok in m["sdelki"].items():
            o = oborot_pervogo_bara(m["ist"], t, kesh)
            for x in spisok:
                x["V"] = float(o.get(int(x["d64"].astype("datetime64[D]").astype(np.int64)), float("nan")))


def ryady_iz_sdelok(chleny, sid, bumagi):
    """{дата: торговый результат дня портфеля стороны `sid`} из подробных сделок: Σ вес члена · net дня сделки / число бумаг."""
    out = {}
    for m in chleny:
        if m["sid"] == sid:
            for spisok in m["sdelki"].values():
                for x in spisok:
                    for dt, v in zip(x["dni"], x["vals"]):
                        out[dt] = out.get(dt, 0.0) + m["ves"] * v[0] / len(bumagi)
    return out


def sverit_ryady(chleny, bumagi, path, period, rez):
    """Тождество: ряды из сделок = `PARA_<s1>_<s2>_ryady.csv` (столбцы торгового результата `S1_torg`, `S2_torg`) по каждому дню периода `period`; иначе `Rashozhdenie`.
    Расхождение ≤ 1e-12 по каждому дню — с рядом движка в памяти (`rez[E].S?.port`, торговая доходность); с файлом — ≤ 1e-12 плюс округление файла (`%.10g`: 5,1e-10 от значения)."""
    t = pd.read_csv(path)
    t = t[t["period"] == period]
    if t.empty:
        raise Rashozhdenie(f"{Path(path).name}: нет строк периода {period}")
    dni = {np.datetime64(x, "D"): i for i, x in enumerate(t["data"])}
    for sid in ("S1", "S2"):
        iz = ryady_iz_sdelok(chleny, sid, bumagi)
        mem = getattr(rez[E], sid).port["trading_ret"]
        vne = [str(k) for k in iz if k not in dni and abs(iz[k]) > TOCHNOST]
        if vne:
            raise Rashozhdenie(f"{period} {sid}: дни сделок вне файла рядов: {vne[:3]}")
        for imya, ryad, dopusk in (("файл", t[f"{sid}_torg"].to_numpy(float), None), ("память", mem.to_numpy(float), 0.0)):
            dts = list(dni) if dopusk is None else [x.to_datetime64().astype("datetime64[D]") for x in mem.index]
            sbor = np.array([iz.get(k, 0.0) for k in dts])
            otkl = np.abs(sbor - ryad) - (5.1e-10 * np.abs(ryad) if dopusk is None else 0.0)
            if not (otkl <= TOCHNOST).all():
                k = int(np.argmax(otkl))
                raise Rashozhdenie(f"{period} {sid}: ряд из сделок не совпал с рядом ({imya}), день {dts[k]}: сделки {sbor[k]!r}, ряд {ryad[k]!r}")


def stroki_sdelok(chleny):
    """Строки `…_sdelki_podrobno.csv`: сделки всех членов, по порядку члена, бумаги, входа."""
    rows = []
    for m in chleny:
        for t in m["bumagi"]:
            for x in m["sdelki"][t]:
                rows.append({"period": x["period"], "strategiya": x["strategiya"], "chlen": x["chlen"], "bumaga": t, "storona": "dlinnaya" if x["storona"] > 0 else "korotkaya",
                             "data_vhoda": x["d_vhoda"], "vremya_vhoda": x["t_vhoda"], "cena_vhoda": x["p_vhoda"], "data_vyhoda": x["d_vyhoda"], "vremya_vyhoda": x["t_vyhoda"],
                             "cena_vyhoda": "" if x["p_vyhoda"] is None else x["p_vyhoda"], "prichina_vyhoda": x["prichina"], "ves_itogo": x["ves"], "rezultat_do_komissii": x["gross"],
                             "komissiya": x["kom"], "plata_plecho": "", "nochej": x["nochej"], "oborot_bar1": x["V"], "do_perioda": x["do_perioda"]})
    return pd.DataFrame(rows, columns=STOLBCY)


def zapusk(s1, s2, out, istochnik=None, varianty_dir=None, vhod=None, doc=None, reestr=None, prosmotry=None, schitat=None, schitat_razr=None, stavka_fn=None, stavka_razr=None,
           sobytiya_tablica=None, bumagi=variant.BUMAGI):
    """Подробные сделки, капитал и заём. `schitat(sb) → {e: Rezultat}` (открытый период), `schitat_razr` (разработка), `stavka_fn`, `stavka_razr`, `doc`, `reestr`, `prosmotry`, `vhod`, `bumagi` — для проверок на синтетике."""
    from . import krug, para_paket_kapital as pk, para_paket_zaem as pz
    istochnik = istochnik or vorota.realnyj_istochnik(**{k: x for k, x in (("doc", doc), ("reestr", reestr)) if x})
    doc, reestr = Path(doc or d.DOC_PRAVILA), Path(reestr or d.REESTR)
    rows = {x: vu.dopusk(x, istochnik, reestr) for x in dict.fromkeys((s1, s2))}                 # отказ — до записи реестра просмотров и до чтения
    vdir, kat, out = Path(varianty_dir or krug.VARIANTY), Path(vhod or out), Path(out)
    baza, sha_k, put = pst.para_sborka(vdir, s1, s2), istochnik.sha_koda(), Path(prosmotry or doc / "PROSMOTRY.csv")
    env, staroe = istochnik.TOKEN_ENV, os.environ.get(istochnik.TOKEN_ENV)
    os.environ[env] = d._token([rows[s1][p] for p in d.REESTR_POLYA])
    try:
        for x in rows:                                                                            # ДО чтения данных
            vu.zapisat_prosmotry(put, x, [("para_stroka", n) for n in imena_prosmotrov()], sha_k, rows[x]["sha_dannyh"])
        if schitat is None:
            schitat, stavka_fn = vu._schetchik(istochnik, stavka_fn, sobytiya_tablica)
        if schitat_razr is None:
            schitat_razr, stavka_razr = pa._schetchik_razrabotki(), stavka_razr or _stavka_razrabotki()
        ots, rez = {}, {}
        for per, sch in ((srezy.OSNOVNOJ, schitat), (pm.RAZR, schitat_razr)):
            sink = []
            with zahvat(sink):
                rez[per] = pa.raschitat(sch, baza, 0)
            ots[per] = sobrat(sink, per)
            dobavit_oborot(ots[per])
            sverit_ryady(ots[per], bumagi, kat / f"PARA_{s1}_{s2}_ryady.csv", per, rez[per])    # тождество — до всего остального
    finally:
        if staroe is None:
            os.environ.pop(env, None)
        else:
            os.environ[env] = staroe
    st = {srezy.OSNOVNOJ: stavka_fn, pm.RAZR: stavka_razr or stavka_fn}
    res = {"sdelki": pd.concat([stroki_sdelok(ots[p]) for p in ots]), "kapital": pk.stroki(rez, ots, st), "zaem": pz.stroki(rez, ots, st)}
    out.mkdir(parents=True, exist_ok=True)
    for k, suf in (("sdelki", "sdelki_podrobno"), ("kapital", "paket_kapital"), ("zaem", "paket_zaem")):
        df = res[k] if isinstance(res[k], pd.DataFrame) else pd.DataFrame(res[k])
        df.to_csv(out / f"PARA_{s1}_{s2}_{suf}.csv", **pm.KW)
    return res


def _stavka_razrabotki():
    from .stavka_razrabotka import stavka
    return stavka


def main(argv=None):
    ap = argparse.ArgumentParser(description="K66: подробные сделки пары, капитал и заём (чтение открытого периода)")
    ap.add_argument("--s1", required=True)
    ap.add_argument("--s2", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vhod", default=None, help="каталог входов (по умолчанию — --out)")
    ap.add_argument("--varianty", default=None)
    a = ap.parse_args(argv)
    try:
        zapusk(a.s1, a.s2, a.out, varianty_dir=a.varianty, vhod=a.vhod)
    except PermissionError as e:
        print(f"ОТКАЗ: {e}", file=sys.stderr)
        return 2
    except Rashozhdenie as e:
        print(f"РАСХОЖДЕНИЕ: {e}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
