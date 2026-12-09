"""K65 (К-071): пакет пары S1 = сторона S1 сборки BG11, S2 = сторона S2 сборки BI03 — устойчивость и строки рядом с основной на 2022-01-03 … 2026-02-03 (срез 2022–2025 рядом) и на разработке. Режим ворот.
`python3 -m moex_volatility.kontr.pravila.para_paket --s1 BG11 --s2 BI03 --out docs/plany/kontr/pravila`.

Порядок: (1) оба варианта числятся в `VOROTA_REESTR.csv`, `sha_dannyh` = записанному (иначе `Otkaz`, код 2, ничего не читается и не пишется); (2) в `PROSMOTRY.csv` (только дополняется) ДО чтения данных —
строки чтения основной пары (`para_gody`); (3) основная пара считается и сверяется с открытыми числами (`VOROTA_<id>.csv`, строка `otkrytie_t1`; корреляция дневных рядов — с `PARA_<s1>_<s2>_korr_2226.csv`;
разработка — с `PARA_<s1>_<s2>.csv`): расхождение > 1e-9 (относительное, но не меньше абсолютного) — `Rashozhdenie`, код 3, остальное не считается; (4) ДО чтения — остальные строки реестра просмотров
(`para_bez_bumagi`, `para_butstrap`, `para_sdvig`, `para_stroka`: по одной на бумагу / имя, у каждой — строки обоих вариантов); (5) счёт: А1 без каждой бумаги, А2 бутстрап, А3 сдвиги, строки Б, годы, ряды, сделки.
Пара — сборка-пара (S1 — члены BG11, S2 — члены BI03; `para_paket_stroki.py`): один расчёт даёт обе стороны. JSON пары и членов не меняются; реестры попыток и открытий не пишутся. Граница дат — как у ворот
(`dannye_tf`, данные ≥ 2026-03-02 не читаются). Повтор строк реестра просмотров не добавляет и даёт те же файлы побайтно.
"""
import argparse
import contextlib
import os
import sys
from pathlib import Path

import pandas as pd

from . import dannye_tf as d, para_smesh as pm, para_smesh_vorota as pv, paket_tablicy as pt, pokazateli, srezy, variant, vorota, vorota_ustoj as vu
from . import para_paket_pozzhe as ppz, para_paket_schet as psc, para_paket_stroki as pst

Otkaz = vorota.Otkaz
E, TOCHNOST = psc.E, 1e-9


class Rashozhdenie(RuntimeError):
    """Основная пара не воспроизводит открытые числа."""


def nuzhnye(sp, bumagi=variant.BUMAGI):
    """[(вид, что)] чтений после основной пары: бумаги, бутстрап, сдвиги, строки Б (основная пара — `para_gody`, отдельно)."""
    return ([("para_bez_bumagi", t) for t in bumagi] + [("para_butstrap", "portfel_S1_S2")] + [("para_sdvig", r["imya"]) for r in sp["sdvigi"]]
            + [("para_stroka", r["imya"]) for r in sp["stroki"]])


def _blizko(a, b):
    return a == a and b == b and abs(a - b) <= TOCHNOST * max(1.0, abs(b))


def _sverit(chto, pary):
    for k, (a, b) in pary.items():
        if not _blizko(float(a), float(b)):
            raise Rashozhdenie(f"основная пара не совпала с открытыми числами: {chto}, {k}: счёт {a!r}, файл {b!r}")


def sverit_otkrytyj(kat, vdir, s1, s2, rez):
    """Показатели и число сделок S1 (BG11) и S2 (BI03) по срезам `osnovnoj`, `2022_2025` — с `VOROTA_<id>.csv` (строка `otkrytie_t1`); корреляция по режимам — с `PARA_<s1>_<s2>_korr_2226.csv`."""
    for srez in psc.SREZY:
        r = srezy.srez(rez[E], srez)
        for sid, vid in (("S1", s1), ("S2", s2)):
            f, x = pt.Dannye(kat, vid).stroka(srez, pt.SLED), getattr(r, sid)
            pary = {k: (x.shest[k], f[f"{sid}_{k}"]) for k in pokazateli.KLYUCHI if f"{sid}_{k}" in f.index}
            pary["sdelok"] = (pokazateli.chislo_sdelok(x.sdelki, x.n_chlenov), f[f"sdelok_vsego_{sid}"])
            _sverit(f"{vid} {srez} {sid}", pary)
    for k in pv.korrelyacii(rez, rez, pm.ispolneniya(vdir.parent, s1, s2)):
        for kol in ("korrelyaciya", "korrelyaciya_polnyj"):
            _sverit(f"корреляция {k['rezhim']} {k['srez']}", {kol: (k[kol], pm.korr_otkrytogo(kat, s1, s2, k["rezhim"], k["srez"], kol))})


def sverit_razrabotku(kat, s1, s2, rez):
    """Показатели и число сделок на разработке (оба на следующем баре) — с `PARA_<s1>_<s2>.csv`."""
    t = pd.read_csv(Path(kat) / f"PARA_{s1}_{s2}.csv")
    f = t[(t["period"] == pm.RAZR) & (t["rezhim"] == "oba_sled")]
    if len(f) != 1:
        raise Rashozhdenie(f"PARA_{s1}_{s2}.csv: для разработки найдено строк {len(f)}, нужна одна")
    for sid in ("S1", "S2"):
        x = getattr(rez[E], sid)
        pary = {k: (x.shest[k], f.iloc[0][f"{sid}_{k}"]) for k in pokazateli.KLYUCHI if f"{sid}_{k}" in f.columns}
        pary["sdelok"] = (pokazateli.chislo_sdelok(x.sdelki, x.n_chlenov), f.iloc[0][f"sdelok_{sid}"])
        _sverit(f"разработка {sid}", pary)


def raschitat(schitat, sb, bary=0, sink=None):
    """{e: Rezultat} сборки `sb`; `bary` > 0 — вход члена разрыва на столько баров позже; `sink` — список для записи сделок членов."""
    with contextlib.ExitStack() as st:
        if sink is not None:
            st.enter_context(psc.zahvat(sink))
        if bary:
            st.enter_context(ppz.vhod_pozzhe(bary))
        return schitat(sb)


def schitat_vse(sc_otkr, sc_razr, baza, sp, bumagi, stavka_fn, rez0, rezd, sink0, sinkd):
    """Все таблицы пакета: словарь {ключ: список строк}. rez0 / rezd — основная пара на открытом периоде и разработке (уже посчитана и сверена)."""
    res = {k: [] for k in ("bez_bumagi", "butstrap", "sdvig", "stroki", "gody", "ryady", "sdelki")}

    def stroka_razr(imya, rez):
        return psc.stroka_pary(imya, pm.RAZR, rez[E].S1, rez[E].S2)
    res["stroki"] += psc.stroki_rez("osnovnaya", rez0) + [stroka_razr("osnovnaya", rezd)]
    res["bez_bumagi"], res["butstrap"], res["gody"] = psc.bez_bumagi(rez0, stavka_fn, bumagi), psc.butstrap(rez0), psc.gody(rez0)
    res["ryady"] = [psc.ryady(rez0, srezy.OSNOVNOJ), psc.ryady(rezd, pm.RAZR)]
    res["sdelki"] += psc.sdelki("osnovnaya", srezy.OSNOVNOJ, sink0) + psc.sdelki("osnovnaya", pm.RAZR, sinkd)
    for r in sp["sdvigi"]:
        sb, bary = pst.primenit(baza, r["pravki"])
        res["sdvig"] += psc.stroki_rez(r["imya"], raschitat(sc_otkr, sb, bary))
    for r in sp["stroki"]:
        sb, bary = pst.primenit(baza, r["pravki"])
        si, sd = [], []
        rez, rd = raschitat(sc_otkr, sb, bary, si), raschitat(sc_razr, sb, bary, sd)
        res["stroki"] += psc.stroki_rez(r["imya"], rez) + [stroka_razr(r["imya"], rd)]
        res["sdelki"] += psc.sdelki(r["imya"], srezy.OSNOVNOJ, si) + psc.sdelki(r["imya"], pm.RAZR, sd)
    return res


def zapisat(out, s1, s2, res):
    """Семь csv: `…_paket_{bez_bumagi,butstrap,sdvig,stroki,gody}.csv`, `…_ryady.csv`, `…_sdelki.csv`; `%.10g`, `\\n`, без времени записи."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for k, rows in res.items():
        df = pd.concat(rows) if k == "ryady" else pd.DataFrame(rows)
        if k in ("bez_bumagi", "sdvig", "stroki"):
            df = df[psc.STOLBCY]
        suf = k if k in ("ryady", "sdelki") else f"paket_{k}"
        df.to_csv(out / f"PARA_{s1}_{s2}_{suf}.csv", **pm.KW)


def zapusk(s1, s2, out, istochnik=None, varianty_dir=None, vhod=None, doc=None, reestr=None, prosmotry=None, schitat=None, schitat_razr=None, stavka_fn=None,
           sobytiya_tablica=None, spisok=None, bumagi=variant.BUMAGI):
    """Пакет пары. `schitat(sb) -> {e: Rezultat}` (открытый период), `schitat_razr` (разработка), `stavka_fn`, `doc`, `reestr`, `prosmotry`, `vhod`, `spisok`, `bumagi` — для проверок на синтетике."""
    from . import krug
    istochnik = istochnik or vorota.realnyj_istochnik(**{k: x for k, x in (("doc", doc), ("reestr", reestr)) if x})
    doc, reestr = Path(doc or d.DOC_PRAVILA), Path(reestr or d.REESTR)
    rows = {x: vu.dopusk(x, istochnik, reestr) for x in dict.fromkeys((s1, s2))}                 # отказ — до записи реестра просмотров и до чтения
    vdir, kat = Path(varianty_dir or krug.VARIANTY), Path(vhod or out)
    sp = pst.zagruzit(spisok or doc / "PARA_PAKET_stroki.json")
    if sp["para"] != {"S1": s1, "S2": s2}:
        raise Otkaz(f"список строк составлен для пары {sp['para']}, запрошена {s1}/{s2}")
    baza, sha_k, put = pst.para_sborka(vdir, s1, s2), istochnik.sha_koda(), Path(prosmotry or doc / "PROSMOTRY.csv")
    zap = lambda nuzhno: [vu.zapisat_prosmotry(put, x, nuzhno, sha_k, rows[x]["sha_dannyh"]) for x in rows]
    env, staroe = istochnik.TOKEN_ENV, os.environ.get(istochnik.TOKEN_ENV)
    os.environ[env] = d._token([rows[s1][p] for p in d.REESTR_POLYA])
    try:
        zap([("para_gody", "gody")])                                                                  # ДО чтения данных
        if schitat is None:
            schitat, stavka_fn = vu._schetchik(istochnik, stavka_fn, sobytiya_tablica)
        if schitat_razr is None:
            schitat_razr = _schetchik_razrabotki()
        sink0, sinkd = [], []
        rez0 = raschitat(schitat, baza, 0, sink0)
        sverit_otkrytyj(kat, vdir, s1, s2, rez0)
        rezd = raschitat(schitat_razr, baza, 0, sinkd)
        sverit_razrabotku(kat, s1, s2, rezd)
        zap(nuzhnye(sp, bumagi))                                                                      # ДО чтения остальных строк
        res = schitat_vse(schitat, schitat_razr, baza, sp, bumagi, stavka_fn, rez0, rezd, sink0, sinkd)
    finally:
        if staroe is None:
            os.environ.pop(env, None)
        else:
            os.environ[env] = staroe
    zapisat(out, s1, s2, res)
    return res


def _schetchik_razrabotki():
    """Счёт на данных разработки, как `para_smesh.razrabotka_real`: с дивидендами по флагу сборки, календарная шкала."""
    from . import krug, pokazateli_schet as ps
    from .stavka_razrabotka import stavka
    ist = krug.istochnik_razrabotki()
    return lambda v: ps.schitat_variant(ist, v, ps.RAZRABOTKA, stavka, shkala="kalendarnaya")


def main(argv=None):
    ap = argparse.ArgumentParser(description="K65: пакет пары S1/S2 на 2022–03.02.2026 и разработке (чтение открытого периода)")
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
