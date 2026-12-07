"""K32a (К-034): пересчёт открытых вариантов на основном ряде ставки (ключевая по датам вступления) — команда сценария ворот.
`python3 -m moex_volatility.kontr.pravila.vorota_stavka --out docs/plany/kontr/pravila` → `VOROTA_STAVKA.csv`.

Строка = вариант × определение × исполнение × период (`osn` = 2022-01-03…2026-02-03, `2022_2025`, годы 2022…2025, `2026_yanv_fevr`): Шарп S1 и S2, мера и
планка на основном ряде и на прежнем (`…_prezhnyaya_stavka`). Сохранённых дневных рядов ворот нет (в файлах открытий — только итоги), поэтому каждый вариант
пересчитывается тем же кодом ворот (`pokazateli_schet.schitat_variant`, период ворот), по два раза: основной ряд и прежний. Порядок: (1) допуск — вариант числится
в `VOROTA_REESTR.csv`, `sha_dannyh` прежний (иначе `Otkaz`); (2) строки чтений (`vid = pereschet_stavki`) пишутся в `PROSMOTRY.csv` ДО чтения данных;
(3) токен — из строки реестра варианта; (4) расчёт; (5) сверка: Шарп (S1, S2), мера, планка на прежнем ряде равны числам в `VOROTA_<id>*.csv` и `_gody.csv`
(допуск 1e-9, относительный для больших) — иначе `Otkaz` и файл не пишется. Открытие № 1 (C08) — старого формата (шкала «252», одно определение, без срезов): для
него считаются те же период `osn` и годы в шкале «252» (столбец `shkala`).
"""
import argparse
import csv
import dataclasses
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import dannye_tf as d, krug, mera, para, pokazateli_schet as ps, sborka_zagruzka, srezy, stavka_klyuchevaya as sk, vorota, vorota_ustoj as vu

Otkaz = vorota.Otkaz
VID, CHTO = "pereschet_stavki", "stavka_osnovnoj_ryad"
GODY = (2022, 2023, 2024, 2025)
IMENA_SREZOV = {srezy.OSNOVNOJ: "osn", srezy.DO_2025: "2022_2025", srezy.JAN_FEV_2026: "2026_yanv_fevr"}
OBRATNO = {v: k for k, v in IMENA_SREZOV.items()}
K6 = ["S1_sharpe_izbytochnyj", "S2_sharpe_izbytochnyj", "mera", "planka"]
KOLONKI = ["variant", "opredelenie", "ispolnenie", "period", "shkala"] + K6 + [k + sk.SUFFIKS for k in K6]
TOL = 1e-9
NAN = float("nan")


def _pokazateli(r, imya):
    """(Шарп S1, Шарп S2, мера, планка) среза `imya` результата r; у `2026_01_02` мера и планка не определены (пусто)."""
    x = srezy.srez(r, imya) if r.shkala == "kalendarnaya" else r
    s1, s2 = x.S1.shest, x.S2.shest
    if imya == srezy.JAN_FEV_2026:
        return s1["sharpe_izbytochnyj"], s2["sharpe_izbytochnyj"], NAN, NAN
    _, m, pl, _ = mera.ocenka(s1, s2, 0, 0)
    return s1["sharpe_izbytochnyj"], s2["sharpe_izbytochnyj"], m, pl


def _god(r, g):
    return (r.gody["S1"].get(g, NAN), r.gody["S2"].get(g, NAN), NAN, NAN)


def stroki_opredeleniya(vid, opr, ro, rp):
    """Строки одного определения по {e: Rezultat} основного (ro) и прежнего (rp) рядов: периоды osn, 2022_2025, 2022…2025, 2026_yanv_fevr."""
    out = []
    for e in sorted(ro):
        kal = ro[e].shkala == "kalendarnaya"
        periody = [(srezy.OSNOVNOJ, None)] + ([(srezy.DO_2025, None)] if kal else []) + [(None, g) for g in GODY] \
            + ([(srezy.JAN_FEV_2026, None)] if kal else [])
        for imya, g in periody:
            a, b = (_pokazateli(ro[e], imya), _pokazateli(rp[e], imya)) if g is None else (_god(ro[e], g), _god(rp[e], g))
            row = {"variant": vid, "opredelenie": opr, "ispolnenie": ps.ISPOLNENIYA[e], "period": IMENA_SREZOV[imya] if g is None else str(g),
                   "shkala": ro[e].shkala}
            row.update(zip(K6, a))
            row.update(zip([k + sk.SUFFIKS for k in K6], b))
            out.append(row)
    return out


def staryj_format(doc, vid):
    """Файл открытия без столбца `srez` (открытие № 1, до K19/K20): шкала «252», одно определение, без срезов."""
    with open(Path(doc) / f"VOROTA_{vid}.csv", newline="", encoding="utf-8") as f:
        return "srez" not in next(csv.reader(f))


def schitat_varianta(v, staryj, schitat, stavka_o, stavka_p):
    """Строки варианта: оба определения (у старого формата — одно, как в его карточке)."""
    shk = "252" if staryj else "kalendarnaya"
    varianty = [(bool(v.dividendy), v)] if staryj else [(x, dataclasses.replace(v, dividendy=x)) for x in (True, False)]
    out = []
    for x, vx in varianty:
        out += stroki_opredeleniya(v.id, para.IMYA[x], schitat(vx, stavka_o, shk), schitat(vx, stavka_p, shk))
    return out


def _ravny(a, b):
    a, b = float(a), float(b)
    return (a != a and b != b) or abs(a - b) <= TOL * max(1.0, abs(b))


def sverit(stroki, doc):
    """Расхождения (список строк) Шарпа, меры и планки на прежнем ряде с `VOROTA_<id>*.csv` / `_gody.csv` в каталоге `doc`; пусто — совпало. Возврат: (расхождения, число сверенных строк)."""
    doc, bad, n = Path(doc), [], 0
    for (vid, opr), g in pd.DataFrame(stroki).groupby(["variant", "opredelenie"], sort=False):
        staryj = staryj_format(doc, vid)
        suf = "_bezdiv" if (opr == para.IMYA[False] and not staryj) else ""
        f = pd.read_csv(doc / f"VOROTA_{vid}{suf}.csv")
        if staryj:
            f["srez"] = srezy.OSNOVNOJ
        fg = pd.read_csv(doc / f"VOROTA_{vid}{suf}_gody.csv")
        for r in g.itertuples(index=False):
            r = r._asdict()
            if r["period"] in OBRATNO:
                x = f[(f["ispolnenie"] == r["ispolnenie"]) & (f["srez"] == OBRATNO[r["period"]])]
                est = {k: x[k].iloc[0] for k in K6} if len(x) == 1 else None
            else:
                x = fg[(fg["ispolnenie"] == r["ispolnenie"]) & (fg["god"] == int(r["period"]))].set_index("strategiya")["sharpe_izbytochnyj"]
                est = {"S1_sharpe_izbytochnyj": x.get("S1", NAN), "S2_sharpe_izbytochnyj": x.get("S2", NAN), "mera": NAN, "planka": NAN}
            n += 1
            if est is None:
                bad.append(f"{vid} {opr} {r['ispolnenie']} {r['period']}: нет строки в файле открытия")
                continue
            for k in K6:
                mine = r[k + sk.SUFFIKS]
                if r["period"] == "2026_yanv_fevr" and k in ("mera", "planka"):
                    continue
                if not _ravny(mine, est[k]):
                    bad.append(f"{vid} {opr} {r['ispolnenie']} {r['period']} {k}: прежний ряд {mine!r} ≠ файл {est[k]!r}")
    return bad, n


def spisok_variantov(reestr):
    return sorted({r["variant"] for r in d._chitat_reestr(reestr)})


def _schetchik(istochnik, sobytiya_tablica):
    ist = krug.istochnik(lambda tf: istochnik.zagruzit(tf, "vorota"), lambda tf: istochnik.zagruzit_indeks(tf, "vorota"), d.VOROTA_KONEC, sobytiya_tablica)
    return lambda v, st, shkala: ps.schitat_variant(ist, v, ps.VOROTA, st, shkala=shkala)


def zapusk(out, istochnik=None, varianty_dir=None, doc=None, reestr=None, prosmotry=None, schitat=None, stavka_o=None, stavka_p=None,
           ids=None, povtor=0, sobytiya_tablica=None):
    """Пересчитать открытые варианты на основном и прежнем рядах ставки, сверить, записать `VOROTA_STAVKA.csv`. `povtor` — номер повторного запуска
    (чтение пишется в `PROSMOTRY.csv` как новое). Остальные параметры — для проверок на синтетике."""
    from .stavka_razrabotka import stavka, stavka_prezhnyaya
    stavka_o, stavka_p = stavka_o or stavka, stavka_p or stavka_prezhnyaya
    istochnik = istochnik or vorota.realnyj_istochnik(**{k: x for k, x in (("doc", doc), ("reestr", reestr)) if x})
    doc, reestr = Path(doc or d.DOC_PRAVILA), Path(reestr or d.REESTR)
    ids = ids or spisok_variantov(reestr)
    stroki_reestra = {vid: vu.dopusk(vid, istochnik, reestr) for vid in ids}
    karty = {}
    for vid in ids:
        kart = Path(varianty_dir or krug.VARIANTY) / f"{vid}.json"
        if not kart.exists():
            raise Otkaz(f"нет карточки варианта {kart}")
        karty[vid] = sborka_zagruzka.zagruzit(kart)
    sha_k = istochnik.sha_koda()
    chto = CHTO + (f"_povtor{povtor}" if povtor else "")
    for vid in ids:                                                      # ВСЕ чтения записаны ДО первого чтения данных
        vu.zapisat_prosmotry(prosmotry or doc / "PROSMOTRY.csv", vid, [(VID, chto)], sha_k, stroki_reestra[vid]["sha_dannyh"])
    schitat = schitat or _schetchik(istochnik, sobytiya_tablica)
    env, staroe = istochnik.TOKEN_ENV, os.environ.get(istochnik.TOKEN_ENV)
    stroki = []
    try:
        for vid in ids:
            os.environ[env] = d._token([stroki_reestra[vid][p] for p in d.REESTR_POLYA])
            stroki += schitat_varianta(karty[vid], staryj_format(doc, vid), schitat, stavka_o, stavka_p)
    finally:
        if staroe is None:
            os.environ.pop(env, None)
        else:
            os.environ[env] = staroe
    bad, n = sverit(stroki, doc)
    if bad:
        raise Otkaz(f"сверка с прежними числами не прошла ({len(bad)} расхождений из {n}); первые: " + "; ".join(bad[:5]))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(stroki, columns=KOLONKI).to_csv(out / "VOROTA_STAVKA.csv", index=False, float_format="%.10g", lineterminator="\n")
    print(f"сверка с прежними: {len(ids)} из {len(ids)} вариантов ({n} строк)")
    return stroki


def main(argv=None):
    ap = argparse.ArgumentParser(description="K32a: открытые варианты на основном ряде ставки, прежний рядом")
    ap.add_argument("--out", required=True)
    ap.add_argument("--varianty", default=None)
    ap.add_argument("--povtor", type=int, default=0, help="номер повторного запуска (чтение — новая строка PROSMOTRY.csv)")
    a = ap.parse_args(argv)
    try:
        zapusk(a.out, varianty_dir=a.varianty, povtor=a.povtor)
    except PermissionError as e:
        print(f"ОТКАЗ: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
