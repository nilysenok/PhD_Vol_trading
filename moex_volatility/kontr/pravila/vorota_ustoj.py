"""K33 (К-034): точная устойчивость уже открытого варианта на 2022-01-03 … 2026-02-03 — отдельная команда сценария ворот.
`python3 -m moex_volatility.kontr.pravila.vorota_ustoj --variant I06 --out docs/plany/kontr/pravila`.

Порядок: (1) вариант обязан числиться в `VOROTA_REESTR.csv`, `sha_dannyh` сейчас = записанному при открытии (иначе `Otkaz`, ничего не пишется и не читается);
(2) в `PROSMOTRY.csv` (только дополняется) пишутся строки всех чтений — ДО чтения данных, повтор того же (вариант, вид, что) строк не добавляет;
(3) токен — из строки реестра варианта (новый не выдаётся: открытие было); (4) счёт: без каждой из 17 бумаг (оба определения, оба исполнения), сдвиг
параметров (список — как у пакета на разработке, с дивидендами), блочный бутстрап (с дивидендами). Ставка — `stavka_razrabotka.stavka` (его читает и
сценарий ворот); определения — общие функции движка (`vorota_ustoj_schet.py`). Выходы: `PAKET_<id>_ustoj_2226_{bez_bumagi,sdvig,butstrap}.csv`, `….md`.
"""
import argparse
import csv
import dataclasses
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd

from . import dannye_tf as d, para, pokazateli_schet as ps, sborka_zagruzka, variant, vorota, vorota_ustoj_schet as sc
from .paket_tablicy import shapka, v_kod

Otkaz = vorota.Otkaz
POLYA = ["variant", "vid", "chto", "vremya", "sha_koda", "sha_dannyh"]
BUTSTRAP_CHTO = "portfel_S1_S2"
PERIOD = "2022-01-03…03.02.2026"
KW = dict(index=False, lineterminator="\n", float_format="%.10g")


def dopusk(vid, istochnik, reestr):
    """Строка реестра ворот варианта; отказ — вариант не числится в реестре или `sha_dannyh` не равен записанному при открытии. Данные не читает."""
    if not re.fullmatch(r"[A-Za-z0-9_.\-]+", vid or ""):
        raise Otkaz(f"имя варианта {vid!r} недопустимо")
    stroki = [r for r in d._chitat_reestr(reestr) if r["variant"] == vid]
    if not stroki:
        raise Otkaz(f"вариант {vid} не числится в {Path(reestr).name}: открытие не было, устойчивость на открытом периоде не считается")
    if any(r["sha_dannyh"] != istochnik.sha_dannyh() for r in stroki):
        raise Otkaz(f"хэш данных не совпал с проверкой сборки (строка реестра {vid})")
    return stroki[0]


def nuzhnye(imena_sdvigov):
    """[(вид, что)] всех чтений: 17 бумаг, сдвиги, бутстрап."""
    return ([("bez_bumagi", t) for t in variant.BUMAGI] + [("sdvig", s) for s in imena_sdvigov] + [("butstrap", BUTSTRAP_CHTO)])


def zapisat_prosmotry(path, vid, nuzhno, sha_k, sha_d):
    """Дописать в реестр просмотров недостающие (вариант, вид, что) ДО чтения данных; возвращает число добавленных строк. Файл только дополняется."""
    path = Path(path)
    est = set()
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            est = {(r["variant"], r["vid"], r["chto"]) for r in csv.DictReader(f)}
    novye = [(v, c) for v, c in nuzhno if (vid, v, c) not in est]
    if novye:
        path.parent.mkdir(parents=True, exist_ok=True)
        pervyj = not path.exists() or path.stat().st_size == 0
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            if pervyj:
                w.writerow(POLYA)
            for v, c in novye:
                w.writerow([vid, v, c, time.strftime("%Y-%m-%dT%H:%M:%S%z"), sha_k, sha_d])
            f.flush()
            os.fsync(f.fileno())
    return len(novye)


def _schetchik(istochnik, stavka_fn, sobytiya_tablica):
    """(schitat(v) → {e: Rezultat}, stavka_fn): тот же расчёт, что в воротах (календарная шкала, период ворот); ставка — из общих функций движка."""
    from . import krug
    if stavka_fn is None:
        from .stavka_razrabotka import stavka as stavka_fn
    ist = krug.istochnik(lambda tf: istochnik.zagruzit(tf, "vorota"), lambda tf: istochnik.zagruzit_indeks(tf, "vorota"), d.VOROTA_KONEC, sobytiya_tablica)
    return (lambda v: ps.schitat_variant(ist, v, ps.VOROTA, stavka_fn, shkala="kalendarnaya")), stavka_fn


def svyazi(p):
    """Связи бумаг в одной стратегии, из-за которых «без бумаги» по готовым рядам ≠ пересчёту без неё: [(имя, принято?)]. K40, принято: связь через `maks_signalov` (счёт
    сигналов по 17 бумагам отдельным проходом) читается так: из результата убирается бумага X, фильтр дня не пересчитывается — портфель из 16 при том же счёте по 17."""
    out = [("parametry", p.parametry.rezhim != "postoyannye"), ("rang", p.rang is not None), ("otbor.n_sil", p.otbor.n_sil is not None),
           ("otbor.pribylnost", p.otbor.pribylnost is not None), ("otbor.oborot", getattr(p.otbor, "oborot", None) is not None)]
    out += [(f"{b}.maks_signalov", False) for b in ("razryv_otkr", "impuls", "polosa_chas", "polosa_den") if getattr(getattr(p, b, None), "maks_signalov", None) is not None]
    return out


def proverit_variant(v):
    """«Без бумаги» пересчитывается по готовым рядам бумаг — верно, если бумаги не связаны между собой (фиксированные параметры, без недельного ранга и отбора по рангу);
    K40: связь через `maks_signalov` принята (`svyazi`)."""
    if isinstance(v, sborka_zagruzka.Sborka):
        raise Otkaz("сборка: устойчивость по рядам бумаг не определена")
    for s in sc.SID:
        for imya, plohaya in svyazi(getattr(v, s)):
            if plohaya:
                raise Otkaz(f"{s}: {imya} — параметры не постоянные либо бумаги связаны рангом или отбором: «без бумаги» по готовым рядам не равно пересчёту")


def zapusk(vid, out, istochnik=None, varianty_dir=None, doc=None, reestr=None, prosmotry=None, schitat=None, stavka_fn=None, sobytiya_tablica=None):
    """Считать устойчивость открытого варианта. `schitat`, `stavka_fn`, `sobytiya_tablica`, `doc`, `reestr`, `prosmotry` — для проверок на синтетике."""
    from . import krug
    istochnik = istochnik or vorota.realnyj_istochnik(**{k: x for k, x in (("doc", doc), ("reestr", reestr)) if x})
    doc, reestr = Path(doc or d.DOC_PRAVILA), Path(reestr or d.REESTR)
    row = dopusk(vid, istochnik, reestr)
    kart = Path(varianty_dir or krug.VARIANTY) / f"{vid}.json"
    if not kart.exists():
        raise Otkaz(f"нет карточки варианта {kart}")
    v = sborka_zagruzka.zagruzit(kart)
    proverit_variant(v)
    csv_sdvig = doc / f"USTOJCHIVOST_{vid}_sdvig.csv"
    if not csv_sdvig.exists():
        raise Otkaz(f"нет {csv_sdvig.name}: список сдвигов берётся у пакета на разработке")
    spisok = sc.spisok_sdvigov(csv_sdvig)
    sha_k = istochnik.sha_koda()
    zapisat_prosmotry(prosmotry or doc / "PROSMOTRY.csv", vid, nuzhnye([s[0] for s in spisok]), sha_k, row["sha_dannyh"])    # ДО чтения данных
    env, staroe = istochnik.TOKEN_ENV, os.environ.get(istochnik.TOKEN_ENV)
    os.environ[env] = d._token([row[p] for p in d.REESTR_POLYA])
    try:
        schitat, stavka_fn = (schitat, stavka_fn) if schitat else _schetchik(istochnik, stavka_fn, sobytiya_tablica)
        s_div, bez_div = (dataclasses.replace(v, dividendy=x) for x in (True, False))
        baza = {x: schitat(vx) for x, vx in ((True, s_div), (False, bez_div))}
        bb = sc.bez_bumagi(vid, para.IMYA[True], baza[True], stavka_fn) + sc.bez_bumagi(vid, para.IMYA[False], baza[False], stavka_fn)
        sd = sc.sdvigi(vid, schitat, s_div, spisok, baza[True])
        bs = sc.butstrap(vid, para.IMYA[True], baza[True])
    finally:
        if staroe is None:
            os.environ.pop(env, None)
        else:
            os.environ[env] = staroe
    zapisat(out, vid, bb, sd, bs, sha_k, row["sha_dannyh"])
    return bb, sd, bs


def _f(x, w, dec=2):
    return f"{'—':>{w}}" if x != x else f"{x:{w}.{dec}f}"


def _tab_bez(df):
    st = [f"{'без бумаги':<12}{'S1 Шарп':>9}{'дох,%':>7}{'S2 Шарп':>9}{'дох,%':>7}"]
    a, b = (df[df["strategiya"] == s].set_index("bez_bumagi") for s in sc.SID)
    for t in a.index:
        st.append(f"{t:<12}" + "".join(f"{_f(x.loc[t, 'sharpe_izbytochnyj'], 9)}{_f(x.loc[t, 'dohodnost_pct'], 7)}" for x in (a, b)))
    return v_kod(st)


def _tab_sdvig(df):
    st = [f"{'сдвиг':<22}{'исп.':>5}{'S1':>6}{'S2':>6}{'сд.S1':>6}{'сд.S2':>6}{'мин4':>6}"]
    for r in df.itertuples():
        st.append(f"{r.sdvig:<22}{'зак.' if r.ispolnenie == 'zakrytie_t' else 'след.':>5}{_f(r.sharpe_izbytochnyj_S1, 6)}{_f(r.sharpe_izbytochnyj_S2, 6)}"
                  f"{_f(r.sdelok_S1, 6, 0)}{_f(r.sdelok_S2, 6, 0)}{_f(r.min4, 6)}")
    return v_kod(st)


def _tab_butstrap(df):
    st = [f"{'':<13}{'Шарп':>6}{'SE':>6}{'2,5%':>7}{'97,5%':>7}{'>0':>7}{'>0,5':>7}"]
    for r in df.itertuples():
        nazv = ("зак. " if r.ispolnenie == "zakrytie_t" else "след. ") + r.strategiya.replace(" и S2 оба", " оба")
        st.append(f"{nazv:<13}{_f(r.sharpe, 6)}{_f(r.se, 6)}{_f(r.p2_5, 7)}{_f(r.p97_5, 7)}{_f(r.dolya_gt0 * 100, 6, 1)}%{_f(r.dolya_gt0_5 * 100, 6, 1)}%")
    return v_kod(st)


def zapisat(out, vid, bb, sd, bs, sha_k, sha_d):
    """Три csv и md: таблицы не шире 60 знаков, под каждой — период, определение, исполнение, источник."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fr = {"bez_bumagi": pd.DataFrame(bb), "sdvig": pd.DataFrame(sd), "butstrap": pd.DataFrame(bs)}
    for k, df in fr.items():
        df.to_csv(out / f"PAKET_{vid}_ustoj_2226_{k}.csv", **KW)
    isp = {"zakrytie_t": "закрытие t", "otkrytie_t1": "следующий бар"}
    md = [f"# PAKET_{vid} — точная устойчивость на 2022–03.02.2026", "",
          f"Статус: открытый период, просмотр (чтения записаны в `PROSMOTRY.csv`, в поправку включить). Версия кода (sha_koda): `{sha_k}`. "
          f"Хэш данных ворот (sha_dannyh): `{sha_d}`. Команда: `python3 -m moex_volatility.kontr.pravila.vorota_ustoj --variant {vid} --out …`.", "",
          "## 1. Без каждой бумаги (портфель из 16, веса 1/16)", ""]
    for opr in (para.IMYA[True], para.IMYA[False]):
        for e, nm in isp.items():
            x = fr["bez_bumagi"]
            md += [f"{opr}, {nm}:", "", *_tab_bez(x[(x["opredelenie"] == opr) & (x["ispolnenie"] == e)]), "",
                   shapka(PERIOD, opr.replace("_", " "), nm, f"`PAKET_{vid}_ustoj_2226_bez_bumagi.csv`") + " Шарп избыточный годовой, календарная шкала, ddof = 1.", ""]
    md += ["## 2. Сдвиг параметров на один шаг", "", *_tab_sdvig(fr["sdvig"]), "",
           shapka(PERIOD, "с дивидендами", "закрытие t и следующий бар", f"`PAKET_{vid}_ustoj_2226_sdvig.csv`; список сдвигов — `USTOJCHIVOST_{vid}_sdvig.csv`")
           + " мин4 — наименьший из четырёх Шарпов значения.", "",
           "## 3. Блочный бутстрап дневного ряда портфеля", "", *_tab_butstrap(fr["butstrap"]), "",
           shapka(PERIOD, "с дивидендами", "закрытие t и следующий бар", f"`PAKET_{vid}_ustoj_2226_butstrap.csv`")
           + f" Блок {sc.BLOK}, {sc.N_BOOT} повторов, зерно {sc.ZERNO}; >0, >0,5 — доля повторов с Шарпом выше порога; «оба» — оба Шарпа сразу.", ""]
    (out / f"PAKET_{vid}_ustoj_2226.md").write_text("\n".join(md), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description="K33: точная устойчивость открытого варианта на 2022–03.02.2026")
    ap.add_argument("--variant", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--varianty", default=None)
    a = ap.parse_args(argv)
    try:
        zapusk(a.variant, a.out, varianty_dir=a.varianty)
    except PermissionError as e:
        print(f"ОТКАЗ: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
