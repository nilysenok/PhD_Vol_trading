"""K13: сценарий ворот — единственный код, читающий файл ворот. `python3 -m moex_volatility.kontr.pravila.vorota --variant <id> --out <каталог>`.

Порядок: (1) карточка `varianty/<id>.json` обязана существовать и читаться; (2) токен `dannye_tf.vydat_token(id)` — он сам отказывает без
KARTOCHKA в git, без `VERIFY_<id>.md` со строкой «ВЕРДИКТ: подтверждено» и при повторе (вариант уже в реестре), и ДО выдачи пишет строку
в `VOROTA_REESTR.csv`; (3) токен — в окружение; (4) расчёт тем же кодом, что на разработке, период 03.01.2022–03.02.2026 (подбираемое — по
прошлому, 2026 — по данным до конца 2025: окно отбора года Y кончается 31 декабря Y−1); (5) `VOROTA_<id>.csv` (оба исполнения, те же столбцы,
что KRUG), `VOROTA_<id>_gody.csv` (Шарп по годам 2022, 2023, 2024, 2025, 01–02.2026), `VOROTA_<id>_tikery.csv` (17 бумаг) и
`VOROTA_<id>_tikery_gody.csv` (доходность и просадка бумаги по годам). Без токена не работает.

K19: (1) замок — до выдачи токена сверяются `sha_koda`, `sha_dannyh`, `sha_varianta_json` из `VERIFY_<id>.md` с текущими; (2) за один прогон — оба
определения (основное с дивидендами; справочное `VOROTA_<id>_bezdiv*`), `VOROTA_<id>_momenty.csv`, `VOROTA_<id>_div_sverka.csv` (сводка без цен).

K20: шкала «в год» — календарная; за открытие три среза одного расчёта (`srezy.py`: `osnovnoj`, `2022_2025`, `2026_01_02`); `VOROTA_<id>*.csv` — строка =
срез × исполнение (столбец `srez`), `_tikery` — по срезам `osnovnoj` и `2022_2025`, `_momenty` — для них же (столбцы `let`, `srez`).
"""
import argparse
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import bez_luchshih, krug, para, pokazateli, pokazateli_schet as ps, sborka_tablica, sborka_zagruzka, signaly, srezy, stavka_klyuchevaya, variant


class Otkaz(PermissionError):
    pass


def realnyj_istochnik(**kw):
    """Источник данных и токенов — `dannye_tf` (kw: katalog, reestr, doc — для проверок на временных каталогах)."""
    from . import dannye_tf as d
    pick = lambda *k: {x: kw[x] for x in k if x in kw}
    return SimpleNamespace(
        vydat_token=lambda vid, zamok=None: d.vydat_token(vid, zamok=zamok, **pick("reestr", "doc", "kod", "dannye_")),
        verify_put=lambda vid: Path(kw.get("doc") or d.DOC_PRAVILA) / f"VERIFY_{vid}.md",     # K19: замок хэшей
        sha_koda=lambda: kw.get("kod") or d.sha_koda(),
        sha_dannyh=lambda: kw.get("dannye_") or d.sha_dannyh(),
        zagruzit=lambda tf, chast: d.zagruzit(tf, chast, **pick("katalog", "reestr")),
        zagruzit_indeks=lambda tf, chast: d.zagruzit_indeks(tf, chast, **pick("katalog", "reestr")),
        TOKEN_ENV=d.TOKEN_ENV)


def _tikery_gody(v, rez):
    """Доходность и просадка бумаги по календарным годам; доходность — в год по шкале K20 (G года: полный год — 1, 2026 — по 03.02)."""
    out = []
    for e in sorted(rez):
        kal = rez[e].kal
        for sid, rs in (("S1", rez[e].S1), ("S2", rez[e].S2)):
            for t in rs.bumagi:
                r = rs.ryady[t]
                god = pd.DatetimeIndex(r["dni"]).year.values
                for g in sorted(set(god)):
                    net = r["net"][god == g]
                    cum = np.cumsum(net)
                    let = pokazateli.let_perioda(max(pd.Timestamp(int(g), 1, 1), kal[0]), min(pd.Timestamp(int(g), 12, 31), kal[1]))
                    out.append({"variant": v.id, "ispolnenie": ps.ISPOLNENIYA[e], "strategiya": sid, "tiker": t, "god": int(g),
                                "dohodnost_pct": float(net.sum()) * 100 / let, "prosadka_pct": float(np.max(np.maximum.accumulate(cum) - cum)) * 100})
    return out


ZAMOK_STROKA = re.compile(r"^[\s>*\-`]*(sha_koda|sha_dannyh|sha_varianta_json):\s*`?([0-9A-Fa-f]+)`?\s*$")


def proverit_zamok(verify, tekushchie):
    """K19: хэши, записанные в `VERIFY_<id>.md` (строки `sha_koda: <hex>`, `sha_dannyh: <hex>`, `sha_varianta_json: <hex>`), равны текущим
    `tekushchie` ({имя: hex}); нет строки или хэш другой — `Otkaz`. Вызывается до записи реестра и до чтения данных."""
    verify = Path(verify)
    zapisano = {k: [] for k in tekushchie}
    for ln in verify.read_text(encoding="utf-8").splitlines() if verify.exists() else []:
        m = ZAMOK_STROKA.match(ln)
        if m and m.group(1) in zapisano:
            zapisano[m.group(1)].append(m.group(2).lower())
    for imya, tek in tekushchie.items():
        if not zapisano[imya]:
            raise Otkaz(f"замок: в {verify.name} нет строки «{imya}: <hex>»")
        if any(z != str(tek).lower() for z in zapisano[imya]):
            raise Otkaz(f"замок: {imya} в {verify.name} не равен текущему (код, данные или карточка изменились после проверки)")


def _zapisat_otkrytie(out, vid, para_rez, sverka, bez_n=None, para_prezh=None):
    """Файлы открытия: основное определение (формат прежний), справочное `_bezdiv`, `_momenty`, `_div_sverka`; K30: при `bez_n` — `_bez_luchshih`.
    K32a: при `para_prezh` (та же пара на прежнем ряде ставки) в `VOROTA_<id>*.csv` — столбцы `…_prezhnyaya_stavka` (Шарп S1, S2, мера, планка)."""
    (vo, rez), (vb, rez_b) = para_rez
    if bez_n:                                        # K30: срез × определение × исполнение × стратегия; у каждого среза свои лучшие дни
        bl = []
        for imya in srezy.SREZY:
            for opr, r in ((para.IMYA[True], rez), (para.IMYA[False], rez_b)):
                bl += bez_luchshih.stroki(vid, {e: srezy.srez(x, imya) for e, x in r.items()}, opr, bez_n, imya)
        bez_luchshih.zapisat(out, f"VOROTA_{vid}_bez_luchshih", bl, vorota=True)
    kol = srezy.kolonki_vorot()
    if para_prezh:
        kol = kol + [k + stavka_klyuchevaya.SUFFIKS for k in stavka_klyuchevaya.KOLONKI_PREZHNEJ]
    for i, (suf, v, r) in enumerate((("", vo, rez), ("_bezdiv", vb, rez_b))):
        a, b, c = srezy.tablicy(v, r)                                            # K20: срез × исполнение (три среза одного расчёта)
        if para_prezh:
            stavka_klyuchevaya.dobavit_prezhnyuyu(a, srezy.tablicy(*para_prezh[i])[0])
        krug.zapisat(out, f"VOROTA_{vid}{suf}", a, b, c, kol)
        pd.DataFrame(_tikery_gody(v, r)).to_csv(Path(out) / f"VOROTA_{vid}{suf}_tikery_gody.csv", index=False, float_format="%.10g",
                                                lineterminator="\n")
    mom = []
    for imya in (srezy.OSNOVNOJ, srezy.DO_2025):
        mom += para.momenty(vid, {e: srezy.srez(x, imya) for e, x in rez.items()}, para.IMYA[True], imya)
        mom += para.momenty(vid, {e: srezy.srez(x, imya) for e, x in rez_b.items()}, para.IMYA[False], imya)
    if isinstance(vo, sborka_zagruzka.Sborka):       # K29: срезы `osnovnoj` и `2022_2025`, оба определения
        sb = []
        for imya in (srezy.OSNOVNOJ, srezy.DO_2025):
            for opr, r in ((para.IMYA[True], rez), (para.IMYA[False], rez_b)):
                sb += sborka_tablica.stroki(vid, r, opr, imya, srezy.GRANICY[imya])
        sborka_tablica.zapisat(out, f"VOROTA_{vid}_sborka", sb, vorota=True)
    para.zapisat_tablicu(out, f"VOROTA_{vid}_momenty", mom, para.KOLONKI_MOMENTOV_V)
    para.zapisat_tablicu(out, f"VOROTA_{vid}_div_sverka", sverka, para.KOLONKI_SVERKI)


def zapusk(variant_id, out, istochnik=None, varianty_dir=None, stavka_fn=None, sobytiya_tablica=None, bez_luchshih_dnej=None, stavka_prezh=None):
    """Открыть ворота варианту (один раз): оба исполнения и оба определения (с дивидендами — основное, без — рядом) за один прогон.
    Возвращает {e: Rezultat} основного определения; при отказе — исключение `Otkaz`/PermissionError до чтения данных.
    `sobytiya_tablica` — только для тестов на синтетике (готовая таблица дивидендов вместо файла).
    K30: `bez_luchshih_dnej` = N (целое ≥ 1; по умолчанию None — файла нет) — ещё `VOROTA_<id>_bez_luchshih.csv`; проверяется до выдачи токена."""
    if bez_luchshih_dnej is not None:
        bez_luchshih.chislo({"bez_luchshih_dnej": bez_luchshih_dnej})
    if not re.fullmatch(r"[A-Za-z0-9_.\-]+", variant_id or ""):
        raise Otkaz(f"имя варианта {variant_id!r} недопустимо")
    istochnik = istochnik or realnyj_istochnik()
    kart = Path(varianty_dir or krug.VARIANTY) / f"{variant_id}.json"
    if not kart.exists():
        raise Otkaz(f"нет карточки варианта {kart}")
    v = sborka_zagruzka.zagruzit(kart)         # K29: карточка варианта либо сборки
    if v.id != variant_id:
        raise Otkaz(f"id в карточке {v.id!r} не равен {variant_id!r}")
    from . import dannye_tf

    def zamok():
        proverit_zamok(istochnik.verify_put(variant_id), {"sha_koda": istochnik.sha_koda(), "sha_dannyh": istochnik.sha_dannyh(),
                                                          "sha_varianta_json": sborka_zagruzka.hesh_json(kart)})      # K29: у сборки — и файлы членов
    # отказывает без проверки / карточки в git / при повторе / при расхождении хэшей замка; пишет реестр ДО выдачи
    token = istochnik.vydat_token(variant_id, zamok=zamok)
    env = istochnik.TOKEN_ENV
    staroe = os.environ.get(env)
    os.environ[env] = token
    try:
        if stavka_fn is None:          # K32a: основной ряд — ключевая по датам вступления; прежний ряд — отдельными столбцами
            from .stavka_razrabotka import stavka as stavka_fn, stavka_prezhnyaya as stavka_prezh
        ist = krug.istochnik(lambda tf: istochnik.zagruzit(tf, "vorota"), lambda tf: istochnik.zagruzit_indeks(tf, "vorota"),
                             dannye_tf.VOROTA_KONEC, sobytiya_tablica)
        para_rez = para.schitat_paru(ist, v, ps.VOROTA, stavka_fn, shkala="kalendarnaya")      # K20: ворота — всегда календарная шкала
        para_prezh = None
        if stavka_prezh is not None:
            (pv1, pr1), (pv2, pr2) = para.schitat_paru(ist, v, ps.VOROTA, stavka_prezh, shkala="kalendarnaya")
            para_prezh = ((pv1, pr1), (pv2, pr2))
        sverka = para.div_sverka(ist, v.den, variant.BUMAGI, dannye_tf.VOROTA_START, dannye_tf.VOROTA_KONEC)
    finally:
        if staroe is None:
            os.environ.pop(env, None)
        else:
            os.environ[env] = staroe
    _zapisat_otkrytie(out, variant_id, para_rez, sverka, bez_luchshih_dnej, para_prezh)
    return para_rez[0][1]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Открыть ворота одному варианту (один раз)")
    ap.add_argument("--variant", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--varianty", default=None)
    ap.add_argument("--bez-luchshih", type=int, default=None, help="K30: N лучших дней — дополнительно VOROTA_<id>_bez_luchshih.csv (по умолчанию файла нет)")
    a = ap.parse_args(argv)
    try:
        zapusk(a.variant, a.out, varianty_dir=a.varianty, bez_luchshih_dnej=a.bez_luchshih)
    except PermissionError as e:
        print(f"ОТКАЗ: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
