"""K13: сценарий ворот — единственный код, читающий файл ворот. `python3 -m moex_volatility.kontr.pravila.vorota --variant <id> --out <каталог>`.

Порядок: (1) карточка `varianty/<id>.json` обязана существовать и читаться; (2) токен `dannye_tf.vydat_token(id)` — он сам отказывает без
KARTOCHKA в git, без `VERIFY_<id>.md` со строкой «ВЕРДИКТ: подтверждено» и при повторе (вариант уже в реестре), и ДО выдачи пишет строку
в `VOROTA_REESTR.csv`; (3) токен — в окружение; (4) расчёт тем же кодом, что на разработке, период 03.01.2022–03.02.2026 (подбираемое — по
прошлому, 2026 — по данным до конца 2025: окно отбора года Y кончается 31 декабря Y−1); (5) `VOROTA_<id>.csv` (оба исполнения, те же столбцы,
что KRUG), `VOROTA_<id>_gody.csv` (Шарп по годам 2022, 2023, 2024, 2025, 01–02.2026), `VOROTA_<id>_tikery.csv` (17 бумаг) и
`VOROTA_<id>_tikery_gody.csv` (доходность и просадка бумаги по годам). Без токена не работает.
"""
import argparse
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import krug, pokazateli_schet as ps, signaly, variant


class Otkaz(PermissionError):
    pass


def realnyj_istochnik(**kw):
    """Источник данных и токенов — `dannye_tf` (kw: katalog, reestr, doc — для проверок на временных каталогах)."""
    from . import dannye_tf as d
    pick = lambda *k: {x: kw[x] for x in k if x in kw}
    return SimpleNamespace(
        vydat_token=lambda vid: d.vydat_token(vid, **pick("reestr", "doc", "kod", "dannye_")),
        zagruzit=lambda tf, chast: d.zagruzit(tf, chast, **pick("katalog", "reestr")),
        zagruzit_indeks=lambda tf, chast: d.zagruzit_indeks(tf, chast, **pick("katalog", "reestr")),
        TOKEN_ENV=d.TOKEN_ENV)


def _tikery_gody(v, rez):
    out = []
    for e in sorted(rez):
        for sid, rs in (("S1", rez[e].S1), ("S2", rez[e].S2)):
            for t in rs.bumagi:
                r = rs.ryady[t]
                god = pd.DatetimeIndex(r["dni"]).year.values
                for g in sorted(set(god)):
                    net = r["net"][god == g]
                    cum = np.cumsum(net)
                    out.append({"variant": v.id, "ispolnenie": ps.ISPOLNENIYA[e], "strategiya": sid, "tiker": t, "god": int(g),
                                "dohodnost_pct": float(net.sum()) * 100, "prosadka_pct": float(np.max(np.maximum.accumulate(cum) - cum)) * 100})
    return out


def zapusk(variant_id, out, istochnik=None, varianty_dir=None, stavka_fn=None):
    """Открыть ворота варианту (один раз). Возвращает {e: Rezultat}; при отказе — исключение `Otkaz`/PermissionError до чтения данных."""
    if not re.fullmatch(r"[A-Za-z0-9_.\-]+", variant_id or ""):
        raise Otkaz(f"имя варианта {variant_id!r} недопустимо")
    istochnik = istochnik or realnyj_istochnik()
    kart = Path(varianty_dir or krug.VARIANTY) / f"{variant_id}.json"
    if not kart.exists():
        raise Otkaz(f"нет карточки варианта {kart}")
    v = variant.zagruzit(kart)
    if v.id != variant_id:
        raise Otkaz(f"id в карточке {v.id!r} не равен {variant_id!r}")
    token = istochnik.vydat_token(variant_id)           # отказывает без проверки / карточки в git / при повторе; пишет реестр ДО выдачи
    env = istochnik.TOKEN_ENV
    staroe = os.environ.get(env)
    os.environ[env] = token
    try:
        if stavka_fn is None:
            from .stavka_razrabotka import stavka as stavka_fn
        from . import dannye_tf
        ist = krug.istochnik(lambda tf: istochnik.zagruzit(tf, "vorota"), lambda tf: istochnik.zagruzit_indeks(tf, "vorota"),
                             dannye_tf.VOROTA_KONEC)
        rez = ps.schitat_variant(ist, v, ps.VOROTA, stavka_fn, es=(0, 1))
    finally:
        if staroe is None:
            os.environ.pop(env, None)
        else:
            os.environ[env] = staroe
    a, b, c = krug.tablicy(v, rez)
    krug.zapisat(out, f"VOROTA_{variant_id}", a, b, c, krug.kolonki_kruga())
    pd.DataFrame(_tikery_gody(v, rez)).to_csv(Path(out) / f"VOROTA_{variant_id}_tikery_gody.csv", index=False, float_format="%.10g",
                                              lineterminator="\n")
    return rez


def main(argv=None):
    ap = argparse.ArgumentParser(description="Открыть ворота одному варианту (один раз)")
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
