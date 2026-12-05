"""K13: команда круга. `python3 -m moex_volatility.kontr.pravila.krug --karta N --out <каталог> [--varianty <каталог карточек>]`.

Читает `docs/plany/kontr/pravila/varianty/KARTOCHKA_N.json` ({"karta": N, "varianty": [id, ...], "popytka_nachalo": 1}) и карточки `<id>.json`,
считает каждый вариант на РАЗРАБОТКЕ при двух исполнениях и пишет `KRUG_N.csv`, `KRUG_N_gody.csv`, `KRUG_N_tikery.csv`.
Файлы детерминированы (порядок — как в карточке, числа `%.10g`, без времени): повторный запуск даёт побайтно тот же файл.
Попытка = вариант × исполнение; № попытки = popytka_nachalo + 2·(индекс варианта) + (0 — закрытие t, 1 — открытие t+1).
Сценарий ворот использует те же `tablicy`, `zapisat` (vorota.py).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import mera, pokazateli, pokazateli_schet as ps, signaly, variant

KOREN = Path(__file__).resolve().parents[3]
VARIANTY = KOREN / "docs" / "plany" / "kontr" / "pravila" / "varianty"
KL6 = ("sharpe_izbytochnyj", "dohodnost_pct", "prosadka_pct", "pribylnyh_pct", "ekspoziciya_pct", "sdelok_v_god")
KL4 = mera.KLYUCHI_MERY
KORO = {"sharpe_izbytochnyj": "sharpe", "dohodnost_pct": "dohodnost", "prosadka_pct": "prosadka", "pribylnyh_pct": "pribylnyh"}


def kolonki_kruga():
    k = ["variant", "ispolnenie", "period_pokazatelej"]
    k += [f"{s}_{x}" for s in ("S1", "S2") for x in KL6]
    k += [f"otst_{s}_{KORO[x]}" for s in ("S1", "S2") for x in KL4]
    k += ["mera", "planka", "malo_sdelok", "korrelyaciya", "sdelok_vsego_S1", "sdelok_vsego_S2"]
    k += [f"sr_sdelka_{m}_pct_{s}" for s in ("S1", "S2") for m in ("do", "posle")]
    k += ["popytka", "hesh_varianta"]
    return k


def tablicy(v, rez, popytka_nachalo=1, nomer=0):
    """(строки KRUG, строки gody, строки tikery) одного варианта по {e: Rezultat}. nomer — индекс варианта в круге."""
    krug, gody, tik = [], [], []
    for e in sorted(rez):
        r = rez[e]
        n1, n2 = r.S1.n_chlenov, r.S2.n_chlenov           # K18: у ансамбля «сделок всего» — сумма сделок членов / N
        ot, m, pl, malo = mera.ocenka(r.S1.shest, r.S2.shest, pokazateli.chislo_sdelok(r.S1.sdelki, n1), pokazateli.chislo_sdelok(r.S2.sdelki, n2))
        s1, s2 = pokazateli.sdelki_itogi(r.S1.sdelki, n1), pokazateli.sdelki_itogi(r.S2.sdelki, n2)
        row = {"variant": v.id, "ispolnenie": ps.ISPOLNENIYA[e], "period_pokazatelej": r.period}
        for sid, rs in (("S1", r.S1), ("S2", r.S2)):
            row.update({f"{sid}_{x}": rs.shest[x] for x in KL6})
        row.update({f"otst_{s}_{KORO[x]}": ot[(s, x)] for s in ("S1", "S2") for x in KL4})
        row.update({"mera": m, "planka": pl, "malo_sdelok": int(malo), "korrelyaciya": r.korr, "sdelok_vsego_S1": s1[0],
                    "sdelok_vsego_S2": s2[0], "sr_sdelka_do_pct_S1": s1[1], "sr_sdelka_posle_pct_S1": s1[2],
                    "sr_sdelka_do_pct_S2": s2[1], "sr_sdelka_posle_pct_S2": s2[2],
                    "popytka": popytka_nachalo + 2 * nomer + e, "hesh_varianta": variant.hesh(v)[:16]})
        krug.append(row)
        for sid, rs in (("S1", r.S1), ("S2", r.S2)):
            for g, sh in sorted(r.gody[sid].items()):
                gody.append({"variant": v.id, "ispolnenie": ps.ISPOLNENIYA[e], "strategiya": sid, "god": g, "sharpe_izbytochnyj": sh})
            for t, mt in zip(rs.bumagi, rs.met):
                tik.append({"variant": v.id, "ispolnenie": ps.ISPOLNENIYA[e], "strategiya": sid, "tiker": t,
                            "dohodnost_pct": mt["dohodnost_pct"], "ekspoziciya_pct": mt["ekspoziciya_pct"], "sdelok_v_god": mt["sdelok_v_god"],
                            "prosadka_pct": mt["prosadka_pct"], "pribylnyh_pct": mt["pribylnyh_pct"], "sharpe_torg": mt["sharpe_torg"],
                            "sdelok_vsego": pokazateli.chislo_sdelok(rs.sdelki_tik[t], rs.n_chlenov)})
    return krug, gody, tik


def zapisat(katalog, imya, krug, gody, tik, kolonki=None):
    """Записать три файла `<imya>.csv`, `<imya>_gody.csv`, `<imya>_tikery.csv` детерминированно."""
    katalog = Path(katalog)
    katalog.mkdir(parents=True, exist_ok=True)
    kw = dict(index=False, float_format="%.10g", lineterminator="\n")
    pd.DataFrame(krug, columns=kolonki or kolonki_kruga()).to_csv(katalog / f"{imya}.csv", **kw)
    pd.DataFrame(gody).to_csv(katalog / f"{imya}_gody.csv", **kw)
    pd.DataFrame(tik).to_csv(katalog / f"{imya}_tikery.csv", **kw)


def istochnik(zagruzit_bary, zagruzit_indeks, konec_dividendov=None):
    """Источник баров для кругов и ворот: данные те же, что отдаёт загрузчик, кроме баров IRAO раньше 2015-01-20 (K14, один вызов на оба сценария).

    Дивиденды (K16, варианты с `dividendy = true`) читаются из `dividendy.csv` лениво, только выплаты с отсечкой не позже `konec_dividendov`
    (умолчание — конец разработки 2021-12-30; ворота передают 2026-02-03)."""
    from . import dannye_tf, dividendy
    konec = konec_dividendov if konec_dividendov is not None else dannye_tf.RAZRABOTKA_KONEC
    tablica = {}

    def sobytiya(tiker):
        if not tablica:
            tablica.update(dividendy.zagruzit(konec))
        return tablica.get(tiker, [])
    return signaly.Istochnik(lambda tf: dannye_tf.bez_irao_do_konsolidacii(zagruzit_bary(tf)), zagruzit_indeks, sobytiya)


def istochnik_razrabotki():
    from . import dannye_tf
    return istochnik(lambda tf: dannye_tf.zagruzit(tf, "razrabotka"), lambda tf: dannye_tf.zagruzit_indeks(tf, "razrabotka"))


def schitat_kartochku(karta, varianty_dir, out, ist=None, stavka_fn=None, log=print):
    """Круг karta: возвращает список (variant, {e: Rezultat}); пишет KRUG_<karta>*.csv в out."""
    varianty_dir = Path(varianty_dir)
    kart = json.loads((varianty_dir / f"KARTOCHKA_{karta}.json").read_text(encoding="utf-8"))
    if kart.get("karta") != karta or not kart.get("varianty"):
        raise ValueError(f"KARTOCHKA_{karta}.json: нужны karta={karta} и непустой список varianty")
    if stavka_fn is None:
        from .stavka_razrabotka import stavka as stavka_fn
    ist = ist or istochnik_razrabotki()
    krug, gody, tik, itog = [], [], [], []
    for i, vid in enumerate(kart["varianty"]):
        v = variant.zagruzit(varianty_dir / f"{vid}.json")
        if v.id != vid:
            raise ValueError(f"{vid}.json: id внутри карточки {v.id!r}")
        t0 = time.time()
        rez = ps.schitat_variant(ist, v, ps.RAZRABOTKA, stavka_fn, es=(0, 1))
        a, b, c = tablicy(v, rez, int(kart.get("popytka_nachalo", 1)), i)
        krug += a
        gody += b
        tik += c
        itog.append((v, rez))
        log(f"{vid}: {time.time() - t0:.1f} с")
    zapisat(out, f"KRUG_{karta}", krug, gody, tik)
    return itog


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--karta", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--varianty", default=str(VARIANTY))
    a = ap.parse_args(argv)
    schitat_kartochku(a.karta, a.varianty, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
