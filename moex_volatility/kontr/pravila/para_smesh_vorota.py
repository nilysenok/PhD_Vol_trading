"""K40 (К-034): корреляция дневных рядов S1 и S2 пары из разных вариантов на 2022-01-03 … 2026-02-03 — режим сценария ворот (чтение открытого периода).
`python3 -m moex_volatility.kontr.pravila.para_smesh_vorota --s1 AC01 --s2 I06 --out docs/plany/kontr/pravila [--isp-s1 … --isp-s2 …]`.

Порядок как у `vorota_ustoj` (K33): (1) оба варианта числятся в `VOROTA_REESTR.csv`, `sha_dannyh` = записанному при открытии (иначе `Otkaz`, ничего не пишется и не читается);
(2) в `PROSMOTRY.csv` (только дополняется) — по строке на вариант пары: `vid = para`, `chto = S1_<s1>+S2_<s2>`, ДО чтения данных; повтор строк не добавляет и даёт те же
побайтно файлы; (3) токен — из строки реестра первого варианта (новый не выдаётся); (4) счёт общими функциями движка: ряд `trading_ret` (торговый, как `KRUG_*.csv`/`VOROTA_*.csv`; K40c, Д1) портфеля S1 варианта 1 и S2 варианта 2
при двух исполнениях (по карточкам и обе на следующем баре), корреляция Пирсона — на 2022–03.02.2026 и на 2022–2025; рядом справочно по полному ряду `total_ret` (со ставкой).
Выход: `PARA_<s1>_<s2>_korr_2226.csv` (его читает `para_smesh`)."""
import argparse
import dataclasses
import os
import sys
from pathlib import Path

import pandas as pd

from . import dannye_tf as d, para_smesh as pm, pokazateli_schet as ps, sborka_zagruzka, vorota, vorota_ustoj as vu

Otkaz = vorota.Otkaz
KW = pm.KW
KONEC_2025 = pd.Timestamp("2025-12-31")


def chto(s1, s2):
    return f"S1_{s1}+S2_{s2}"


def korrelyacii(rez1, rez2, isp):
    """[{rezhim, srez, korrelyaciya, korrelyaciya_polnyj, dnej}] по двум `{e: Rezultat}`: S1 варианта 1 и S2 варианта 2; срезы — весь период и до конца 2025 года.
    K40c (Д1): `korrelyaciya` — по торговому ряду `trading_ret` (как `KRUG_*.csv`, `VOROTA_*.csv`); `korrelyaciya_polnyj` — по `total_ret` (со ставкой), справочно."""
    nomer = {v: k for k, v in ps.ISPOLNENIYA.items()}
    out = []
    for rezhim in pm.REZHIMY:
        p1 = rez1[nomer[isp[rezhim][0]]].S1.port
        p2 = rez2[nomer[isp[rezhim][1]]].S2.port
        for srez, kon in (("osnovnoj", None), ("2022_2025", KONEC_2025)):
            a, b = (p1, p2) if kon is None else (p1[p1.index <= kon], p2[p2.index <= kon])
            kor, dnej = pm.korr_ryadov(a, b, pm.RYAD)
            out.append({"rezhim": rezhim, "srez": srez, "isp_S1": isp[rezhim][0], "isp_S2": isp[rezhim][1], "korrelyaciya": kor,
                        "korrelyaciya_polnyj": pm.korr_ryadov(a, b, pm.RYAD_POLNYJ)[0], "dnej": dnej})
    return out


def zapusk(s1, s2, out, istochnik=None, varianty_dir=None, doc=None, reestr=None, prosmotry=None, schitat=None, stavka_fn=None, sobytiya_tablica=None,
           isp1=None, isp2=None):
    """Чтение корреляции пары. `schitat(v) -> {e: Rezultat}`, `doc`, `reestr`, `prosmotry`, `stavka_fn` — для проверок на синтетике. Возвращает список строк файла."""
    from . import krug
    istochnik = istochnik or vorota.realnyj_istochnik(**{k: x for k, x in (("doc", doc), ("reestr", reestr)) if x})
    doc, reestr = Path(doc or d.DOC_PRAVILA), Path(reestr or d.REESTR)
    vs = [s1] if s1 == s2 else [s1, s2]
    rows = {x: vu.dopusk(x, istochnik, reestr) for x in vs}                       # отказ — до записи реестра и до чтения
    vdir, kart = Path(varianty_dir or krug.VARIANTY), {}
    for x in vs:
        if not (vdir / f"{x}.json").exists():
            raise Otkaz(f"нет карточки варианта {vdir / (x + '.json')}")
        kart[x] = sborka_zagruzka.zagruzit(vdir / f"{x}.json")
    isp = pm.ispolneniya(vdir.parent, s1, s2, isp1, isp2)
    sha_k = istochnik.sha_koda()
    for x in vs:                                                                   # ДО чтения данных: по строке на вариант пары
        vu.zapisat_prosmotry(prosmotry or doc / "PROSMOTRY.csv", x, [("para", chto(s1, s2))], sha_k, rows[x]["sha_dannyh"])
    env, staroe = istochnik.TOKEN_ENV, os.environ.get(istochnik.TOKEN_ENV)
    os.environ[env] = d._token([rows[s1][p] for p in d.REESTR_POLYA])
    try:
        if schitat is None:
            schitat, stavka_fn = vu._schetchik(istochnik, stavka_fn, sobytiya_tablica)
        rez = {x: schitat(dataclasses.replace(kart[x], dividendy=True)) for x in vs}
    finally:
        if staroe is None:
            os.environ.pop(env, None)
        else:
            os.environ[env] = staroe
    kor = korrelyacii(rez[s1], rez[s2], isp)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"s1": s1, "s2": s2, **r} for r in kor]).to_csv(out / f"PARA_{s1}_{s2}_korr_2226.csv", **KW)
    return kor


def main(argv=None):
    ap = argparse.ArgumentParser(description="K40: корреляция дневных рядов пары на 2022–03.02.2026 (чтение открытого периода)")
    ap.add_argument("--s1", required=True)
    ap.add_argument("--s2", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--varianty", default=None)
    ap.add_argument("--isp-s1", default=None, choices=(pm.ZAKR, pm.SLED))
    ap.add_argument("--isp-s2", default=None, choices=(pm.ZAKR, pm.SLED))
    a = ap.parse_args(argv)
    try:
        zapusk(a.s1, a.s2, a.out, varianty_dir=a.varianty, isp1=a.isp_s1, isp2=a.isp_s2)
    except PermissionError as e:
        print(f"ОТКАЗ: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
