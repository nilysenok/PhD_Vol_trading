"""M7: второй период, хвост 2026 и устойчивость лучших вариантов (пункты 4 и 5 блока владельца, Д-008).
Запуск: python3 scripts/diap/m_ustojch.py [--check | --otchet | --sverka-reestr | --daty] [--kesh папка] [--tabl папка]
Варианты — из tables/m_pary.csv (лучшая пара за все круги, правило Д-010) и tables/m_vybor_po_validacii.csv (выбранная по 2018–2021);
после нового круга пара может смениться — команда перезапускается как есть. Позиции — из частей прогона, без нового отбора.
Таблицы (docs/plany/diap/tables): m_period2, m_hvost (данные 2026 читаются только здесь), m_ustojch_gody, m_ustojch_bez_bumagi,
m_ustojch_sdvig, m_ustojch_butstrap, m_ustojch_ispolnenie, m_ustojch_sdelki (период печати 03.01.2022–30.12.2025). 6 знаков.
--check: пересчёт в памяти и побайтная сверка с файлами и с отчётом docs/plany/diap/M7_OTCHET.md. --otchet: отчёт из таблиц.
Выбор вариантов (m_krug*, m_vybor*, m_otbor) этих таблиц не читает."""
import argparse
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import a_obshchee as A  # noqa: E402
import m_otbor as M  # noqa: E402
import m_rezhim as R  # noqa: E402
import m_ustojch_otchet as OT  # noqa: E402
import m_ustojch_sdelki as SDL  # noqa: E402
import m_ustojch_sdvig as SD  # noqa: E402
import m_ustojch_stat as ST  # noqa: E402
import m_ustojch_varianty as V  # noqa: E402
from m_chtenie import Kesh  # noqa: E402

IDENT = ["rol", "strategiya", "krug", "nomer", "hash"]
FAJLY = {"period2": "m_period2.csv", "hvost": "m_hvost.csv", "gody": "m_ustojch_gody.csv",
         "bez_bumagi": "m_ustojch_bez_bumagi.csv", "sdvig": "m_ustojch_sdvig.csv", "butstrap": "m_ustojch_butstrap.csv",
         "ispolnenie": "m_ustojch_ispolnenie.csv", "sdelki": "m_ustojch_sdelki.csv"}
F_OTCHET = M.ROOT / "docs/plany/diap/M7_OTCHET.md"
DOPUSK_REESTRA = 1e-6
DATA_HVOSTA, DATA_PECHATI = A.LAST, A.P1_END
ISHODNOE, D_PLYUS_1 = "исходное (по закрытию дня сигнала)", "по закрытию дня d+1"


def _id(v):
    return {k: v[k] for k in IDENT}


def konteksty(kesh, papka, varianty):
    """{хэш: (итог частей, карта выбора)} по вариантам; части читаются один раз, длины позиций сверяются с рядами."""
    res = {}
    for v in varianty:
        if v["hash"] not in res:
            itog, karta = V.prochitat_chasti(papka, v, kesh.tikery)
            V.sverit_dlinu(kesh, itog)
            proverit_hvost_karty(karta)
            res[v["hash"]] = (itog, karta)
    return res


def proverit_hvost_karty(karta):
    """Хвост 2026 строится по выбору, сделанному не позже 01.01.2026 (данные отбора — строго раньше этой даты, правило 6 Д-008)."""
    for t, zapisi in karta.items():
        if not zapisi or max(pd.Timestamp(d) for d, _ in zapisi) > M.KONEC_OTBORA:
            raise V.OtkazVarianta(f"{t}: карта выбора пуста или содержит дату переотбора позже {M.KONEC_OTBORA.date()}")


def tablicy_varianta(kesh, rf, celi, v, itog, karta):
    """Словарь {имя таблицы: список строк} одного варианта (без столбцов идентификации)."""
    s = v["strategiya"]
    vp, vf = V.Vid(kesh, DATA_PECHATI), V.Vid(kesh, DATA_HVOSTA)
    fp, ff = V.tablica(vp, itog, s), V.tablica(vf, itog, s)
    SD.sverit_bazu(kesh, vp, s, karta, itog)
    out = {"period2": [ST.stroka_perioda(fp, rf, DATA_PECHATI, ST.GODA_PECHAT, celi[s], "печать 03.01.2022–30.12.2025"),
                       ST.stroka_perioda(ff, rf, DATA_HVOSTA, ST.GODA_P2, celi[s], "период 2 03.01.2022–03.02.2026")],
           "hvost": [ST.hvost(ff)], "gody": ST.stroki_godov(fp, rf), "bez_bumagi": ST.stroki_bez_bumagi(fp, rf),
           "butstrap": ST.stroki_butstrap(fp, rf)}
    sdv = SD.stroki_sdvigov(kesh, vp, s, karta, rf, DATA_PECHATI, ST.GODA_PECHAT)
    baza = R.pokazateli_perioda(fp, rf, DATA_PECHATI, ST.GODA_PECHAT)
    sdv = SD.pometit_izmenivshih(sdv, baza)
    out["sdvig"] = [{"tip": "baza", "dolya_zamenennyh": 0.0, **{k: baza[k] for k in M.POKAZ},
                     "vhodov_vsego": baza["vhodov_vsego"]}] + sdv + [SD.svodka(sdv)]
    out["sdelki"] = [SDL.stroka_sdelok(fp, rf, ST.GODA_PECHAT)]
    sd = V.tablica(vp, ST.itog_d_plyus_1(itog), s)
    out["ispolnenie"] = []
    for imya, fr in ((ISHODNOE, fp), (D_PLYUS_1, sd)):
        x = ST.stroka_perioda(fr, rf, DATA_PECHATI, ST.GODA_PECHAT, celi[s], imya)
        out["ispolnenie"].append({"ispolnenie": x.pop("period"), **x})
    return out


def postroit(papka=M.KESH_PO_UMOLCHANIYU, tabl=V.TABL, varianty=None, kesh=None, rf=None, celi=None, soobshchat=print):
    """{имя таблицы: текст CSV}. Варианты — из таблиц (если не заданы); всё считается заново, ничего не пишется."""
    kesh = kesh or Kesh(papka)
    varianty = varianty or V.vse_varianty(tabl)
    rf, celi = rf if rf is not None else M.stavka_klyuchevaya(), celi or M.prochitat_celi()
    kt = konteksty(kesh, papka, varianty)
    rows = {k: [] for k in FAJLY}
    for v in varianty:
        t0 = time.time()
        itog, karta = kt[v["hash"]]
        for k, r in tablicy_varianta(kesh, rf, celi, v, itog, karta).items():
            rows[k] += [{**_id(v), **x} for x in r]
        soobshchat(f"  {v['rol']} {v['strategiya']} №{v['nomer']}: {time.time() - t0:.0f} с")
    return {k: ST.tekst_tablicy(ST.kolonki(r, IDENT + ST.STARYE.get(k, []))) for k, r in rows.items()}


def proverit_daty(teksty):
    """{таблица: максимальная дата}. После 03.02.2026 — отказ; в таблицах 3–7 после 30.12.2025 — отказ."""
    res = {}
    for k, t in teksty.items():
        daty = [pd.Timestamp(x) for x in re.findall(r"\d{4}-\d{2}-\d{2}", t)]
        mx = max(daty) if daty else None
        lim = DATA_HVOSTA if k in ("period2", "hvost") else DATA_PECHATI
        if mx is not None and mx > lim:
            raise V.OtkazVarianta(f"{FAJLY[k]}: дата {mx.date()} позже {lim.date()}")
        res[k] = mx
    return res


def sverit_s_reestrom(teksty, put=M.F_REESTR):
    """Показатели периода печати в m_period2 и исходные в m_ustojch_ispolnenie против реестра попыток; максимальная разность."""
    import io
    maks = 0.0
    for imya, uslovie in (("period2", lambda d: d["period"].str.startswith("печать")),
                          ("ispolnenie", lambda d: d["ispolnenie"] == ISHODNOE)):
        d = pd.read_csv(io.StringIO(teksty[imya]), dtype={"hash": str})
        for r in d[uslovie(d)].itertuples():
            reg = V.stroka_reestra(r.strategiya, r.hash, put)
            maks = max([maks] + [abs(float(getattr(r, k)) - float(reg[f"{r.strategiya}_{k}"])) for k in M.POKAZ])
    if maks > DOPUSK_REESTRA + 1e-12:
        raise V.OtkazVarianta(f"показатели расходятся с реестром: {maks:.3e} > {DOPUSK_REESTRA}")
    return maks


def zapisat(teksty, tabl=V.TABL):
    for k, t in teksty.items():
        with open(Path(tabl) / FAJLY[k], "w", encoding="utf-8", newline="") as f:
            f.write(t)


def sverit_fajly(teksty, tabl=V.TABL):
    """Список таблиц, байты которых отличаются от файлов (или файла нет)."""
    return [FAJLY[k] for k, t in teksty.items()
            if not (Path(tabl) / FAJLY[k]).exists() or (Path(tabl) / FAJLY[k]).read_bytes() != t.encode("utf-8")]


def fajly_teksty(tabl=V.TABL):
    return {k: (Path(tabl) / f).read_text(encoding="utf-8") for k, f in FAJLY.items()}


def zapisat_otchet(teksty, put=F_OTCHET):
    """Отчёт листа (M7_OTCHET.md) из текстов таблиц."""
    with open(put, "w", encoding="utf-8", newline="") as f:
        f.write(OT.sobrat(teksty))


def sverit_otchet(teksty, put=F_OTCHET):
    """Список расхождений отчёта: [имя файла], если файла нет или его байты не равны собранному из таблиц."""
    return [] if Path(put).exists() and Path(put).read_bytes() == OT.sobrat(teksty).encode("utf-8") else [Path(put).name]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--otchet", action="store_true", help="собрать docs/plany/diap/M7_OTCHET.md из записанных таблиц")
    ap.add_argument("--sverka-reestr", action="store_true", help="по записанным таблицам")
    ap.add_argument("--daty", action="store_true", help="максимальная дата в записанных таблицах")
    ap.add_argument("--kesh", default=str(M.KESH_PO_UMOLCHANIYU))
    ap.add_argument("--tabl", default=str(V.TABL))
    a = ap.parse_args()
    t0 = time.time()
    if a.sverka_reestr:
        print(f"максимальная разность с реестром {sverit_s_reestrom(fajly_teksty(a.tabl)):.3e} ≤ {DOPUSK_REESTRA}")
    elif a.daty:
        for k, d in proverit_daty(fajly_teksty(a.tabl)).items():
            print(f"{FAJLY[k]}: максимальная дата {d.date() if d is not None else 'нет'}")
    elif a.otchet:
        zapisat_otchet(fajly_teksty(a.tabl))
        print(f"записан {F_OTCHET.name}")
    else:
        teksty = postroit(a.kesh, a.tabl)
        proverit_daty(teksty)
        print(f"разность с реестром {sverit_s_reestrom(teksty):.3e}")
        if a.check:
            ne = sverit_fajly(teksty, a.tabl) + sverit_otchet(teksty)
            print("OK" if not ne else f"РАСХОЖДЕНИЕ: {ne}")
            sys.exit(1 if ne else 0)
        zapisat(teksty, a.tabl)
        print(f"записано {len(teksty)} таблиц")
    print(f"{time.time() - t0:.0f} с")


if __name__ == "__main__":
    main()
