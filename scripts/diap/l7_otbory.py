#!/usr/bin/env python3
"""L7: справочные варианты отбора параметров подхода A (S5, S6), 17 бумаг, кодом диссертации (c22a4b3).

python3 scripts/diap/l7_otbory.py --vyhod <каталог> [--bez-rascheta] [--sverka] [--check] [--proverka-svoda]
                                  [--stavka <csv|parquet>] [--tablicy <каталог>] [--processy 2]
Варианты: V0 как в диссертации; V1 окно «до 1 января Y»; V2 комиссия отбора 0,05 %; V3 оба сразу. Оценка одинакова: комиссия 0,05 %,
формулы печати; ставка — основной ряд (ключевая по датам вступления), рядом столбцы ряда диссертации. B, C, D не считаются.
Коды возврата: 0 — OK; 1 — расхождение (сверка, --check); 2 — отказ (нет выхода, хэши, даты после 03.02.2026, ставка).
Манифест: позиции сверяются при --bez-rascheta; «ocenka» (код оценки, ставка) от них не зависит; её и таблицы пишет только обычный запуск.
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

import a_obshchee as G  # noqa: E402
import l3_proverka as pr  # noqa: E402
import l7_ocenka as O  # noqa: E402
import l7_raschet as R  # noqa: E402
import l7_stavka as S  # noqa: E402

ROOT = pr.ROOT
TABLICY = ROOT / "docs" / "plany" / "diap" / "tables"
ETALON = ROOT / "docs" / "plany" / "diap" / "vyhod" / "l4" / "pozicii_S5S6_daily.parquet"
KOD_POZICIJ = ["scripts/diap/l7_raschet.py", "scripts/diap/l7_varianty.py", "scripts/diap/l3_dvizhok.py",
               "scripts/diap/l3_proverka.py"]
KOD_OCENKI = ["scripts/diap/l7_otbory.py", "scripts/diap/l7_ocenka.py", "scripts/diap/l7_stavka.py",
              "scripts/diap/a_obshchee.py", "scripts/diap/l2_yadro.py", "scripts/diap/l2_vesa.py"]
FAJLY_POZICIJ = {"pozicii_sha256": "pozicii_A_varianty.parquet", "parametry_sha256": "parametry_A_varianty.csv"}


def hashi_pozicij(vyhod):
    """Раздел манифеста «позиции»: входы, код, файлы результата (читаются из vyhod)."""
    kod = {p: pr.sha256(ROOT / p) for p in KOD_POZICIJ}
    kod.update({f"legacy_c22a4b3/{f}": pr.sha256(ROOT / "scripts/diap/legacy_c22a4b3" / f) for f in pr.LEGACY})
    m = {"ohlcv_daily_sha256": pr.sha256(pr.OHLCV), "etalon_l4_sha256": pr.sha256(ETALON), "kod_sha256": kod}
    for k, f in FAJLY_POZICIJ.items():
        if not (vyhod / f).exists():
            raise pr.OtkazVhoda(f"нет файла {vyhod / f}")
        m[k] = pr.sha256(vyhod / f)
    return m


def hashi_ocenki(stavka_fajl):
    """Раздел манифеста «ocenka»: код оценки и ставка. От позиций не зависит."""
    return {"kod_ocenki_sha256": {p: pr.sha256(ROOT / p) for p in KOD_OCENKI}, **S.hashi_stavki(stavka_fajl)}


def sravnit_hashi(zapisano, tekushchee):
    """Список расхождений двух словарей хэшей (в том числе вложенных); пустой — совпало."""
    plohoe = []
    for k, v in tekushchee.items():
        if isinstance(v, dict):
            plohoe += [f"{k}/{kk}" for kk, vv in v.items() if (zapisano.get(k) or {}).get(kk) != vv]
        elif zapisano.get(k) != v:
            plohoe.append(k)
    return plohoe


def proverit_manifest(vyhod):
    """Позиции и параметры в vyhod, входы и код — как в манифесте; иначе OtkazVhoda (код 2)."""
    m = json.loads((vyhod / "manifest.json").read_text())
    plohoe = sravnit_hashi(m, hashi_pozicij(vyhod))
    if plohoe:
        raise pr.OtkazVhoda(f"манифест не совпал с текущими файлами, входами и кодом позиций: {plohoe}")
    return m


def sverit_s_etalonom(pos):
    """V0 против позиций A из L4: строк только с одной стороны и max |Δ|."""
    e = G.proverit_daty(pd.read_parquet(ETALON), "эталон L4")
    e = e[(e["approach"] == "A") & (e["test_year"] >= 2022)]
    k = ["strategy", "ticker", "test_year", "date"]
    m = pos[pos["variant"] == "V0"].merge(e, on=k, how="outer", suffixes=("_n", "_e"), indicator=True)
    tolko, b = int((m["_merge"] != "both").sum()), m[m["_merge"] == "both"]
    dp, dr = (float((b[f"{c}_n"] - b[f"{c}_e"]).abs().max()) for c in ("position", "daily_gross_return"))
    print(f"сверка V0 с L4 (A, 2022–2026): строк V0 {int((m['_merge'] != 'right_only').sum())}, "
          f"эталон {int((m['_merge'] != 'left_only').sum())}, только с одной стороны {tolko}, "
          f"max |Δ позиции| {dp}, max |Δ доходности| {dr}")
    return tolko == 0 and dp == 0.0 and dr == 0.0


def proverka_svoda(svod):
    """16 строк; V0/П1 — Шарп stage5 (среднее по бумагам с данными) и по схеме печати совпадают с tables/l2_svod.csv."""
    l2 = pd.read_csv(TABLICY / "l2_svod.csv").set_index("pokazatel")["vosproizvedeno"]
    ok = len(svod) == 16
    print(f"строк в l7_svod.csv: {len(svod)} (нужно 16)")
    ew = "Шарп {} A, равные веса, определение stage5 (среднее по бумагам со строкой на дату)"
    for st, pech_key in (("S5", "Шарп S5 A (W2_InvVol)"), ("S6", "Шарп S6 A (W1_EW)")):  # сверка с печатью — по ряду диссертации
        r = svod[(svod["variant"] == "V0") & (svod["strategiya"] == st) & (svod["period"] == "P1")].iloc[0]
        for ours, key in ((r["sharpe_srednee_ryad_dissertacii"], ew.format(st)), (r["sharpe_pechat_ryad_dissertacii"], pech_key)):
            same = abs(ours - l2[key]) < 0.0006
            ok &= bool(same)
            print(f"V0/П1 {key[:40]}: l7 {ours:.3f}, l2_svod {l2[key]:.3f} -> {'совпало' if same else 'НЕ СОВПАЛО'}")
    return ok


def vse_tablicy(pos, parametry, rf, rf2=None):
    """Четыре таблицы l7_*.csv в памяти: {имя файла: DataFrame}. rf — основной ряд ставки, rf2 — ряд диссертации (справочный)."""
    svod, godam, tikeram = O.tablicy(pos, rf, rf2)
    return {"l7_svod.csv": svod, "l7_po_godam.csv": godam, "l7_po_tikeram.csv": tikeram,
            "l7_parametry_sravnenie.csv": O.sravnenie_parametrov(parametry, pos)}


def sverit_tablicy(tabl, katalog):
    """--check: пересчитанные таблицы против записанных (байт в байт, без записи). True — совпали."""
    ok = True
    for imya, df in tabl.items():
        f = katalog / imya
        if not f.exists() or f.read_text() != G.tekst_csv(df):
            print(f"РАСХОЖДЕНИЕ: {f} не совпал с пересчётом")
            ok = False
    return ok


def razobrat(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vyhod", required=True, type=Path, help="каталог результата")
    ap.add_argument("--bez-rascheta", action="store_true", help="не считать позиции: взять из --vyhod после сверки хэшей")
    ap.add_argument("--sverka", action="store_true", help="сверить V0 с позициями A из vyhod/l4")
    ap.add_argument("--check", action="store_true", help="пересчитать таблицы в памяти и сверить с файлами; не писать")
    ap.add_argument("--proverka-svoda", action="store_true", help="сверить l7_svod (V0/П1) с l2_svod.csv")
    ap.add_argument("--stavka", type=Path, default=None, help="csv/parquet ставки на весь период (даты, проценты)")
    ap.add_argument("--tablicy", type=Path, default=TABLICY, help="каталог таблиц l7_*.csv")
    ap.add_argument("--processy", type=int, default=2)
    return ap.parse_args(argv)


def poluchit_pozicii(a, t0):
    if a.bez_rascheta:
        if not (a.vyhod / "manifest.json").exists():
            raise pr.OtkazVhoda(f"нет {a.vyhod / 'manifest.json'}: позиции не посчитаны (vyhod/l7 не в git). Запустите полный прогон "
                                f"без --bez-rascheta: python3 scripts/diap/l7_otbory.py --vyhod {a.vyhod} (около 20 минут, 2 процесса)")
        proverit_manifest(a.vyhod)
        return pd.read_parquet(a.vyhod / FAJLY_POZICIJ["pozicii_sha256"]), \
            pd.read_csv(a.vyhod / FAJLY_POZICIJ["parametry_sha256"])
    pos, parametry, vremya = R.schitat(a.vyhod, a.processy)
    man = hashi_pozicij(a.vyhod)
    man.update({"vremya_tikerov_s": vremya, "vremya_vsego_s": round(time.time() - t0, 1), "python": platform.python_version(),
                "stroki_pozicij": len(pos), "processy": a.processy})
    (a.vyhod / "manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True))
    return pos, parametry


def vypolnit(a, t0):
    pos, parametry = poluchit_pozicii(a, t0)
    G.proverit_daty(pos, "позиции")
    print(f"позиции: {len(pos)} строк; время {time.time() - t0:.0f} с")
    dni = pd.DatetimeIndex(sorted(pos["date"].unique()))
    rf, pozdnie = S.stavka(a.stavka, dni)
    if pozdnie:
        print(f"ставка: строк файла после 03.02.2026: {pozdnie} — не применены (справочник дат вступления)")
    tabl = vse_tablicy(pos, parametry, rf, S.stavka_dis(dni))
    ok = True
    if a.sverka:
        ok &= sverit_s_etalonom(pos)
    if a.proverka_svoda:
        ok &= proverka_svoda(tabl["l7_svod.csv"])
    proverka = a.sverka or a.proverka_svoda or a.check
    if a.check:
        ok &= sverit_tablicy(tabl, a.tablicy)
        m = json.loads((a.vyhod / "manifest.json").read_text())
        plohoe = sravnit_hashi(m.get("ocenka", {}), hashi_ocenki(a.stavka))
        if plohoe:
            print(f"РАСХОЖДЕНИЕ: код оценки или ставка не совпали с манифестом: {plohoe}")
            ok = False
    if proverka:
        print("OK" if ok else "РАСХОЖДЕНИЕ")
    else:  # пишет только обычный запуск
        zapisat(tabl, a)
    return 0 if ok else 1


def zapisat(tabl, a):
    """Таблицы l7_*.csv и раздел «ocenka» манифеста — только обычный запуск."""
    a.tablicy.mkdir(parents=True, exist_ok=True)
    for imya, df in tabl.items():
        (a.tablicy / imya).write_text(G.tekst_csv(df))
    m = json.loads((a.vyhod / "manifest.json").read_text())
    m["ocenka"] = hashi_ocenki(a.stavka)
    (a.vyhod / "manifest.json").write_text(json.dumps(m, indent=1, sort_keys=True))


def main(argv=None):
    a = razobrat(argv)
    try:
        return vypolnit(a, time.time())
    except pr.OtkazVhoda as e:
        print(f"ОТКАЗ: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
