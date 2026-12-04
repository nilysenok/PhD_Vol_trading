"""Команда пересчёта K2: подходы A, B (три варианта), C, D для S1 и S2 на файле прогнозов.

python3 -m moex_volatility.kontr.pereschet --prognozy <файл.parquet|csv> --out <новый пустой каталог>
        [--processy 6] [--docs docs/plany/kontr/BCD]

Параметров стратегий и сеток в аргументах нет: они живут в `v4_c22a/` и `v41_c22a/`. Порядок: пустой `--out`
→ цены (sha256) → проверка и обрезка файла прогнозов (отказ до счёта и до записи) → счёт по бумагам →
запись. Сверка с эталонами диссертации идёт только на исходном файле (sha256 = `prognozy.ISHODNYJ_SHA256`).
"""
import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import pandas as pd

from . import dannye, pereschet_vyvod as V, pozicii_a, pozicii_b, pozicii_c, pozicii_d, prognozy

_CENY = _PROG = None
KOLONKI_SORT = ["strategy", "ticker", "date"]


def rabotnik(ticker):
    """Все подходы по одной бумаге: ({подход: кадр}, выбранные горизонты)."""
    t0 = time.time()
    ctx = pozicii_c.kontekst_bumagi(ticker, _CENY, _PROG)
    pr = _PROG[_PROG["ticker"] == ticker]
    a = pd.concat([pd.DataFrame(pozicii_c.stroki(ctx["A"][sid][0], ctx, sname), columns=pozicii_c.COLS)
                   for sid, sname in pozicii_a.STRATEGII], ignore_index=True)
    c, vc = pozicii_c.pozicii_c(ctx)
    d, vd = pozicii_d.pozicii_d(ctx)
    bv4, vb = pozicii_b.pozicii_b_v4(ctx)
    kadry = {"A": a, "B_pechat": pozicii_b.pozicii_b_umnozhitel(ctx, pr, False),
             "B_bez_zagl": pozicii_b.pozicii_b_umnozhitel(ctx, pr, True), "B_v4": bv4, "C": c, "D": d}
    return ticker, kadry, pd.concat([vb, vc, vd]), time.time() - t0


def schitat(bumagi, processy, log=print):
    zagr, vybory, t0 = [], [], time.time()
    with mp.get_context("fork").Pool(min(int(processy), 8)) as pool:
        for i, (tk, kadry, vy, dt) in enumerate(pool.imap_unordered(rabotnik, bumagi), 1):
            zagr.append(kadry)
            vybory.append(vy)
            log(f"  [{i}/{len(bumagi)}] {tk} {dt:.0f} с (всего {time.time() - t0:.0f} с)")
    poz = {ap: pd.concat([z[ap] for z in zagr], ignore_index=True).sort_values(KOLONKI_SORT).reset_index(drop=True)
           for ap in V.PODHODY}
    vy = pd.concat(vybory, ignore_index=True).sort_values(["strategy", "approach", "ticker", "test_year"])
    return poz, vy.reset_index(drop=True)


def proverit_out(out):
    """Текст отказа, если каталог результатов занят (не пуст или не каталог); иначе None."""
    out = Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        return f"каталог {out} не пуст — не перезаписываю"
    return None


def ubrat_sledy(papka, kesh, bylo):
    """Отказ входа не оставляет следов: пустые каталоги кэша и вывода по умолчанию, созданные при чтении списка бумаг."""
    for p, ranshe in ((kesh, bylo[1]), (papka, bylo[0])):
        if not ranshe and p.is_dir() and not any(p.iterdir()):
            p.rmdir()


def vhod(prognozy_fajl):
    """Цены (sha256, граница дат) и файл прогнозов (проверка, граница дат, покрытие). Отказ — PrognozyOtkaz/SystemExit
    до любого счёта и записи. Возвращает (сведения о ценах, сведения о прогнозах, покрытие, бумаги)."""
    global _CENY, _PROG
    h = prognozy.sha256(dannye.CENY)
    if h != dannye.CENY_SHA256:
        raise prognozy.PrognozyOtkaz(f"sha256 цен {h} ≠ {dannye.CENY_SHA256}")
    syrye = pd.read_parquet(dannye.CENY)
    syrye["date"] = pd.to_datetime(syrye["date"])
    _CENY = dannye.obrezat_granitsu(syrye)
    ceny_sved = {"strok_v_fajle": len(syrye), "strok_otbrosheno_po_granice_dat": len(syrye) - len(_CENY)}
    bumagi = pozicii_a.spisok_bumag()
    _PROG, sved = prognozy.chitat(prognozy_fajl, bumagi)
    pokr = prognozy.pokrytie(_PROG, _CENY)
    sved["dyry_sigmy_po_bumagam_gorizontam"] = prognozy.proverit_dyry(_PROG, _CENY).to_dict("records")
    print(f"прогнозы: {sved['strok_posle_obrezki']} строк, отброшено по границе дат {sved['strok_otbrosheno_po_granice_dat']}; "
          f"NaN σ по горизонтам {sved['nan_po_gorizontam']}")
    print(f"сессий периода без строки прогноза (σ переносится последняя): {int(pokr['bez_stroki_prognoza'].sum())}")
    if (pokr["bez_stroki_prognoza"] > 0).any():
        print(pokr[pokr["bez_stroki_prognoza"] > 0][["ticker", "sessij_perioda", "bez_stroki_prognoza"]].to_string(index=False))
    return ceny_sved, sved, pokr, bumagi


def sverit_i_zapisat(out, docs, poz, vybory, sv, ryady):
    """Сверка с эталонами диссертации (только исходный файл): пишет таблицы, возвращает (сводка, положение, код)."""
    sv = V.dop_stolbcy_etalona(sv, ryady)
    kletki, itog, po_bum = V.sverka_s_etalonami(poz)
    gor = V.sverka_gorizontov(vybory)
    for imya, t in (("sverka_kletok", kletki), ("sverka_itog", itog), ("BCD_PO_BUMAGAM_GODAM", po_bum), ("sverka_gorizontov", gor)):
        t.to_csv(out / f"{imya}.csv", index=False)
    print(itog.to_string(index=False))
    if docs:
        Path(docs).mkdir(parents=True, exist_ok=True)
        po_bum.to_csv(Path(docs) / "BCD_PO_BUMAGAM_GODAM.csv", index=False)
    polozhenie = {"itog": itog.to_dict("records"),
                  "gorizonty_sravnimo": int(gor["sravnimo"].sum()), "gorizonty_sovpalo": int(gor["sovpalo"].sum())}
    return sv, polozhenie, 0 if (itog["kletok"] == itog["polnostyu_sovpalo"]).all() else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--prognozy", required=True, help="файл прогнозов: date, ticker, sigma_h1, sigma_h5, sigma_h22")
    ap.add_argument("--out", required=True, help="каталог результатов: должен быть новым или пустым")
    ap.add_argument("--processy", type=int, default=6)
    ap.add_argument("--docs", help="куда положить BCD_SVODKA.csv и BCD_PO_BUMAGAM_GODAM.csv (только исходный файл)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if proverit_out(out):
        print(f"ОТКАЗ: {proverit_out(out)}")
        return 2
    papka, kesh = pozicii_a.OUT_PO_UMOLCHANIYU, pozicii_a.OUT_PO_UMOLCHANIYU / "numba_cache"
    bylo = (papka.exists(), kesh.exists())
    try:
        ceny_sved, sved, pokr, bumagi = vhod(a.prognozy)
    except prognozy.PrognozyOtkaz as e:
        ubrat_sledy(papka, kesh, bylo)
        print(f"ОТКАЗ: {e}")
        return 2
    out.mkdir(parents=True, exist_ok=True)
    poz, vybory = schitat(bumagi, a.processy)
    fajly = {}
    for k, df in poz.items():
        df.to_parquet(out / f"positions_{k}.parquet", index=False)
        fajly[f"positions_{k}.parquet"] = prognozy.sha256(out / f"positions_{k}.parquet")
    vybory.to_csv(out / "vybory_gorizontov.csv", index=False)
    pokr.to_csv(out / "pokrytie_prognozov.csv", index=False)
    osn, fakt = V.stavki(pd.DatetimeIndex(sorted(poz["A"]["date"].unique())))
    ryady, sv = V.portfeli(poz, osn, fakt)
    ryady.to_csv(out / "dnevnye_ryady_portfelej.csv", index=False)
    ishodnyj = prognozy.sha256(a.prognozy) == prognozy.ISHODNYJ_SHA256
    polozhenie, kod_vyhoda = "не выполнялась: файл прогнозов не исходный", 0
    if ishodnyj:
        sv, polozhenie, kod_vyhoda = sverit_i_zapisat(out, a.docs, poz, vybory, sv, ryady)
    sv.to_csv(out / "BCD_SVODKA.csv", index=False)
    if a.docs and ishodnyj:
        sv.to_csv(Path(a.docs) / "BCD_SVODKA.csv", index=False)
    print(sv.to_string(max_colwidth=40))
    V.zapisat_json(out / "manifest.json", V.manifest(a, sved, pokr, ceny_sved, polozhenie, fajly))
    return kod_vyhoda


if __name__ == "__main__":
    sys.exit(main())
