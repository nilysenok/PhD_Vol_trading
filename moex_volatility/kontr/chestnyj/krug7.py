"""K11: счётчик круга 7 — 9 вариантов (окрестность критерия t-статистики, T01–T09) × 3 исполнения: честность → выбор → позиции → таблицы KRUG_7*.csv, KRUG_7_itog.md.

python3 -m moex_volatility.kontr.chestnyj.krug7 --kub moex_volatility/kontr/out/kub/k6_2026-12-04 --out <новый каталог> [--docs <каталог таблиц>] [--processy 2]
Кэш выбора — в --out; таблицы — в --docs (по умолчанию docs/plany/kontr/chestnyj). Карточка — KARTOCHKA_7_8.md, определения — KRUG_7_opredeleniya.md (до счёта).
Якорь (Z03 через код круга 7) считается вместе с вариантами и пишется в KRUG_7_yakor.csv; в таблицу вариантов и в число попыток не входит.
"""
import argparse
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

from . import krug2_tablicy as kt, krug3_tablicy as kt3, krug4_tablicy as kt4, krug5_tablicy as kt5, krug7_chestnost, krug7_itog, krug7_karta as k7, krug7_schet, krug7_tablicy as kt7, krug7_yakor
from . import krug_chestnost, krug_tablicy

DOCS = Path(__file__).resolve().parents[3] / "docs/plany/kontr/chestnyj"
KESH_BAZY = Path(__file__).resolve().parents[1] / "out/krug1"


def proverit_chestnost(varianty, log=print):
    """{nomer: 'да' | 'нет'}: выбор года Y не зависит от цен с первой сессии Y (порча всех цен / только первой сессии)."""
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        stend = krug_chestnost.Stend(Path(tmp), 2018)
        for v in varianty:
            ok, msg = krug7_chestnost.proverit(v, stend)
            out[v.nomer] = "да" if ok else "нет"
            log(f"  честность {v.nomer}: {out[v.nomer]}" + ("" if ok else f" — {msg}"))
    return out


def zapisat(varianty, res, per, kub, df, docs, log):
    by = {v.nomer: v for v in varianty}
    df.to_csv(docs / "KRUG_7.csv", index=False)
    sv = kt5.svodka(df)
    sv.to_csv(docs / "KRUG_7_svodka.csv", index=False)
    (docs / "KRUG_7_tablica.md").write_text(kt.chitaemaya(df) + "\n")
    protiv = kt3.protiv_sluchajnogo({7: df}, pd.read_csv(docs / "KRUG_2_w13_povtory.csv"))
    protiv.to_csv(docs / "KRUG_7_protiv_sluchajnogo.csv", index=False)
    log(sv.to_string(index=False))
    nichi = kt7.tablica_nichej(varianty, res)
    nichi.to_csv(docs / "KRUG_7_nichi.csv", index=False)
    yakor = krug7_yakor.tablica_yakorya(res, pd.read_csv(docs / "KRUG_5.csv"), pd.read_csv(docs / "KRUG_5_nichi.csv"))
    yakor.to_csv(docs / "KRUG_7_yakor.csv", index=False)
    proshlaya = kt7.luchshaya_proshlyh(docs)
    nomer, dsr = kt3.luchshij(df), None
    if nomer is not None:
        best = by[nomer]
        krug_tablicy.tablica_tikerov(best, res, per).to_csv(docs / "KRUG_7_luchshij_tikery.csv", index=False)
        kt4.tablica_parametrov(best, res).to_csv(docs / "KRUG_7_parametry.csv", index=False)
        porty = kt7.portfeli_dsr(kub, per, res, best, res, KESH_BAZY, log)
        dsr = kt7.tablica_dsr(porty, kt7.popytki_sharpe(docs, df))
        dsr.to_csv(docs / "KRUG_7_luchshij_dsr.csv", index=False)
        log(f"лучший невырожденный (закрытие d): {best.nomer} {best.imya}; прошлая лучшая — {proshlaya[2]:.4f} % ({proshlaya[0]})")
    else:
        log("невырожденных вариантов при закрытии d нет — таблицы лучшего не пишутся")
    (docs / "KRUG_7_itog.md").write_text(krug7_itog.tekst(df, sv, protiv, dsr, nomer, proshlaya, nichi, yakor) + "\n")


def main(argv=None, log=print):
    ap = argparse.ArgumentParser()
    ap.add_argument("--kub", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--docs", default=str(DOCS))
    ap.add_argument("--processy", type=int, default=2)
    a = ap.parse_args(argv)
    out, docs = Path(a.out), Path(a.docs)
    out.mkdir(parents=True, exist_ok=True)
    docs.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    chestnost = proverit_chestnost(list(k7.KARTA_7) + [k7.YAKOR], log)
    varianty = [v for v in k7.KARTA_7 if chestnost[v.nomer] == "да"]
    for v in k7.KARTA_7:
        if chestnost[v.nomer] != "да":
            log(f"ВАРИАНТ {v.nomer} НЕ ПРОШЁЛ ТЕСТ ЧЕСТНОСТИ — в таблицу не входит")
    if chestnost[k7.YAKOR.nomer] != "да":
        log("ЯКОРЬ НЕ ПРОШЁЛ ТЕСТ ЧЕСТНОСТИ — счёт остановлен")
        return 2
    res, per, kub = krug7_schet.schitat(a.kub, varianty + [k7.YAKOR], out, a.processy, log)
    df = kt7.tablica_kruga(varianty, res, chestnost, k7.KARTA_7)
    zapisat(varianty, res, per, kub, df, docs, log)
    log(f"готово за {time.time() - t0:.0f} с; строк в KRUG_7.csv: {len(df)}")
    return 0 if len(varianty) == len(k7.KARTA_7) else 1


if __name__ == "__main__":
    sys.exit(main())
