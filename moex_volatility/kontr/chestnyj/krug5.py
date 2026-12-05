"""K10: счётчик круга 5 — 9 вариантов (критерий отбора, Z01–Z09) × 3 исполнения: честность → выбор → позиции → таблицы KRUG_5*.csv, KRUG_5_itog.md.

python3 -m moex_volatility.kontr.chestnyj.krug5 --kub moex_volatility/kontr/out/kub/k6_2026-12-04 --out <новый каталог> [--docs <каталог таблиц>] [--processy 3]
Кэш выбора — в --out; таблицы — в --docs (по умолчанию docs/plany/kontr/chestnyj). Карточка — KARTOCHKA_4_5_6.md, определения — KRUG_5_opredeleniya.md (до счёта).
"""
import argparse
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

from . import krug2_tablicy as kt, krug3_tablicy as kt3, krug5_chestnost, krug5_itog, krug5_schet, krug5_tablicy as kt5, krug_chestnost, krug_tablicy
from .krug5_karta import KARTA_5

DOCS = Path(__file__).resolve().parents[3] / "docs/plany/kontr/chestnyj"
KESH_BAZY = Path(__file__).resolve().parents[1] / "out/krug1"


def proverit_chestnost(varianty, log=print):
    """{nomer: 'да' | 'нет'}: выбор года Y не зависит от цен с первой сессии Y (порча всех цен / только первой сессии)."""
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        stend = krug_chestnost.Stend(Path(tmp), 2018)
        for v in varianty:
            ok, msg = krug5_chestnost.proverit(v, stend)
            out[v.nomer] = "да" if ok else "нет"
            log(f"  честность {v.nomer}: {out[v.nomer]}" + ("" if ok else f" — {msg}"))
    return out


def zapisat(a, varianty, res, per, kub, df, docs, log):
    by = {v.nomer: v for v in varianty}
    df.to_csv(docs / "KRUG_5.csv", index=False)
    sv = kt5.svodka(df)
    sv.to_csv(docs / "KRUG_5_svodka.csv", index=False)
    (docs / "KRUG_5_tablica.md").write_text(kt.chitaemaya(df) + "\n")
    protiv = kt3.protiv_sluchajnogo({5: df}, pd.read_csv(docs / "KRUG_2_w13_povtory.csv"))
    protiv.to_csv(docs / "KRUG_5_protiv_sluchajnogo.csv", index=False)
    log(sv.to_string(index=False))
    nomer = kt3.luchshij(df)
    m_x07 = krug5_itog.mera_x07(pd.read_csv(docs / "KRUG_3.csv"))
    dsr = None
    if nomer is not None:
        best = by[nomer]
        krug_tablicy.tablica_tikerov(best, res, per).to_csv(docs / "KRUG_5_luchshij_tikery.csv", index=False)
        krug_tablicy.tablica_parametrov(best, res).to_csv(docs / "KRUG_5_parametry.csv", index=False)
        porty = kt5.portfeli_dsr(kub, per, res, best, KESH_BAZY, log)
        dsr = kt5.tablica_dsr(porty, kt5.popytki_sharpe(docs, df))
        dsr.to_csv(docs / "KRUG_5_luchshij_dsr.csv", index=False)
        log(f"лучший невырожденный (закрытие d): {best.nomer} {best.imya}; прошлая лучшая — {m_x07:.2f} % (X07)")
    else:
        log("невырожденных вариантов при закрытии d нет — таблицы лучшего не пишутся")
    nichi = kt5.tablica_nichej(varianty, res)
    nichi.to_csv(docs / "KRUG_5_nichi.csv", index=False)
    (docs / "KRUG_5_itog.md").write_text(krug5_itog.tekst(df, sv, protiv, dsr, nomer, m_x07, nichi) + "\n")


def main(argv=None, log=print):
    ap = argparse.ArgumentParser()
    ap.add_argument("--kub", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--docs", default=str(DOCS))
    ap.add_argument("--processy", type=int, default=3)
    a = ap.parse_args(argv)
    out, docs = Path(a.out), Path(a.docs)
    out.mkdir(parents=True, exist_ok=True)
    docs.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    chestnost = proverit_chestnost(KARTA_5, log)
    varianty = [v for v in KARTA_5 if chestnost[v.nomer] == "да"]
    for v in KARTA_5:
        if chestnost[v.nomer] != "да":
            log(f"ВАРИАНТ {v.nomer} НЕ ПРОШЁЛ ТЕСТ ЧЕСТНОСТИ — в таблицу не входит")
    res, per, kub = krug5_schet.schitat(a.kub, varianty, out, a.processy, log)
    df = kt5.tablica_kruga(varianty, res, chestnost, KARTA_5)
    zapisat(a, varianty, res, per, kub, df, docs, log)
    log(f"готово за {time.time() - t0:.0f} с; строк в KRUG_5.csv: {len(df)}")
    return 0 if len(varianty) == len(KARTA_5) else 1


if __name__ == "__main__":
    sys.exit(main())
