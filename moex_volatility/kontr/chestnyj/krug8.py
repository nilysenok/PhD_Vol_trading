"""K11: счётчик круга 8 — 8 вариантов (U01–U08) × 3 исполнения: честность → якорь Z03 → выбор → позиции → таблицы KRUG_8*.csv, KRUG_8_itog.md.

python3 -m moex_volatility.kontr.chestnyj.krug8 --kub moex_volatility/kontr/out/kub/k6_2026-12-04 --out <новый каталог> [--docs <каталог таблиц>] [--processy 2]
Кэш выбора — в --out; таблицы — в --docs (по умолчанию docs/plany/kontr/chestnyj). Карточка — KARTOCHKA_7_8.md, определения — KRUG_8_opredeleniya.md (до счёта).
Код возврата: 0 — все 8 вариантов прошли честность и якорь сошёлся; 1 — вариант не прошёл честность (в таблицу не входит); 2 — якорь Z03 не сошёлся (таблицы не пишутся).
"""
import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import krug2_tablicy as kt, krug3_tablicy as kt3, krug8_chestnost, krug8_dop as dop, krug8_itog, krug8_schet, krug8_tablicy as kt8, krug_chestnost, krug_tablicy
from .krug8_karta import KARTA_8, KONTROL, YAKOR

DOCS = Path(__file__).resolve().parents[3] / "docs/plany/kontr/chestnyj"


def proverit_chestnost(varianty, log=print):
    """{nomer: 'да' | 'нет'}: выбор года Y не зависит от цен с первой сессии Y (порча всех цен / только первой сессии)."""
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        stend = krug_chestnost.Stend(Path(tmp), 2018)
        for v in varianty:
            ok, msg = krug8_chestnost.proverit(v, stend)
            out[v.nomer] = "да" if ok else "нет"
            log(f"  честность {v.nomer}: {out[v.nomer]}" + ("" if ok else f" — {msg}"))
    return out


def fakty(res, df):
    """Измеренные факты о выборе: процент U03, клетки с резервом U08 (закрытие d)."""
    L = []
    if ("U03", 0) in res:
        x = res[("U03", 0)]["vybory"].values()
        p = [r["procent"] for r in x]
        L.append(f"U03 (закрытие d): итоговый процент p — 5 % в {sum(q == 5 for q in p)} клетках из {len(p)}, наибольший {max(p)} %, средний размер набора {np.mean([len(r['ks']) for r in x]):.0f} комбинаций.")
    r = df[(df.variant == "U08") & (df.ispolnenie == "zakrytie_d")]
    if len(r):
        r = r.iloc[0]
        L.append(f"U08 (закрытие d): клеток с резервом (допущенных меньше 50) — {int(r.kletok_s_rezervom)} из 136 (S1 {int(r.kletok_s_rezervom_S1)}, S2 {int(r.kletok_s_rezervom_S2)}).")
    return L


def zapisat(a, varianty, res, per, kub, df, docs, log):
    by = {v.nomer: v for v in varianty}
    df.to_csv(docs / "KRUG_8.csv", index=False)
    sv = kt8.svodka(df)
    sv.to_csv(docs / "KRUG_8_svodka.csv", index=False)
    (docs / "KRUG_8_tablica.md").write_text(kt.chitaemaya(df) + "\n")
    protiv = kt3.protiv_sluchajnogo({8: df}, pd.read_csv(docs / "KRUG_2_w13_povtory.csv"))
    protiv.to_csv(docs / "KRUG_8_protiv_sluchajnogo.csv", index=False)
    dop.tablica_povtorov_u07(res).to_csv(docs / "KRUG_8_u07_povtory.csv", index=False)
    log(sv.to_string(index=False))
    nomer = kt8.luchshij(df)
    dsr = None
    if nomer is not None:
        best = by[nomer]
        krug_tablicy.tablica_tikerov(best, res, per).to_csv(docs / "KRUG_8_luchshij_tikery.csv", index=False)
        kt8.tablica_parametrov(best, res).to_csv(docs / "KRUG_8_parametry.csv", index=False)
        dsr = dop.tablica_dsr(dop.portfeli_dsr(kub, per, res, best, log=log), dop.popytki_sharpe(docs, df))
        dsr.to_csv(docs / "KRUG_8_luchshij_dsr.csv", index=False)
        log(f"лучший невырожденный (закрытие d): {best.nomer} {best.imya}")
    else:
        log("невырожденных вариантов при закрытии d нет — таблицы лучшего не пишутся")
    return sv, protiv, dsr, nomer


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
    chestnost = proverit_chestnost(list(KARTA_8) + [YAKOR], log)
    if chestnost[YAKOR.nomer] != "да":
        log("ЯКОРЬ НЕ ПРОШЁЛ ТЕСТ ЧЕСТНОСТИ — счёт остановлен")
        return 2
    varianty = [v for v in KARTA_8 if chestnost[v.nomer] == "да"]
    for v in KARTA_8:
        if chestnost[v.nomer] != "да":
            log(f"ВАРИАНТ {v.nomer} НЕ ПРОШЁЛ ТЕСТ ЧЕСТНОСТИ — в таблицу не входит")
    res, per, kub = krug8_schet.schitat(a.kub, varianty + [YAKOR], out, a.processy, log)
    nichi = dop.tablica_nichej(varianty + [YAKOR], res)
    yakor = dop.tablica_yakorya(res, docs, nichi[nichi.variant == YAKOR.nomer].reset_index(drop=True))
    yakor.to_csv(docs / "KRUG_8_yakor.csv", index=False)
    log(yakor.to_string(index=False))
    if not yakor.ok.all():
        log("ЯКОРЬ Z03 НЕ СОШЁЛСЯ со строками KRUG_5.csv — таблицы круга не пишутся")
        return 2
    nichi = nichi[nichi.variant != YAKOR.nomer].reset_index(drop=True)
    df = kt8.tablica_kruga(varianty, res, chestnost, KARTA_8)
    sv, protiv, dsr, nomer = zapisat(a, varianty, res, per, kub, df, docs, log)
    nichi.to_csv(docs / "KRUG_8_nichi.csv", index=False)
    m_z03 = krug8_itog.mera_z03(pd.read_csv(docs / "KRUG_5.csv"))
    (docs / "KRUG_8_itog.md").write_text(krug8_itog.tekst(df, sv, protiv, dsr, nomer, m_z03, nichi, yakor, fakty(res, df)) + "\n")
    log(f"готово за {time.time() - t0:.0f} с; строк в KRUG_8.csv: {len(df)}; U07 в «лучшие» не входит ({KONTROL})")
    return 0 if len(varianty) == len(KARTA_8) else 1


if __name__ == "__main__":
    sys.exit(main())
