"""K9: счётчик круга 3 (вызывается `krug --karta 3`): честность → счёт 12 вариантов × 3 исполнения → таблицы KRUG_3*.csv, KRUG_3_tablica.md.

python3 -m moex_volatility.kontr.chestnyj.krug --karta 3 --kub moex_volatility/kontr/out/kub/k6_2026-12-04 --out <новый каталог> [--processy 6]
Карточка — KARTOCHKA_3.md, определения — KRUG_3_opredeleniya.md (записаны до счёта). Кругы 1 и 2 читаются из docs/…/KRUG_1.csv, KRUG_2.csv (не меняются).
"""
import tempfile
import time
from pathlib import Path

import pandas as pd

from . import krug2_schet, krug2_tablicy as kt, krug3_chestnost, krug3_schet, krug3_tablicy as kt3, krug_chestnost, krug_dsr, krug_mera, krug_schet, krug_tablicy
from .krug_varianty import KARTA_1, KARTA_2, KARTY

DOCS = Path(__file__).resolve().parents[3] / "docs/plany/kontr/chestnyj"
LUCHSHAYA_KRUGA_2 = 100.4                    # PRAVILA / KRUGI.md: лучшая невырожденная мера круга 2 (W01, закрытие d); точное значение читается из KRUG_2.csv
N_POPYTOK = 129


def proverit_chestnost(varianty, log=print):
    """{nomer: 'да' | 'нет'}: выбор года Y не зависит от цен с первой сессии Y (порча всех цен / только первой сессии)."""
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        stend = krug_chestnost.Stend(Path(tmp), 2018)
        for v in varianty:
            ok, msg = krug3_chestnost.proverit(v, stend)
            out[v.nomer] = "да" if ok else "нет"
            log(f"  честность {v.nomer}: {out[v.nomer]}" + ("" if ok else f" — {msg}"))
    return out


def portfeli_dsr(a, per, kub, res, best, out, log):
    """Ряды портфеля (закрытие d) лучшего круга 3, лучшего круга 2 (W01), лучшего невырожденного круга 1 (V07) и базы V01 — для DSR и бутстрапа."""
    klyuch = lambda v: krug2_schet.vybory_klyucha(a.kub, v.klyuch_vybora, 0, out, krug2_schet.GODY, a.processy, log)
    poz = {best.nomer: res[(best.nomer, 0)]["poz"]}
    vyb07 = klyuch(KARTA_1[6])                                     # W01 и V07 — один выбор (этапный поиск без фильтра), сборка разная
    for v, vyb in ((KARTA_2[0], vyb07), (KARTA_1[6], vyb07), (KARTA_1[0], klyuch(KARTA_1[0]))):
        poz.setdefault(v.nomer, krug_schet.pozicii_varianta(kub, v, vyb))
    return {(nomer, sid): krug_mera.ryad_portfelya(per, [p[sid][t] for t in per.bumagi], 0) for nomer, p in poz.items() for sid in p}


def zapisat(a, varianty, res, per, kub, df, out, log):
    by = {v.nomer: v for v in varianty}
    df1, df2 = pd.read_csv(DOCS / "KRUG_1.csv"), pd.read_csv(DOCS / "KRUG_2.csv")
    dfs = {1: df1, 2: df2, 3: df}
    df.to_csv(out / "KRUG_3.csv", index=False)
    krug_tablicy.tablica_rezerva(varianty, res, per, kub).to_csv(out / "KRUG_3_rezerv.csv", index=False)
    sv = kt3.svodka(df)
    sv.to_csv(out / "KRUG_3_svodka.csv", index=False)
    (out / "KRUG_3_tablica.md").write_text(kt.chitaemaya(df) + "\n")
    kt3.luchshie_po_krugam(dfs).to_csv(out / "KRUG_3_luchshie_po_krugam.csv", index=False)
    kt3.protiv_sluchajnogo(dfs, pd.read_csv(DOCS / "KRUG_2_w13_povtory.csv")).to_csv(out / "KRUG_3_protiv_sluchajnogo.csv", index=False)
    log(sv.to_string(index=False))
    nomer = kt3.luchshij(df)
    if nomer is None:
        log("невырожденных вариантов при закрытии d нет — таблицы лучшего не пишутся")
        return
    best = by[nomer]
    krug_tablicy.tablica_tikerov(best, res, per).to_csv(out / "KRUG_3_luchshij_tikery.csv", index=False)
    kt3.tablica_parametrov(best, res).to_csv(out / "KRUG_3_parametry.csv", index=False)
    popytok = {sid: [x for d in dfs.values() for x in d[f"{sid}_sharpe_izbytochnyj"]] for sid in ("S1", "S2")}
    assert len(popytok["S1"]) == N_POPYTOK == len(popytok["S2"]), len(popytok["S1"])
    krug_dsr.tablica(portfeli_dsr(a, per, kub, res, best, out, log), popytok, N_POPYTOK).to_csv(out / "KRUG_3_luchshij_dsr.csv", index=False)
    log(f"лучший невырожденный (закрытие d): {best.nomer} {best.imya}; лучшая прошлых кругов — {LUCHSHAYA_KRUGA_2} %")


def main(a, log=print):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    vse = KARTY[a.karta]
    chestnost = proverit_chestnost(vse, log)
    varianty = [v for v in vse if chestnost[v.nomer] == "да"]
    for v in vse:
        if chestnost[v.nomer] != "да":
            log(f"ВАРИАНТ {v.nomer} НЕ ПРОШЁЛ ТЕСТ ЧЕСТНОСТИ — в таблицу не входит")
    res, per, kub = krug3_schet.schitat(a.kub, varianty, out, a.processy, log)
    df = kt3.tablica_kruga(varianty, res, chestnost, vse)
    zapisat(a, varianty, res, per, kub, df, out, log)
    log(f"готово за {time.time() - t0:.0f} с; строк в KRUG_3.csv: {len(df)}")
    return 0 if len(varianty) == len(vse) else 1
