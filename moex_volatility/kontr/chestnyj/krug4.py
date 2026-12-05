"""K10: счётчик круга 4 «размер и состав набора» (Y01–Y10): честность → счёт 10 вариантов × 3 исполнения → таблицы KRUG_4*.csv, KRUG_4_tablica.md.

python3 -m moex_volatility.kontr.chestnyj.krug4 --kub moex_volatility/kontr/out/kub/k6_2026-12-04 --out <новый каталог> [--processy 2]
Карточка — KARTOCHKA_4_5_6.md, определения — KRUG_4_opredeleniya.md (записаны до счёта). Круги 1–3 читаются из docs/…/KRUG_1.csv, KRUG_2.csv, KRUG_3.csv (не меняются).
Процессов ≤ 3: два рабочих и родитель.
"""
import argparse
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

from . import krug2_schet, krug2_tablicy as kt, krug3_sborka, krug4_chestnost, krug4_schet, krug4_tablicy as kt4, krug_chestnost, krug_dsr, krug_mera, krug_tablicy
from .krug4_varianty import KARTA_4, POPYTOK_VSEGO
from .krug_varianty import KARTA_1, KARTA_2, KARTA_3

DOCS = Path(__file__).resolve().parents[3] / "docs/plany/kontr/chestnyj"


def proverit_chestnost(varianty, log=print):
    """{nomer: 'да' | 'нет'}: выбор года Y не зависит от цен с первой сессии Y (порча всех цен / только первой сессии)."""
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        stend = krug_chestnost.Stend(Path(tmp), 2018)
        for v in varianty:
            ok, msg = krug4_chestnost.proverit(v, stend)
            out[v.nomer] = "да" if ok else "нет"
            log(f"  честность {v.nomer}: {out[v.nomer]}" + ("" if ok else f" — {msg}"))
    return out


def portfel_variant(a, per, kub, v, out, log):
    """Ряды портфеля (закрытие d) варианта прошлых кругов — выбор считается заново тем же кодом (`krug2_schet`), сборка — `krug3_sborka`."""
    vyb = krug2_schet.vybory_klyucha(a.kub, v.klyuch_vybora, 0, out, krug2_schet.GODY, a.processy, log)
    poz = krug3_sborka.pozicii_varianta(kub, v, vyb)
    return {(v.nomer, sid): krug_mera.ryad_portfelya(per, [poz[sid][t] for t in per.bumagi], 0) for sid in poz}


def tablica_dsr(a, per, kub, res, best, dfs, out, log):
    """DSR (N = 159) и бутстрап: лучший круга 4, лучший невырожденный прошлых кругов (читается из файлов), база V01."""
    by = {v.nomer: v for v in (*KARTA_1, *KARTA_2, *KARTA_3)}
    luchshij_proshlyh = kt4.luchshaya_proshlyh({k: d for k, d in dfs.items() if k != 4})[0]
    porty = {(best.nomer, sid): krug_mera.ryad_portfelya(per, [res[(best.nomer, 0)]["poz"][sid][t] for t in per.bumagi], 0) for sid in ("S1", "S2")}
    for nomer in (luchshij_proshlyh, "V01"):
        porty.update(portfel_variant(a, per, kub, by[nomer], out, log))
    return krug_dsr.tablica(porty, kt4.popytki_sharpe(dfs), POPYTOK_VSEGO)


def zapisat(a, varianty, res, per, kub, df, out, log):
    by = {v.nomer: v for v in varianty}
    dfs = {1: pd.read_csv(DOCS / "KRUG_1.csv"), 2: pd.read_csv(DOCS / "KRUG_2.csv"), 3: pd.read_csv(DOCS / "KRUG_3.csv"), 4: df}
    df.to_csv(out / "KRUG_4.csv", index=False)
    krug_tablicy.tablica_rezerva(varianty, res, per, kub).to_csv(out / "KRUG_4_rezerv.csv", index=False)
    sv = kt4.svodka(df)
    sv.to_csv(out / "KRUG_4_svodka.csv", index=False)
    (out / "KRUG_4_tablica.md").write_text(kt.chitaemaya(df) + "\n")
    kt4.protiv_sluchajnogo(df, pd.read_csv(DOCS / "KRUG_2_w13_povtory.csv")).to_csv(out / "KRUG_4_protiv_sluchajnogo.csv", index=False)
    log(sv.to_string(index=False))
    nomer = kt4.luchshij(df)
    if nomer is None:
        log("невырожденных вариантов при закрытии d нет — таблицы лучшего не пишутся")
        return
    best = by[nomer]
    krug_tablicy.tablica_tikerov(best, res, per).to_csv(out / "KRUG_4_luchshij_tikery.csv", index=False)
    kt4.tablica_parametrov(best, res).to_csv(out / "KRUG_4_parametry.csv", index=False)
    tablica_dsr(a, per, kub, res, best, dfs, out, log).to_csv(out / "KRUG_4_luchshij_dsr.csv", index=False)
    vn, vk, vm = kt4.luchshaya_proshlyh({k: d for k, d in dfs.items() if k != 4})
    log(f"лучший невырожденный (закрытие d): {best.nomer} {best.imya}; лучший прошлых кругов — {vn} (круг {vk}) {vm:.6f} %")


def main(argv=None, log=print):
    ap = argparse.ArgumentParser()
    ap.add_argument("--kub", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--processy", type=int, default=krug4_schet.RABOCHIH)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    chestnost = proverit_chestnost(KARTA_4, log)
    varianty = [v for v in KARTA_4 if chestnost[v.nomer] == "да"]
    for v in KARTA_4:
        if chestnost[v.nomer] != "да":
            log(f"ВАРИАНТ {v.nomer} НЕ ПРОШЁЛ ТЕСТ ЧЕСТНОСТИ — в таблицу не входит")
    res, per, kub = krug4_schet.schitat(a.kub, varianty, out, a.processy, log)
    df = kt4.tablica_kruga(varianty, res, chestnost, KARTA_4)
    zapisat(a, varianty, res, per, kub, df, out, log)
    log(f"готово за {time.time() - t0:.0f} с; строк в KRUG_4.csv: {len(df)}")
    return 0 if len(varianty) == len(KARTA_4) else 1


if __name__ == "__main__":
    sys.exit(main())
