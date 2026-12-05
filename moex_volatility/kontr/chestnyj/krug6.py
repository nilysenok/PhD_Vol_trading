"""K10: счётчик круга 6 (Q01–Q07): честность → счёт 7 вариантов × 3 исполнения → таблицы KRUG_6*.csv, KRUG_6_itog.md.

python3 -m moex_volatility.kontr.chestnyj.krug6 --kub moex_volatility/kontr/out/kub/k6_2026-12-04 --out <новый каталог> [--processy 3]
Карточка — KARTOCHKA_4_5_6.md, определения — KRUG_6_opredeleniya.md (записаны до счёта). Круги 1–3 читаются из docs/…/KRUG_1.csv, KRUG_2.csv, KRUG_3.csv (не меняются).
Таблицы пишутся в --out; в docs/plany/kontr/chestnyj/ их кладёт исполнитель после просмотра. Процессов не больше 3.
"""
import argparse
import shutil
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

from . import krug2_schet, krug2_tablicy as kt, krug3_sborka, krug3_tablicy as kt3, krug6_chestnost, krug6_schet, krug6_tablicy as k6t, krug_chestnost, krug_dsr, krug_mera, krug_schet, krug_tablicy
from .krug6_varianty import KARTA_6, N_POPYTOK
from .krug_varianty import KARTA_1, KARTA_3

DOCS = Path(__file__).resolve().parents[3] / "docs/plany/kontr/chestnyj"
KESH_PROSHLYJ = Path(__file__).resolve().parents[3] / "moex_volatility/kontr/out/krug3"      # выборы X07 и V01 из счёта круга 3 (тот же код, тот же куб)
OTLADKA = 1e-9


def proverit_chestnost(varianty, log=print):
    """{nomer: 'да' | 'нет'}: выбор года Y не зависит от цен с первой сессии Y (порча всех цен / только первой сессии)."""
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        stend = krug_chestnost.Stend(Path(tmp), 2018)
        for v in varianty:
            ok, msg = krug6_chestnost.chesten(v, stend)
            out[v.nomer] = "да" if ok else "нет"
            log(f"  честность {v.nomer}: {out[v.nomer]}" + ("" if ok else f" — {msg}"))
    return out


def portfeli_dsr(a, per, kub, res, best, out, log):
    """Ряды портфеля (закрытие d) лучшего круга 6, лучшего круга 3 (X07) и базы V01; выборы X07 и V01 — из кэша круга 3 (копируются), иначе считаются заново."""
    for imya in ("vybor_polnaya_top_rash_sharpe_ic0_f0_e0.pkl", "vybor_etap_rash_sharpe_ic0_f1_e0.pkl"):
        if (KESH_PROSHLYJ / imya).exists() and not (out / imya).exists():
            shutil.copy(KESH_PROSHLYJ / imya, out / imya)
    x07, v01 = KARTA_3[6], KARTA_1[0]
    vx = krug2_schet.vybory_klyucha(a.kub, x07.klyuch_vybora, 0, out, krug2_schet.GODY, a.processy, log)
    v1 = krug2_schet.vybory_klyucha(a.kub, v01.klyuch_vybora, 0, out, krug2_schet.GODY, a.processy, log)
    poz = {best.nomer: res[(best.nomer, 0)]["poz"], x07.nomer: krug3_sborka.pozicii_varianta(kub, x07, vx), v01.nomer: krug_schet.pozicii_varianta(kub, v01, v1)}
    return {(nomer, sid): krug_mera.ryad_portfelya(per, [p[sid][t] for t in per.bumagi], 0) for nomer, p in poz.items() for sid in p}


def sverit_s_krugom_3(dsr):
    """Контроль пересчёта X07 и V01: Шарпы совпадают с KRUG_3_luchshij_dsr.csv (тот же код и те же выборы)."""
    old = pd.read_csv(DOCS / "KRUG_3_luchshij_dsr.csv")
    for r in dsr[dsr.variant.isin(["X07", "V01"])].itertuples():
        o = old[(old.variant == r.variant) & (old.strategiya == r.strategiya)].iloc[0]
        assert abs(o.sharpe - r.sharpe) < OTLADKA, (r.variant, r.strategiya, o.sharpe, r.sharpe)


def zapisat(a, varianty, res, per, kub, df, vse, out, log):
    by = {v.nomer: v for v in varianty}
    dfs = {1: pd.read_csv(DOCS / "KRUG_1.csv"), 2: pd.read_csv(DOCS / "KRUG_2.csv"), 6: df}
    df3 = pd.read_csv(DOCS / "KRUG_3.csv")
    df.to_csv(out / "KRUG_6.csv", index=False)
    sv = k6t.svodka(df)
    sv.to_csv(out / "KRUG_6_svodka.csv", index=False)
    (out / "KRUG_6_tablica.md").write_text(kt.chitaemaya(df) + "\n")
    povtory = pd.read_csv(DOCS / "KRUG_2_w13_povtory.csv")
    protiv = kt3.protiv_sluchajnogo({6: df}, povtory)
    protiv.to_csv(out / "KRUG_6_protiv_sluchajnogo.csv", index=False)
    log(sv.to_string(index=False))
    nomer = kt3.luchshij(df)
    if nomer is None:
        (out / "KRUG_6_itog.md").write_text(k6t.itog(df, sv, protiv, None, 0.0, None, time.strftime("%d.%m.%Y %H:%M"), None))
        log("невырожденных вариантов при закрытии d нет — таблицы лучшего не пишутся")
        return
    best = by[nomer]
    krug_tablicy.tablica_tikerov(best, res, per).to_csv(out / "KRUG_6_luchshij_tikery.csv", index=False)
    k6t.tablica_parametrov(best, res).to_csv(out / "KRUG_6_parametry.csv", index=False)
    proshlye = pd.concat([dfs[1], dfs[2], df3])
    popytok = {sid: [x for d in (proshlye, df) for x in d[f"{sid}_sharpe_izbytochnyj"]] for sid in ("S1", "S2")}
    assert len(popytok["S1"]) == len(proshlye) + len(df) == len(popytok["S2"]) and len(proshlye) == 129, len(popytok["S1"])
    dsr = krug_dsr.tablica(portfeli_dsr(a, per, kub, res, best, out, log), popytok, N_POPYTOK)
    sverit_s_krugom_3(dsr)
    dsr.to_csv(out / "KRUG_6_luchshij_dsr.csv", index=False)
    luchshie = kt3.luchshie_po_krugam({1: dfs[1], 2: dfs[2], 3: df3})
    proshlaya = float(luchshie[luchshie.ispolnenie == "zakrytie_d"].mera_pct.min())
    w13 = dfs[2][(dfs[2].variant == kt.KONTROL) & (dfs[2].ispolnenie == "zakrytie_d")].iloc[0]
    (out / "KRUG_6_itog.md").write_text(k6t.itog(df, sv, protiv, dsr, proshlaya, w13, time.strftime("%d.%m.%Y %H:%M"), nomer, len(proshlye) + len(df)))
    log(f"лучший невырожденный (закрытие d): {best.nomer} {best.imya}; лучшая прошлых кругов — {proshlaya:.6f} %")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--kub", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--processy", type=int, default=3)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    vse = list(KARTA_6)
    chestnost = proverit_chestnost(vse)
    varianty = [v for v in vse if chestnost[v.nomer] == "да"]
    for v in vse:
        if chestnost[v.nomer] != "да":
            print(f"ВАРИАНТ {v.nomer} НЕ ПРОШЁЛ ТЕСТ ЧЕСТНОСТИ — в таблицу не входит")
    res, per, kub = krug6_schet.schitat(a.kub, varianty, out, a.processy)
    df = k6t.tablica_kruga(varianty, res, chestnost, vse)
    zapisat(a, varianty, res, per, kub, df, vse, out, print)
    print(f"готово за {time.time() - t0:.0f} с; строк в KRUG_6.csv: {len(df)}")
    return 0 if len(varianty) == len(vse) else 1


if __name__ == "__main__":
    sys.exit(main())
