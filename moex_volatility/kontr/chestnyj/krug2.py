"""K8: счётчик круга 2 (вызывается `krug --karta 2`): честность новых видов → счёт 13 вариантов × 3 исполнения → таблицы KRUG_2*.csv, KRUG_2_tablica.md.

python3 -m moex_volatility.kontr.chestnyj.krug --karta 2 --kub moex_volatility/kontr/out/kub/k6_2026-12-04 --out <новый каталог> [--processy 6]
Карточка — KARTOCHKA_2.md, определения — KRUG_2_opredeleniya.md (записаны до счёта). Круг 1 читается из docs/…/KRUG_1.csv (не меняется).
"""
import tempfile
import time
from pathlib import Path

import pandas as pd

from . import krug2_chestnost, krug2_schet, krug2_sluchajnyj, krug2_tablicy as kt, krug_chestnost, krug_dsr, krug_mera, krug_schet, krug_tablicy
from .krug_varianty import KARTA_1, KARTY, POISKI_BEZ_DANNYH

KRUG_1_CSV = Path(__file__).resolve().parents[3] / "docs/plany/kontr/chestnyj/KRUG_1.csv"
LUCHSHAYA_KRUGA_1 = 109.4                    # PRAVILA, дополнение 05.12: лучшая невырожденная мера круга 1 (V07, закрытие d)


def proverit_chestnost(varianty, log=print):
    """{nomer: 'да' | 'нет'}: выбор (и допуск) года Y не зависят от цен с первой сессии Y; W13 — выбор не читает цен."""
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        stend = krug_chestnost.Stend(Path(tmp), 2018)
        for v in varianty:
            ok, msg = (krug_chestnost.bez_dannyh(v), "выбор читает данные") if v.poisk in POISKI_BEZ_DANNYH else krug2_chestnost.proverit(v, stend)
            out[v.nomer] = "да" if ok else "нет"
            log(f"  честность {v.nomer}: {out[v.nomer]}" + ("" if ok else f" — {msg}"))
    return out


def portfeli_dsr(a, per, kub, res, best, out, log):
    """Ряды портфеля (закрытие d) лучшего круга 2, лучшего невырожденного круга 1 (V07) и базы V01 — для DSR и бутстрапа."""
    porty = {}
    poz = {best.nomer: res[(best.nomer, 0)]["poz"]}
    for v in (KARTA_1[6], KARTA_1[0]):
        poz[v.nomer] = krug_schet.pozicii_varianta(kub, v, krug2_schet.vybory_klyucha(a.kub, v.klyuch_vybora, 0, out, krug2_schet.GODY, a.processy, log))
    for nomer, p in poz.items():
        for sid in p:
            porty[(nomer, sid)] = krug_mera.ryad_portfelya(per, [p[sid][t] for t in per.bumagi], 0)
    return porty


def zapisat(a, varianty, res, per, kub, df, out, log):
    by = {v.nomer: v for v in varianty}
    best = by[kt.luchshij(df)]
    df.to_csv(out / "KRUG_2.csv", index=False)
    krug_tablicy.tablica_rezerva(varianty, res, per, kub).to_csv(out / "KRUG_2_rezerv.csv", index=False)
    krug_tablicy.tablica_tikerov(best, res, per).to_csv(out / "KRUG_2_luchshij_tikery.csv", index=False)
    kt.tablica_parametrov(best, res).to_csv(out / "KRUG_2_parametry.csv", index=False)
    kt.tablica_dopuskov(res, varianty).to_csv(out / "KRUG_2_dopusk.csv", index=False)
    povtory = krug2_sluchajnyj.tablica_povtorov([res[("W13", e)]["povtory"] for e in range(3)])
    povtory.to_csv(out / "KRUG_2_w13_povtory.csv", index=False)
    df1 = pd.read_csv(KRUG_1_CSV)
    kt.protiv_sluchajnogo(df1, df, povtory).to_csv(out / "KRUG_2_protiv_sluchajnogo.csv", index=False)
    kt.vyrozhdennye_kruga_1(df1).to_csv(out / "KRUG_1_vyrozhdennye.csv", index=False)
    sv = kt.svodka(df)
    sv.to_csv(out / "KRUG_2_svodka.csv", index=False)
    (out / "KRUG_2_tablica.md").write_text(kt.chitaemaya(df) + "\n")
    popytok = {sid: list(df1[f"{sid}_sharpe_izbytochnyj"]) + list(df[f"{sid}_sharpe_izbytochnyj"]) for sid in ("S1", "S2")}
    assert len(popytok["S1"]) == 93, len(popytok["S1"])
    krug_dsr.tablica(portfeli_dsr(a, per, kub, res, best, out, log), popytok, 93).to_csv(out / "KRUG_2_luchshij_dsr.csv", index=False)
    log(f"лучший невырожденный (закрытие d): {best.nomer} {best.imya}; мера круга 1 — {LUCHSHAYA_KRUGA_1} %")
    log(sv.to_string(index=False))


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
    res, per, kub = krug2_schet.schitat(a.kub, varianty, out, a.processy, log)
    df = kt.tablica_kruga(varianty, res, chestnost, vse)
    zapisat(a, varianty, res, per, kub, df, out, log)
    log(f"готово за {time.time() - t0:.0f} с; строк в KRUG_2.csv: {len(df)}")
    return 0 if len(varianty) == len(vse) else 1
