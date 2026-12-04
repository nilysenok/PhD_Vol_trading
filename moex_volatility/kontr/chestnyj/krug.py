"""K7: счётчик вариантов круга по карточке.

python3 -m moex_volatility.kontr.chestnyj.krug --karta 1 --kub moex_volatility/kontr/out/kub/k6_2026-12-04 --out <новый каталог> [--processy 6]

Порядок: (1) тест честности каждого варианта на синтетическом кубе — вариант, не прошедший, в таблицу не входит; (2) выбор по ключам и позиции 2022–2025
по трём исполнениям; (3) показатели, отклонения, мера, планка; (4) таблицы KRUG_<N>*.csv, KRUG_<N>_tablica.md, KRUG_<N>_svodka.csv в <out>.
Варианты — `krug_varianty.KARTY`. Определения — docs/plany/kontr/chestnyj/KRUG_1_opredeleniya.md.
"""
import argparse
import sys
import tempfile
import time
from pathlib import Path

from . import dvizhok, krug_chestnost, krug_dsr, krug_mera, krug_schet, krug_tablicy
from .krug_varianty import KARTY


def proverit_chestnost(varianty, log=print):
    """{nomer: 'да' | 'нет'}: порча цен с первой сессии года Y (все цены / только первая сессия) не меняет выбор Y."""
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        stend = krug_chestnost.Stend(Path(tmp), 2018)
        for v in varianty:
            if v.poisk in ("tochka", "nichego"):
                ok, msg = krug_chestnost.bez_dannyh(v), "выбор читает данные"
            else:
                ok, msg = krug_chestnost.chesten(v, stend)
            out[v.nomer] = "да" if ok else "нет"
            log(f"  честность {v.nomer}: {out[v.nomer]}" + ("" if ok else f" — {msg}"))
    return out


def luchshij(df, mesto=0):
    """Лучший вариант — наименьшая мера при основном исполнении (закрытие d); ничья — меньший номер попытки. mesto=1 — второй по мере."""
    return df[df.ispolnenie == "zakrytie_d"].sort_values(["mera_pct", "popytka"]).iloc[mesto].variant


def zapisat(a, varianty, res, per, kub, df, out, log):
    by = {v.nomer: v for v in varianty}
    best = by[luchshij(df)]
    n = a.karta
    df.to_csv(out / f"KRUG_{n}.csv", index=False)
    krug_tablicy.tablica_rezerva(varianty, res, per, kub).to_csv(out / f"KRUG_{n}_rezerv.csv", index=False)
    krug_tablicy.tablica_tikerov(best, res, per).to_csv(out / f"KRUG_{n}_luchshij_tikery.csv", index=False)
    vtoroj = by[luchshij(df, 1)]                      # справочно: второй по мере (лучший может оказаться почти пустым портфелем)
    krug_tablicy.tablica_tikerov(vtoroj, res, per).to_csv(out / f"KRUG_{n}_luchshij_tikery_vtoroj.csv", index=False)
    krug_tablicy.tablica_parametrov(best, res).to_csv(out / f"KRUG_{n}_parametry.csv", index=False)
    sv = krug_tablicy.svodka(df)
    sv.to_csv(out / f"KRUG_{n}_svodka.csv", index=False)
    (out / f"KRUG_{n}_tablica.md").write_text(krug_tablicy.chitaemaya(df) + "\n")
    porty = {(v.nomer, sid): krug_mera.ryad_portfelya(per, [res[(v.nomer, 0)]["poz"][sid][t] for t in per.bumagi], 0)
             for v in {best.nomer: best, "V01": by["V01"]}.values() for sid in dvizhok.STRATEGII}
    popytok = {sid: list(df[f"{sid}_sharpe_izbytochnyj"]) for sid in dvizhok.STRATEGII}
    krug_dsr.tablica(porty, popytok, len(df)).to_csv(out / f"KRUG_{n}_luchshij_dsr.csv", index=False)
    log(f"лучший вариант (закрытие d): {best.nomer} {best.imya}")
    log(sv.to_string(index=False))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--karta", type=int, required=True)
    ap.add_argument("--kub", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--processy", type=int, default=6)
    a = ap.parse_args(argv)
    if a.karta == 2:                                  # K8: круг 2 — отдельный поток (krug2.py); круг 1 не затронут
        from . import krug2
        return krug2.main(a)
    if a.karta == 3:                                  # K9: круг 3 — отдельный поток (krug3.py); круги 1 и 2 не затронуты
        from . import krug3
        return krug3.main(a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    vse = KARTY[a.karta]
    chestnost = proverit_chestnost(vse)
    varianty = [v for v in vse if chestnost[v.nomer] == "да"]
    for v in vse:
        if chestnost[v.nomer] != "да":
            print(f"ВАРИАНТ {v.nomer} НЕ ПРОШЁЛ ТЕСТ ЧЕСТНОСТИ — в таблицу не входит")
    res, per, kub = krug_schet.schitat(a.kub, varianty, out, a.processy)
    df = krug_tablicy.tablica_kruga(varianty, res, chestnost, vse)
    zapisat(a, varianty, res, per, kub, df, out, print)
    print(f"готово за {time.time() - t0:.0f} с; строк в KRUG_{a.karta}.csv: {len(df)}")
    return 0 if len(varianty) == len(vse) else 1


if __name__ == "__main__":
    sys.exit(main())
