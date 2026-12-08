"""Разбор потерь принятой цепочки Г7п (Z18): где лежит расстояние до целей. Разбор, не правило: ничего не отбирается, реестры не пишутся.

`python3 -m models_v2.gl3v.gibrid.razbor`            — пересобрать таблицы в `docs/plany/gibrid/razbor/`.
`python3 -m models_v2.gl3v.gibrid.razbor --check`    — пересобрать в памяти и сверить: М17 Г7п с записанными числами, суммы вкладов с М17
                                                       (1e-12), согласованность таблиц, совпадение с csv и блоков таблиц в `OTCHET.md` с csv; код возврата 0 — только при полном совпадении.
Просмотр потерь Г7п на full и тесте 2019; все «нижние границы» — задним числом, не прогноз.
"""
from __future__ import annotations

import sys

from . import razbor_dannye as rd
from . import razbor_otchet as ro
from . import razbor_tabl as rt
from . import razbor_yadro as ya

EPS = 1e-12


def _srezy():
    for imya in rd.SREZY:
        for h in rd.HORIZONTY:
            yield imya, h, rd.srez(imya, h)


def proverki() -> list:
    """Строки «ошибка: …» (пусто — всё сошлось); печатает построчные итоги."""
    err = []
    for imya, h, d in _srezy():
        m, s = ya.m17(d), float(d["vklad"].sum())
        ref = rd.M17_BEZ2022[h] if imya == "bez2022" else rd.M17_G7P[("T2019" if imya == "T2019" else "full", h)]
        nd = 4 if imya == "bez2022" else 5
        ok_ref, ok_sum = round(m, nd) == ref, abs(s - m) <= EPS
        print(f"{imya:8s} h{h:<2d} М17 {m:.6f} (источник {ref}) {'ok' if ok_ref else 'ОШИБКА'}; Σвкладов−М17 = {s - m:+.2e} {'ok' if ok_sum else 'ОШИБКА'}")
        err += ([] if ok_ref else [f"ошибка: М17 {imya} h{h}"]) + ([] if ok_sum else [f"ошибка: сумма вкладов {imya} h{h}"])
    return err


def soglasovannost(tabl: dict) -> list:
    """Внутренние тождества таблиц: Σ превышений по бумагам и по годам = М17 − цель; части D дают D; корзины дают 100 %."""
    err = []
    for (imya, h), g in tabl["BUMAGI"].groupby(["srez", "h"]):
        c = tabl["CHASTI"].query("srez == @imya and h == @h").iloc[0]
        for nm, t in (("бумаги", g), ("годы", tabl["GODY"].query("srez == @imya and h == @h"))):
            if abs(t["izb"].sum() - c["D"]) > EPS:
                err.append(f"ошибка: Σ превышений ({nm}) {imya} h{h} ≠ D")
        if abs(c["p1"] + c["p2"] + c["p3"] + c["p4"] - max(c["D"], 0)) > EPS:
            err.append(f"ошибка: части D {imya} h{h}")
        k = tabl["KORZINY"].query("srez == @imya and h == @h")
        z = k["dolya_m17_pct"]
        if abs(z.iloc[:6].sum() - 100) > 1e-8:
            err.append(f"ошибка: корзины не дают 100 % {imya} h{h}")
        if abs(z.iloc[6] + z.iloc[7] - 100) > 1e-8:
            err.append(f"ошибка: занижение + завышение ≠ 100 % {imya} h{h}")
    return err


def main(argv: list) -> int:
    if argv[1:] not in ([], ["--check"]):
        print(__doc__)
        return 2
    check = argv[1:] == ["--check"]
    err = proverki()
    tabl = rt.postroit()
    err += soglasovannost(tabl)
    sha = rt.sha_vhodov()
    if check:
        err += [f"ошибка: таблица {k} не совпала с файлом" for k in rt.sverit(tabl)]
        err += [f"ошибка: таблица {k} не совпала с файлом" for k in rt.sverit({"SHA_VHODOV": sha})]
        err += ro.proverit()
    else:
        rt.zapisat({**tabl, "SHA_VHODOV": sha})
        print(f"записано таблиц: {len(tabl) + 1} → {rt.DIR}")
    for e in err:
        print(e)
    print("ИТОГ: ВСЁ СОВПАЛО" if not err else f"ИТОГ: ОШИБОК {len(err)}")
    return 0 if not err else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
