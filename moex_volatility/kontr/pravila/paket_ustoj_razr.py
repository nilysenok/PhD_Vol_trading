"""K40: устойчивость варианта на данных РАЗРАБОТКИ (27.03.2015–30.12.2021) — `USTOJCHIVOST_<id>_{bez_bumagi,sdvig,butstrap}.csv` для пакета (раздел 5).
Формат файлов — как у `USTOJCHIVOST_I06_*`. Счёт — общие функции `vorota_ustoj_schet` (без бумаги — портфель из 16, сдвиги, блочный бутстрап); основное определение
(с дивидендами), календарная шкала, ставка разработки. Открытый период не читается.
Запуск: `python3 -m moex_volatility.kontr.pravila.paket_ustoj_razr --variant AC01 --out docs/plany/kontr/pravila`."""
import argparse
import dataclasses
from pathlib import Path

import pandas as pd

from . import bez_luchshih as bl, pokazateli_schet as ps, sborka_zagruzka, vorota_ustoj_schet as sc

OPR, SHKALA = "s_dividendami", "kalendarnaya"
KW = dict(index=False, lineterminator="\n", float_format="%.10g")
MALO, PORO_B = 50, 0.5
# Сдвиги карточки 25 для разрыва на открытии (`KARTOCHKA_25.md`, «Шаги для условия (д)»): имя, подпись, короткое имя пути, значения
SDVIGI_RAZRYV = (("maks_sig", "число сигналов в день", (3, 7)), ("porog@S1", "порог S1", (1.5, 2.5)), ("porog@S2", "порог S2", (3.0, 5.0)), ("cel", "цель", (0.25, 0.75)))


def spisok_razryva():
    """[(имя «путь=значение», путь, значение)] — как `vorota_ustoj_schet.spisok_sdvigov`, в порядке карточки 25."""
    return [(f"{put}={z:g}", put, float(z)) for put, _, zz in SDVIGI_RAZRYV for z in zz]


def _podpis(put):
    return next(p for k, p, _ in SDVIGI_RAZRYV if k == put)


def tablica_bez_bumagi(bb):
    """Строки `sc.bez_bumagi` → формат `USTOJCHIVOST_<id>_bez_bumagi.csv`."""
    return pd.DataFrame([{"ispolnenie": r["ispolnenie"], "strategiya": r["strategiya"], "bez_bumagi": r["bez_bumagi"], "tip": r["tip"],
                          "sharpe": r["sharpe_izbytochnyj"], "dohodnost_pct": r["dohodnost_pct"], "opredelenie": OPR, "shkala": SHKALA} for r in bb])


def bazovye(v):
    """{короткое имя: значение у варианта} для строк «базовое» каждого параметра (как в `USTOJCHIVOST_I06_sdvig.csv`: у каждого параметра свои строки `bazovoe = 1`)."""
    return {"maks_sig": v.S1.razryv_otkr.maks_signalov, "porog@S1": v.S1.razryv_otkr.porog, "porog@S2": v.S2.razryv_otkr.porog, "cel": v.S1.razryv_otkr.cel}


def vnutridnevnoj(v):
    """Признак варианта (не имя): бары сигнала не дневные и не недельные — условия проверяются на следующем баре (`paket_tablicy.vnutridnevnoj`)."""
    return v.S1.tf_signala not in ("1d", "1w")


def bez_luchshih3(rez):
    """{(исполнение, стратегия): Шарп без трёх лучших дней} — общая функция `bez_luchshih` (К-034, условие (е))."""
    return {(ps.ISPOLNENIYA[e], s): bl.bez_luchshih(getattr(rez[e], s).port, 3, rez[e].let)[1] for e in rez for s in ("S1", "S2")}


def _prover(r, bez, s):
    """Условия (а)(б)(е) одной стратегии на следующем баре: (б) = Шарп > 0,5 и сделок ≥ 50; (е) — без трёх лучших дней > 0,5 (нет числа — не выполнено)."""
    b = int(r[f"sharpe_izbytochnyj_{s}"] > PORO_B and r[f"sdelok_{s}"] >= MALO)
    x = bez.get((r["ispolnenie"], s), float("nan"))
    return {f"b_{s}": b, f"bez3_{s}": x, f"e_{s}": int(x > PORO_B)}


def _stroka(r, put, znach, baz, bez=None):
    malo = int(r["sdelok_S1"] < MALO or r["sdelok_S2"] < MALO)
    b = int(r["min4"] > PORO_B)
    row = {"parametr": f"{_podpis(put)} ({put})", "znachenie": znach, "bazovoe": baz, "ispolnenie": r["ispolnenie"],
           "sharpe_S1": r["sharpe_izbytochnyj_S1"], "sharpe_S2": r["sharpe_izbytochnyj_S2"], "sdelok_S1": r["sdelok_S1"], "sdelok_S2": r["sdelok_S2"],
           "min4": r["min4"], "malo_sdelok": malo, "b_vypolneno": int(b and not malo), "b_bez_ucheta_malo": b, "opredelenie": OPR, "shkala": SHKALA}
    if bez is not None:       # внутридневной вариант: по стратегиям; в таблице пакета читается строка следующего бара
        row.update({**_prover(r, bez, "S1"), **_prover(r, bez, "S2")})
    return row


def tablica_sdvig(sd, baza_znach, bez=None):
    """Строки `sc.sdvigi` → формат `USTOJCHIVOST_<id>_sdvig.csv`: по параметру — его строки «базовое» (две, по исполнениям), затем сдвиги.
    Дневной вариант (`bez` нет): (б) — Шарп S1 и S2 > 0,5 при обоих исполнениях (`min4`) и сделок ≥ 50 у обеих. Внутридневной (`bez` — {имя сдвига: `bez_luchshih3`}):
    условия каждой стратегии отдельно на следующем баре (столбцы `b_S1`, `b_S2`, `bez3_*`, `e_*`), `b_vypolneno` у строки следующего бара — (б) S1."""
    base = [r for r in sd if r["bazovoe"] == 1]
    out = []
    for put, _, _ in SDVIGI_RAZRYV:
        zz = (lambda r: None) if bez is None else (lambda r: bez[r["sdvig"]])
        out += [_stroka(r, put, baza_znach[put], 1, zz(r)) for r in base]
        out += [_stroka(r, put, r["znachenie"], 0, zz(r)) for r in sd if r["bazovoe"] == 0 and r["parametr"] == put]
    t = pd.DataFrame(out)
    if bez is not None:       # итог кандидата (только S1) — одинаков в обеих строках значения: (а)(б) S1 на следующем баре
        sled = t[t["ispolnenie"] == ps.ISPOLNENIYA[1]].set_index(["parametr", "znachenie", "bazovoe"])["b_S1"]
        t["b_vypolneno"] = [int(sled.loc[(a, b, c)]) for a, b, c in zip(t["parametr"], t["znachenie"], t["bazovoe"])]
    return t


def tablica_butstrap(bs):
    cols = ["ispolnenie", "strategiya", "sharpe", "se", "p2_5", "p97_5", "dolya_gt0_5", "dolya_gt1_0", "dolya_gt0"]
    t = pd.DataFrame(bs)[cols]
    return t.assign(opredelenie=OPR, shkala=SHKALA)


def schitat(vid, v, schitat_fn, stavka_fn, spisok=None):
    """(bez_bumagi, sdvig, butstrap) — три таблицы в формате `USTOJCHIVOST_*`. `schitat_fn(v) -> {e: Rezultat}`."""
    v = dataclasses.replace(v, dividendy=True)
    baza = schitat_fn(v)
    bb = sc.bez_bumagi(vid, OPR, baza, stavka_fn)
    spisok = spisok or spisok_razryva()
    bez = {"baza": bez_luchshih3(baza)}

    def fn(x):                # сдвиги считаются по порядку списка: (е) снимается с того же результата
        r = schitat_fn(x)
        bez[spisok[len(bez) - 1][0]] = bez_luchshih3(r)
        return r
    sd = sc.sdvigi(vid, fn, v, spisok, baza)
    return (tablica_bez_bumagi(bb), tablica_sdvig(sd, bazovye(v), bez if vnutridnevnoj(v) else None),
            tablica_butstrap(sc.butstrap(vid, OPR, baza)))


def zapisat(out, vid, tabl):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for imya, t in zip(("bez_bumagi", "sdvig", "butstrap"), tabl):
        t.to_csv(out / f"USTOJCHIVOST_{vid}_{imya}.csv", **KW)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--variant", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--varianty", default=None)
    a = ap.parse_args(argv)
    from . import krug
    from .stavka_razrabotka import stavka
    v = sborka_zagruzka.zagruzit(Path(a.varianty or krug.VARIANTY) / f"{a.variant}.json")
    ist = krug.istochnik_razrabotki()
    zapisat(a.out, a.variant, schitat(a.variant, v, lambda x: ps.schitat_variant(ist, x, ps.RAZRABOTKA, stavka, shkala=SHKALA), stavka))


if __name__ == "__main__":
    main()
