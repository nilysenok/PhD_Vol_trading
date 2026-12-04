"""L6: итоговые таблицы подхода A по S5/S6 из готовых позиций (новых прогонов стратегий нет).

python3 scripts/diap/l6_a_tablicy.py [--stavka файл.csv|.parquet]   — построить и записать таблицы в docs/plany/diap/tables/l6_*.csv
python3 scripts/diap/l6_a_tablicy.py --check                        — сверка с файлами печати и с записанными таблицами; последняя строка OK
python3 scripts/diap/l6_a_tablicy.py --check-svod                   — в l6_svod.csv по 13 строк на период, поля заполнены
Данные позже 03.02.2026 не читаются: вход с такой строкой — отказ, код 2. --stavka: ряд обязан покрывать весь период
расчёта (с 03.01.2022) и не содержать дат после 03.02.2026, иначе отказ, код 2. Определения показателей — l6_raschet.py (Д7).
Ставка (Д-008): ОСНОВНОЙ ряд — ключевая по датам вступления (`docs/plany/diap/stavka_klyuchevaya.csv`, собирает `l7_stavka.py`); Шарп считается
при нём и (справочно, столбцы `*_ryad_dissertacii`) при ряде диссертации. `--check` сверяет с файлами печати по ряду диссертации.
Порядок: L4 → L7 (`l7_otbory.py`, полный прогон ~20 минут) → L6; нет выхода L7 (docs/plany/diap/vyhod/l7, он в git) — отказ, код 2, с указанием.
Таблицы: числа — 6 знаков после запятой; l6_stavka.csv — отрезки ставки периода 2. Код возврата 0 — расчёт исполнен (и сверка прошла).
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l6_dop as Dop  # noqa: E402
import l6_klyuch as K  # noqa: E402
import l6_param as P  # noqa: E402
import l6_prichiny as Pr  # noqa: E402
import l6_raschet as R  # noqa: E402
import l6_sverka as S  # noqa: E402
import l6_stavka as V  # noqa: E402
import l6_tabl as T  # noqa: E402
import l6_vhod as I  # noqa: E402
from a_obshchee import F_NAPECHATANO, HVOST_DAT, HVOST_GOD, HVOST_NACHALO, tekst_csv  # noqa: E402
from l7_stavka import F_POPRAVKI  # noqa: E402

Y = R.Y
OUT = I.ROOT / "docs/plany/diap/tables"
SVOD_COLS = ["period", "strategiya", "pokazatel", "napechatano", "dopusk_min", "dopusk_max", "vosproizvedeno", "otklonenie_pct",
             "v_predelah_5pct", "sovpadaet_pri_okruglenii", "vosproizvedeno_ryad_dissertacii", "otklonenie_ryad_dissertacii_pct",
             "v_predelah_5pct_ryad_dissertacii", "sovpadaet_pri_okruglenii_ryad_dissertacii", "opredelenie", "istochnik", "prichina",
             "ryadom", "resheno_vladelcem"]
VYHOD_L7 = "python3 scripts/diap/l7_otbory.py --vyhod docs/plany/diap/vyhod/l7 (полный прогон идёт около 20 минут при двух процессах)"


def vhody(stavka=None):
    fs = {"wf_positions_A.parquet (П1)": I.F_WF, "pozicii_S5S6_daily.parquet (П2)": I.F_POZ, "ohlcv_daily_full.parquet": I.F_OHLCV,
          "msp_positions.parquet (ряд ставки диссертации, П1)": I.F_MSP_POS,
          "stavka_klyuchevaya.csv (ОСНОВНОЙ ряд ставки: ключевая по датам вступления)": I.F_STAVKA_OSN,
          "kluchevaya_stavka_2025_2026.csv (вход основного ряда, 2025–2026)": I.F_STAVKA,
          "key_rate_cbr_vladelec.csv (вход основного ряда: ключевая ставка владельца)": K.F_VLADELEC,
          "klyuchevaya_stavka_fevral_2022.csv (вход основного ряда: поправка по первоисточнику)": F_POPRAVKI,
          "per_ticker_stats.csv": I.F_PTK, "msp_results.csv": I.F_MSP, "perstrat_results.csv": I.F_PERSTRAT,
          "parametry.csv (L4)": P.F_L4, "parametry_A_varianty.csv (L7, V0, 2026)": P.F_L7, "l2_ustojch_bumagi.csv": I.F_USTOJ,
          "fig_4_1_4_2.py": I.F_FIG, "napechatano_A.csv (напечатанное A, слова владельца Д-006)": F_NAPECHATANO}
    if stavka:
        fs["--stavka (файл ставки расчёта)"] = Path(stavka).resolve()
    return pd.DataFrame([{"vhod": k, "sha256": I.sha256(v), "put": _put(v)} for k, v in fs.items()])


def _put(v):
    return str(v.relative_to(I.ROOT)) if v.is_relative_to(I.ROOT) else str(v)


def proverit_nalichie():
    """l6 читает выход L7 (параметры V0 за 2026), выход L4 (позиции П2), таблицу L2: нет — отказ с указанием, что запустить."""
    net = [_put(f) for f in (P.F_L7, I.F_POZ, P.F_L4, I.F_USTOJ) if not f.exists()]
    if net:
        raise ValueError(f"нет входов: {', '.join(net)}. Порядок: L4 → L7 → L6. Выход L7 (vyhod/l7, он в git) строится: {VYHOD_L7}; "
                         "выход L4 и таблица L2 — своими листами")


def postroit(stavka=None):
    """Все таблицы в памяти. Возвращает (таблицы, контекст для сверки)."""
    proverit_nalichie()
    dd = {"P1": I.pozicii_p1(), "P2": I.pozicii_p2()}
    rf = I.stavka_iz_faila(stavka) if stavka else I.stavka_umolchanie()  # ОСНОВНОЙ ряд (Д-008): ключевая по датам вступления
    rf2 = I.stavka_dissertacii()  # справочный ряд диссертации: как в печати до 30.12.2025, дальше основной
    yrs = {"P1": Y.OOS_YEARS, "P2": R.YEARS}
    res = {p: {st: R.pokazateli(st, dd[p][st], rf, yrs[p]) for st in ("S5", "S6")} for p in dd}
    res2 = {p: {st: R.pokazateli(st, dd[p][st], rf2, yrs[p]) for st in ("S5", "S6")} for p in dd}
    kont, sv = Pr.kontekst(res, dd, rf), []
    for p in dd:
        sv += T.svod(res[p], p, kont, res2[p])
        sv.append(T.korr_row(p, dd[p]["S5"], dd[p]["S6"], rf, kont, rf2))
    god = []
    for st in ("S5", "S6"):
        for r in R.po_godam(st, dd["P2"][st], rf, rf2=rf2):
            hv = f"{kont['dnej_hvosta']} дней, не годовой показатель" if r["god"] == HVOST_GOD else ""
            god.append({"strategiya": st, **r, "pometka": "; ".join(x for x in (r["pometka"], hv) if x)})
    par, dni = P.parametry(), dd["P2"]["S5"]["date"].unique()
    tb = {"svod": pd.DataFrame(sv)[SVOD_COLS], "opredeleniya": T.opredeleniya(res2["P1"], dd["P1"]),
          "po_tikeram": pd.concat([T.po_tikeram(res[p], p, par, res2[p]) for p in dd]), "parametry": par,
          "po_godam": pd.DataFrame(god),
          "spravochnye": pd.concat([S.spravochnye(dd, rf, rf2), pd.DataFrame(Dop.stroki_perioda(dd, res))], ignore_index=True),
          "stavka": V.tablica_stavki(rf2, None, I.stavka_hranimaya().index.max(), dni=dni, kl=rf * 100),
          "stavka_rashozhdeniya": K.otrezki_rashozhdeniya(K.ryad_rascheta(rf2, dni), rf * 100),
          "stavka_osnovnaya": V.tablica_osnovnogo(),
          "fig41_sverka": T.sverka_fig(res["P1"]), "vhody": vhody(stavka)}
    return tb, {"dd": dd, "res": res2, "rf": rf2, "res_osn": res, "rf_osn": rf}


tekst = tekst_csv  # одно определение текста таблиц (6 знаков после запятой) — a_obshchee


def zapisat(tb):
    OUT.mkdir(parents=True, exist_ok=True)
    for k, df in tb.items():
        (OUT / f"l6_{k}.csv").write_text(tekst(df), encoding="utf-8")
    return [f"l6_{k}.csv: {len(df)} строк" for k, df in tb.items()]


def proverit_svod(sv):
    bad = []
    for p, g in sv.groupby("period"):
        if len(g) != 13:
            bad.append(f"svod {p}: {len(g)} строк, нужно 13")
        pustye = g[["otklonenie_pct", "v_predelah_5pct", "sovpadaet_pri_okruglenii"]].isna().sum().sum()
        if pustye or not set(g["v_predelah_5pct"]) <= {"да", "нет"} or not set(g["sovpadaet_pri_okruglenii"]) <= {"да", "нет"}:
            bad.append(f"svod {p}: пустых/неверных полей {pustye}")
    return bad


def sverit_chislo_strok(tb):
    """170 строк параметров (2×17×5); 68 строк по тикерам, у каждой заполнен «параметры по годам»."""
    bad = []
    if len(tb["parametry"]) != 170:
        bad.append(f"parametry: {len(tb['parametry'])} строк, нужно 170")
    pt = tb["po_tikeram"]
    if len(pt) != 68 or (pt["parametry_po_godam"] == "").any():
        bad.append(f"po_tikeram: {len(pt)} строк (нужно 68), без параметров: {int((pt['parametry_po_godam'] == '').sum())}")
    return bad


def sverit_hvost(dd, stavka):
    """Хвост 2026: даты позиций после конца периода 1 — HVOST_DAT торговых дат с HVOST_NACHALO; последний отрезок l6_stavka — они же."""
    t, bad = Pr.dni_hvosta(dd), []
    if len(t) != HVOST_DAT or t.min() != HVOST_NACHALO:
        bad.append(f"хвост в позициях: {len(t)} дат с {t.min():%d.%m.%Y}, нужно {HVOST_DAT} с {HVOST_NACHALO:%d.%m.%Y}")
    p = stavka.iloc[-1]
    if p["data_nachala"] != HVOST_NACHALO.date().isoformat() or p["chislo_dat"] != HVOST_DAT:
        bad.append(f"l6_stavka: последний отрезок {p['data_nachala']}, {p['chislo_dat']} дат; нужно {HVOST_NACHALO:%Y-%m-%d}, {HVOST_DAT}")
    return bad


def sverka(tb, ctx):
    dd, res, rf = ctx["dd"], ctx["res"], ctx["rf"]
    bad, info = proverit_svod(tb["svod"]), []
    for st in ("S5", "S6"):
        bad += S.sverit_per_ticker(res["P1"][st][1], st) + S.sverit_msp(st, dd["P1"][st], rf)
        bad += S.sverit_perstrat(st, dd["P1"][st], rf) + S.sverit_skhema_pechati(st, res["P1"][st][2])
    bad += S.sverit_ustojch(tb["spravochnye"]) + S.sverit_delitel(tb["spravochnye"]) + sverit_chislo_strok(tb) + sverit_hvost(dd, tb["stavka"])
    b, i = S.sverit_p1_p2(dd["P1"], dd["P2"])
    b2, i2 = S.sverit_ceny(dd)
    b3, i3 = P.sverit_parametry(*P.chitat())
    bad, info = bad + b + b2 + b3, i + i2 + i3
    for k, df in tb.items():
        f = OUT / f"l6_{k}.csv"
        if not f.exists() or f.read_text(encoding="utf-8") != tekst(df):
            bad.append(f"{f.name}: файл отсутствует или не совпадает с пересчётом")
    return bad, info


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stavka")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--check-svod", action="store_true")
    a = ap.parse_args(argv)
    if a.check and a.stavka:
        print("--check сверяется с печатью и с сохранённой ставкой печати: --stavka не совмещается", file=sys.stderr)
        return 2
    if a.check_svod:
        sv = pd.read_csv(OUT / "l6_svod.csv")
        bad = proverit_svod(sv)
        print("; ".join(f"{p}: {len(g)} строк" for p, g in sv.groupby("period")) + f"; пустых полей: {sv[['otklonenie_pct']].isna().sum().sum()}")
        print("\n".join(bad) if bad else "OK")
        return 1 if bad else 0
    try:
        if a.stavka:
            I.stavka_iz_faila(a.stavka)  # отказ до чтения позиций: ряд не покрывает период или есть поздние даты
        tb, ctx = postroit(a.stavka)
    except ValueError as e:
        print(f"ОТКАЗ: {e}", file=sys.stderr)
        return 2
    if not a.check:
        print("\n".join(zapisat(tb)))
        return 0
    bad, info = sverka(tb, ctx)
    print("\n".join(info))
    print("\n".join(bad) if bad else "OK")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
