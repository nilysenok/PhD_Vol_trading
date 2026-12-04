"""L6: ставка — отрезки ряда диссертации против основного ряда; справочные строки «ставка хвоста как в конце 2025» и «основной ряд
против ряда диссертации» (Д7: одна ставка на столбец).

ОСНОВНОЙ ряд (Д-008) — ключевая ставка по датам вступления в силу (`stavka_klyuchevaya.csv`) на всём периоде. Справочный ряд диссертации:
`rf_daily`·365 из msp_positions до 30.12.2025 (21 % весь 2025 год), дальше — основной ряд (16 %; хвост — 27 торговых дат с 05.01.2026,
a_obshchee.HVOST_NACHALO, HVOST_DAT). Каждая справочная строка считается дважды — при основном ряду (столбцы без суффикса) и при ряде
диссертации (суффикс `_ryad_dissertacii`): `slit`. Рядом с каждым отрезком ряда диссертации — основной ряд на тех же датах.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l6_raschet as R  # noqa: E402
import l6_vhod as I  # noqa: E402
from a_obshchee import HVOST_GOD  # noqa: E402
from l6_klyuch import ryad_rascheta  # noqa: E402

Y = R.Y
S_PECHAT = "ряд печати из msp_positions (rf_daily·365)"
S_KALENDAR = "основной ряд по датам вступления в силу, файл docs/plany/diap/stavka_klyuchevaya.csv"
STAVKA_COLS = ["data_nachala", "data_konca", "stavka_pct_godovyh", "chislo_dat", "istochnik", "klyuchevaya_stavka_po_datam_vstupleniya",
               "ryad_raven_klyuchevoj", "klyuchevaya_pometka"]
NET_ISTOCHNIKA = "нет источника в ветке"
EW, W2 = "ravnye_vesa_W1_EW", "pechat_W2_InvVol"
NAN = float("nan")
SUF = "_ryad_dissertacii"
DIS = {"sharpe_stavka": "sharpe_stavka" + SUF, "bazovyj_sharpe_stavka": "bazovyj_sharpe" + SUF, "delta": "delta" + SUF,
       "sharpe_srednee_po_bumagam_s_dannymi": "sharpe_srednee" + SUF}  # поля строки, зависящие от ставки → их двойники


def stroka(tip, per, st, sk, tk, m, b, m5=None, prim="", chislo=NAN):
    """Строка таблицы l6_spravochnye: Шарп со ставкой и торговый, база и разность; m5 — определение stage5 (если нужно);
    chislo — число строки (дата-счёт, годы, входы, Шарп × 17/16), у строк с Шарпами пусто."""
    return {"tip": tip, "period": per, "strategiya": st, "skhema": sk, "isklyucheno": tk, "sharpe_stavka": m["sharpe"],
            "sharpe_torgovyj": m["sharpe_trading"], "bazovyj_sharpe_stavka": b["sharpe"], "delta": m["sharpe"] - b["sharpe"],
            "sharpe_srednee_po_bumagam_s_dannymi": m5["sharpe"] if m5 else NAN, "primechanie": prim, "chislo": chislo}


def slit(osn, dis):
    """Строка при основном ряду + двойники зависящих от ставки полей при ряде диссертации (сразу после своих). Ключи строк совпадают.
    Примечание у строк про ставку хвоста: текст при каждом ряду (ставки разные)."""
    ki = ("tip", "period", "strategiya", "skhema", "isklyucheno")
    if any(osn[k] != dis[k] for k in ki):
        raise ValueError(f"строки двух рядов не совпали: {[osn[k] for k in ki]} / {[dis[k] for k in ki]}")
    out = {}
    for k, v in osn.items():
        out[k] = (f"основной ряд: {v}; ряд диссертации: {dis[k]}" if k == "primechanie" and v != dis[k]
                  and osn["tip"].startswith(("p2_stavka_hvosta", "hvost_2026")) else v)
        if k in DIS:
            out[DIS[k]] = dis[k]
    return out


def stroka_chisla(tip, per, st, chislo, prim):
    """Строка l6_spravochnye без Шарпов: одно число и пояснение (даты периода, выходные, годы, сделки в год, входы)."""
    nul = {"sharpe": NAN, "sharpe_trading": NAN}
    return stroka(tip, per, st, "", "", nul, nul, prim=prim, chislo=chislo)


def rf_kak_2025(rf):
    """Ряд, у которого даты после конца периода 1 (30.12.2025, последний день ряда печати) заменены ставкой этого дня
    (у основного ряда она равна ставке хвоста — замена ничего не меняет)."""
    alt = rf.copy()
    alt[alt.index > I.P1_END] = rf[I.P1_END]
    return alt


def skhemy_hvosta(st):
    """(метка схемы, портфель(d, rf)): S5 — равные веса и W2_InvVol; S6 — только равные веса (схема печати S6 = W1_EW)."""
    out = [(EW, R.portfel_ravnye)]
    return out + ([(W2, lambda d, rf: R.portfel_pechat("S5", d, rf))] if st == "S5" else [])


def stroki_hvosta(dd, rf):
    """Шарп периода 2 и самого хвоста 2026 при ставке хвоста и при ставке последнего дня 2025 (по схемам skhemy_hvosta)."""
    if not (dd["P2"]["S5"]["date"].dt.year == HVOST_GOD).any():
        return []  # в данных нет хвоста — строк нет
    alt, rows = rf_kak_2025(rf), []
    prim = (f"ставка хвоста {rf[rf.index > I.P1_END].iloc[0] * 100:.2f} %, "
            f"ставка последнего дня периода 1 {I.P1_END:%d.%m.%Y} {rf[I.P1_END] * 100:.2f} %")
    hv = lambda p: Y.metrics(p[p.index.year == HVOST_GOD])  # noqa: E731  (хвост — срез года из ряда периода 2)
    for st in ("S5", "S6"):
        d = dd["P2"][st]
        for sk, f in skhemy_hvosta(st):
            base, cand = f(d, rf), f(d, alt)
            p = prim + ("; схема печати S6 = равные веса" if st == "S6" else "")
            rows += [stroka("p2_stavka_hvosta_kak_2025", "P2", st, sk, "", Y.metrics(cand), Y.metrics(base), prim=p),
                     stroka("hvost_2026_stavka_hvosta", "P2", st, sk, "", hv(base), hv(base), prim=p + "; Шарп только за хвост"),
                     stroka("hvost_2026_stavka_kak_2025", "P2", st, sk, "", hv(cand), hv(base), prim=p + "; Шарп только за хвост")]
    return rows


def stroki_klyuch(dd, rf, rf2):
    """Основной ряд (ключевая ставка по датам вступления в силу) на всём периоде рядом с рядом диссертации rf2: периоды 1 и 2, S5 (равные
    веса и схема печати) и S6 (равные веса = схема печати). Основной столбец — основной ряд; базовый и двойник — ряд диссертации;
    delta — основной минус ряд диссертации."""
    rows = []
    prim = "основной ряд (ключевая ставка по датам вступления в силу) против ряда диссертации; двойник — ряд диссертации"
    for per, yrs in (("P1", Y.OOS_YEARS), ("P2", R.YEARS)):
        for st in ("S5", "S6"):
            d = dd[per][st]
            fs = [(EW, lambda r: R.portfel_ravnye(d, r, yrs))] + ([(W2, lambda r: R.portfel_pechat(st, d, r, yrs))] if st == "S5" else [])
            for sk, f in fs:
                b = Y.metrics(f(rf2))
                rows.append(slit(stroka("stavka_vstuplenie_ves_period", per, st, sk, "", Y.metrics(f(rf)), b, prim=prim),
                                 stroka("stavka_vstuplenie_ves_period", per, st, sk, "", b, b, prim=prim)))
    return rows


def klyuchevaya_otrezka(dates, pct, kl):
    """(текст «значение % (с даты вступления)», «да/нет/пусто — ряд равен ключевой», пометка) для дат отрезка и его ставки pct."""
    k = kl.reindex(dates).round(6)
    if k.isna().all():
        return "", "", NET_ISTOCHNIKA
    vstup = kl.index[kl.ne(kl.shift())]
    kuski = [f"{v:.2f} % (с {vstup[vstup <= dt].max():%d.%m.%Y})" for dt, v in k[k.ne(k.shift()) & k.notna()].items()]
    razn = float((k[k.notna()] - pct).abs().max())
    pometki = ([f"ряд расчёта расходится с ключевой ставкой по датам вступления: до {razn:.2f} п. п."] if razn >= 1e-9 else []) + \
              ([f"{NET_ISTOCHNIKA} до {kl.index[0]:%d.%m.%Y}"] if k.isna().any() else [])
    return "; ".join(kuski), "да" if razn < 1e-9 else "нет", "; ".join(pometki)


def tablica_stavki(rf, fajl=None, pechat_konec=None, dni=None, kl=None):
    """Отрезки постоянной ставки ряда `rf` (ряд диссертации) в расчёте периода 2 (03.01.2022–03.02.2026), с источником каждого отрезка.
    dni — торговые даты позиций: считаются только они (хвост — 27 дат, не календарные дни); без dni — все даты ряда.
    kl — основной ряд, % годовых (по умолчанию из ветки: `stavka_klyuchevaya.csv`): для каждого отрезка текст, «ряд равен основному»
    (поле `ryad_raven_klyuchevoj`), пометка."""
    r = ryad_rascheta(rf, dni)
    kl = I.stavka_osnovnaya() * 100 if kl is None else kl
    pct = (r * 100).round(6)
    if fajl:
        ist = pd.Series(f"--stavka: файл {Path(fajl).name}", index=r.index)
    else:
        ist = pd.Series([S_PECHAT if x <= pechat_konec else S_KALENDAR for x in r.index], index=r.index)
    kluch = ((pct != pct.shift()) | (ist != ist.shift())).cumsum()
    rows = [{"data_nachala": g.index[0].date().isoformat(), "data_konca": g.index[-1].date().isoformat(),
             "stavka_pct_godovyh": float(pct[g.index[0]]), "chislo_dat": len(g), "istochnik": ist[g.index[0]],
             **dict(zip(STAVKA_COLS[5:], klyuchevaya_otrezka(g.index, float(pct[g.index[0]]), kl)))}
            for _, g in r.groupby(kluch)]
    return pd.DataFrame(rows, columns=STAVKA_COLS)


def tablica_osnovnogo(path=I.F_STAVKA_OSN):
    """Шаги основного ряда, действующие на периоде расчёта (со шага, бывшего в силе на 03.01.2022, до 03.02.2026), с источником каждого."""
    f = pd.read_csv(path)
    d = pd.to_datetime(f["data_vstupleniya"])
    return f[(d >= d[d <= I.START].max()) & (d <= I.LAST)].reset_index(drop=True)
