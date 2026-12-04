"""L6: ставка периода 2 — отрезки применённого ряда; справочные строки «ставка хвоста как в конце 2025» (Д7: одна ставка на таблицу).

Ряд печати (`rf_daily`·365 из msp_positions) идёт до 30.12.2025 (21 % весь 2025 год), хвост 05.01–03.02.2026 — по датам вступления
в силу (16 %). Хвост чувствителен к ставке, поэтому рядом с базовыми Шарпами лежат Шарпы при ставке хвоста = ставке последнего дня 2025.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l6_raschet as R  # noqa: E402
import l6_vhod as I  # noqa: E402
from a_obshchee import HVOST_GOD  # noqa: E402

Y = R.Y
S_PECHAT = "ряд печати из msp_positions (rf_daily·365)"
S_KALENDAR = "даты вступления в силу, файл docs/issledovaniya/2026-10-30_kluchevaya_stavka_2025_2026.csv"
STAVKA_COLS = ["data_nachala", "data_konca", "stavka_pct_godovyh", "chislo_dat", "istochnik"]
EW, W2 = "ravnye_vesa_W1_EW", "pechat_W2_InvVol"


def stroka(tip, per, st, sk, tk, m, b, m5=None, prim=""):
    """Строка таблицы l6_spravochnye: Шарп со ставкой и торговый, база и разность; m5 — определение stage5 (если нужно)."""
    return {"tip": tip, "period": per, "strategiya": st, "skhema": sk, "isklyucheno": tk, "sharpe_stavka": m["sharpe"],
            "sharpe_torgovyj": m["sharpe_trading"], "bazovyj_sharpe_stavka": b["sharpe"], "delta": m["sharpe"] - b["sharpe"],
            "sharpe_srednee_po_bumagam_s_dannymi": m5["sharpe"] if m5 else float("nan"), "primechanie": prim}


def rf_kak_2025(rf):
    """Ряд, у которого даты после конца периода 1 (30.12.2025, последний день ряда печати) заменены ставкой этого дня."""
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
            f"ставка последнего дня ряда печати {I.P1_END:%d.%m.%Y} {rf[I.P1_END] * 100:.2f} %")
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


def tablica_stavki(rf, fajl=None, pechat_konec=None):
    """Отрезки постоянной ставки ряда, применённого в расчёте периода 2 (03.01.2022–03.02.2026), с источником каждого отрезка."""
    r = rf[(rf.index >= I.START) & (rf.index <= I.LAST)].sort_index()
    pct = (r * 100).round(6)
    if fajl:
        ist = pd.Series(f"--stavka: файл {Path(fajl).name}", index=r.index)
    else:
        ist = pd.Series([S_PECHAT if x <= pechat_konec else S_KALENDAR for x in r.index], index=r.index)
    kluch = ((pct != pct.shift()) | (ist != ist.shift())).cumsum()
    rows = [{"data_nachala": g.index[0].date().isoformat(), "data_konca": g.index[-1].date().isoformat(),
             "stavka_pct_godovyh": float(pct[g.index[0]]), "chislo_dat": len(g), "istochnik": ist[g.index[0]]}
            for _, g in r.groupby(kluch)]
    return pd.DataFrame(rows, columns=STAVKA_COLS)
