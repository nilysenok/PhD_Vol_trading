"""M8a, раздел Б: Шарп портфеля S5 при весах, обратных волатильности (схема печати W2_InvVol), рядом с мерой при равных весах
(Д-008). Своей формулы нет: веса года — по дням до 1 января года, первый год — равные (`a_obshchee.portfel_pechat`); в периоде
2022–2025 берётся `sharpe_pechat` из `l7_ocenka.ocenit` — того же расчёта, что стоит в `tables/l7_svod.csv`; в режиме 2018–2021 —
тот же портфель по годам 2018–2021 (первый год 2018 — равные веса: данных до 2018 в таблице позиций режима нет). У S6 схема печати —
равные веса, отдельного значения нет (пусто)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import l2_yadro as Y  # noqa: E402
import l7_ocenka as O  # noqa: E402
import m_otbor as M  # noqa: E402
import m_rezhim as R  # noqa: E402
from a_obshchee import SHEMA_PECHATI, VES_MIN, portfel_pechat, vesa_po_godam  # noqa: E402


def test(kesh, itog, rf, s):
    """Шарп схемы печати варианта за 2022–2025 (S5 — обратные волатильности веса; S6 — None)."""
    if s != "S5":
        return None
    tabl = M.tablica_pozicij(kesh, itog, dict(M.STRAT)[s], "variant")
    return float(O.ocenit(tabl, rf, s, O.P1_END)[2]["sharpe_pechat"])


def ves_bez_sdelok_po_godam(tabl, s, konec=O.P1_END):
    """{год: (доля веса года на бумаги без сделок до этого года, {бумага: вес этих бумаг})} для S5 (M9a, раздел Б, п. 1). Веса —
    те же, что у `sharpe_obratnye_vol` (`a_obshchee.vesa_po_godam`, схема печати S5). «Бумага без сделок до года» — ни одного дня
    в позиции с начала периода по 31 декабря предыдущего года. Первый год периода не считается: до него в периоде сделок нет ни у
    кого, а его веса — равные (меньше 30 строк обучения). S6 (равные веса) — пустой словарь."""
    if s != "S5":
        return {}
    d = tabl[tabl["date"] <= konec].sort_values(["ticker", "date"]).reset_index(drop=True)
    goda = [y for y in Y.OOS_YEARS if (d["date"].dt.year == y).any()]
    vesa, itog = vesa_po_godam(d, SHEMA_PECHATI[s], goda), {}
    for y in goda[1:]:
        torgovali = set(d.loc[(d["date"].dt.year < y) & (d["position"] != 0), "ticker"])
        bez = {t: float(w) for t, w in vesa[y].items() if t not in torgovali}
        itog[y] = (sum(bez.values()), {t: w for t, w in bez.items() if w > VES_MIN})
    return itog


def ves_bez_sdelok(tabl, s, konec=O.P1_END):
    """Наибольшая по годам периода (кроме первого) доля веса года, %, пришедшаяся на бумаги, у которых до этого года в периоде не
    было ни одной сделки варианта (столбец `obr_vol_ves_bez_sdelok_pct`); у S6 и при одном годе — None."""
    po_godam = ves_bez_sdelok_po_godam(tabl, s, konec)
    return round(100.0 * max(v[0] for v in po_godam.values()), 6) if po_godam else None


def validaciya(tabl, rf, s):
    """Шарп схемы печати за 2018–2021 по таблице позиций режима validaciya (S5; S6 — None)."""
    if s != "S5":
        return None
    d = tabl[tabl["date"] <= R.KONEC_OCENKI].sort_values(["ticker", "date"]).reset_index(drop=True)
    god = [y for y in R.GODA if (d["date"].dt.year == y).any()]
    return float(Y.metrics(portfel_pechat(s, d, rf, god))["sharpe"])
