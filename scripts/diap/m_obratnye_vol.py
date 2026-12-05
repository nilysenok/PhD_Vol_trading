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
from a_obshchee import portfel_pechat  # noqa: E402


def test(kesh, itog, rf, s):
    """Шарп схемы печати варианта за 2022–2025 (S5 — обратные волатильности веса; S6 — None)."""
    if s != "S5":
        return None
    tabl = M.tablica_pozicij(kesh, itog, dict(M.STRAT)[s], "variant")
    return float(O.ocenit(tabl, rf, s, O.P1_END)[2]["sharpe_pechat"])


def validaciya(tabl, rf, s):
    """Шарп схемы печати за 2018–2021 по таблице позиций режима validaciya (S5; S6 — None)."""
    if s != "S5":
        return None
    d = tabl[tabl["date"] <= R.KONEC_OCENKI].sort_values(["ticker", "date"]).reset_index(drop=True)
    god = [y for y in R.GODA if (d["date"].dt.year == y).any()]
    return float(Y.metrics(portfel_pechat(s, d, rf, god))["sharpe"])
