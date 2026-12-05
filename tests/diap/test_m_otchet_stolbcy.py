"""M6b, п. 5: таблицы устойчивости (M7) в отчёте — словами владельца: ни названий столбцов латиницей, ни внутренних имён параметров."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/diap"))
import m_otchet as M  # noqa: E402
import m_otchet_slova as SL  # noqa: E402
import m_otchet_stolbcy as ST  # noqa: E402
from test_m_otchet_pomoshch import postroit, razdel, zapisat  # noqa: E402

ZAG = ["rol", "strategiya", "krug", "nomer", "hash", "tip", "stupen", "parametr", "napravlenie", "sharpe_ew", "zerno"]
STR = {"rol": "luchshij_po_mere", "strategiya": "S5", "krug": "2", "nomer": "209", "hash": "cf20ae996b91c5f2", "tip": "sdvig",
       "stupen": "ex", "parametr": "ex.min_hold", "napravlenie": "+1", "sharpe_ew": "0.022103", "zerno": "20261205"}


def test_tablica_ustojchivosti_slovami_bez_heshha_i_zerna(tmp_path):
    diap = postroit(tmp_path)
    zapisat(diap / "tables" / "m_ustojch_sdvig.csv", ZAG, [STR])
    # полные таблицы устойчивости (без обрезки) — в приложении (M8b); сдвиг написан словами владельца: «+1 шаг сетки»
    t9 = M.sobrat_prilozhenie(diap).split("### Устойчивость: сдвиг параметров")[1].split("###")[0]
    assert "| Какой вариант | Стратегия | Круг | № | Строка | Слой | Параметр | Сдвиг | Шарп |" in t9
    assert "| лучший по мере | S5 | 2 | 209 | сдвиг на один шаг | слой исполнения | минимальное удержание, дней | +1 шаг сетки | 0,022 |" in t9
    assert not re.search(r"min_hold|luchshij|sharpe_ew|cf20ae|20261205|hash|zerno", t9)


def test_neizvestnyj_stolbec_ne_pryachetsya_a_preduprezhdaet(tmp_path):
    SL.PREDUPREZHDENIYA.clear()
    diap = postroit(tmp_path)
    zapisat(diap / "tables" / "m_ustojch_sdvig.csv", ZAG + ["novyj_stolbec"], [{**STR, "novyj_stolbec": "7"}])
    t9 = M.sobrat_prilozhenie(diap)
    assert "| novyj_stolbec |" in t9.replace(" Шарп |", "") or "novyj_stolbec" in t9
    assert "`novyj_stolbec`" in SL.PREDUPREZHDENIYA
    assert ST.znachenie("parametr", "sig.novyj") == "sig.novyj"  # неизвестное значение остаётся как есть
