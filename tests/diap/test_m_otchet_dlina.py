"""M9f: длина основного отчёта не зависит от числа кругов и вариантов (предел 350 строк, лист M8b).

Синтетика: 8 кругов по 30 вариантов на стратегию. Основной отчёт — сводка кругов и пять лучших по мере вариантов каждой
стратегии последнего круга; все варианты всех кругов — в приложении (П3). Тест падал на прежнем сборщике (строки по группам
и абзац на каждый круг: рост числа строк с числом кругов).
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/diap"))
import m_otchet as M  # noqa: E402
from test_m_otchet_pomoshch import ZAGOLOVOK, postroit, razdel, stroka, zapisat_krug  # noqa: E402

KRUGOV, VARIANTOV = 8, 30
SHAPKA = ZAGOLOVOK + ["pustoj", "sharpe_ew_2018_2021", "vhodov_vsego_2018_2021"]
ZNACH = {"S5": [0.2, 2.0, 1.0, 1.0, -2.0, 50.0], "S6": [1.5, 4.0, 3.0, 2.0, -5.0, 60.0]}


def _krug(k):
    """Круг k ≥ 2: по VARIANTOV вариантов на стратегию; Шарп (а с ним и мера) растёт с номером варианта."""
    rows = []
    for s in ("S5", "S6"):
        for i in range(1, VARIANTOV + 1):
            z = list(ZNACH[s])
            z[0] = round(z[0] - 0.01 * i - 0.001 * k, 4)
            rows.append(stroka(k, k * 100 + i, s, z, vhodov=50, gruppa=f"г{k}", otlichie=f"о{k}_{i}", pustoj="нет",
                               sharpe_ew_2018_2021="", vhodov_vsego_2018_2021=""))
    return rows


def _postroit_8_krugov(tmp_path):
    diap = postroit(tmp_path)
    for k in range(2, KRUGOV + 1):
        zapisat_krug(diap, k, _krug(k), SHAPKA, reestr=False)
    from test_m_otchet_pomoshch import perezapisat_reestr
    perezapisat_reestr(diap)
    return diap


def test_osnovnoj_otchet_8_krugov_po_30_variantov_v_predele_a_varianty_v_prilozhenii(tmp_path):
    diap = _postroit_8_krugov(tmp_path)
    teksty = M.sobrat_vse(diap)
    osn, pril = teksty["osnovnoj"], teksty["prilozhenie"]
    assert len(osn.splitlines()) <= 350, len(osn.splitlines())
    bez = len(M.sobrat(postroit(tmp_path / "odin")).splitlines())
    assert len(osn.splitlines()) - bez <= 40  # рост — только строки сводки и две таблицы по пять вариантов, не по числу кругов
    # в основном: строка на круг (8 + круг 1) и ровно по пять вариантов каждой стратегии последнего круга
    t4 = razdel(osn, 4)
    assert len(re.findall(r"^\| [1-8] \| \d+ \(\d+ \+ \d+\) ", t4, re.M)) == KRUGOV
    luch = re.findall(r"^\| (S[56]) \| 8 \| (\d+) \|", t4, re.M)
    assert [s for s, _ in luch].count("S5") == 5 and [s for s, _ in luch].count("S6") == 5
    assert all(int(n) // 100 == 8 for _, n in luch)
    # в приложении — все варианты всех кругов (30 + 30 на круг; строки таблиц «| № | чем отличается |»)
    for k in range(2, KRUGOV + 1):
        chast = pril.split(f"### Круг {k}")[1].split("### Круг ")[0]
        for i in range(1, VARIANTOV + 1):
            assert chast.count(f"| {k * 100 + i} |") == 2, (k, i)  # S5 и S6
        assert f"| {k}: параметры у каждой бумаги — свои |" in chast
