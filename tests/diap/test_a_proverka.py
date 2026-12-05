"""A: одна команда на всю цепочку (a_proverka.py) — порядок шагов, итог, код возврата, лимит времени на шаг, отсутствие шага = НЕ OK,
сверка таблиц l6 и l7 между собой. Тесты с заглушкой не запускают реальные шаги; зависший шаг проверен настоящим процессом."""
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/diap"))
import a_proverka as AP  # noqa: E402

ODIN = [sys.executable, "-c", "pass"]


def _imena():
    return [n for n, _ in AP.shagi()]


def _koren(tmp_path, bez=()):
    """Корень с файлами всех шагов (пустые), кроме перечисленных в `bez`."""
    for _, cmd in AP.shagi():
        for x in cmd:
            if (x.endswith(".py") and not Path(x).is_absolute() and x not in bez) or x == "tests/diap":
                p = tmp_path / x
                p.parent.mkdir(parents=True, exist_ok=True)
                p.mkdir(exist_ok=True) if x == "tests/diap" else p.write_text("")
    return tmp_path


def test_proverka_poryadok_shagov_l7_l6_sverka_l9_pytest():
    n = _imena()
    assert n[:4] == ["l7 --bez-rascheta --sverka", "l7 --bez-rascheta --check", "l7 --bez-rascheta --proverka-svoda", "l6 --check"]
    # M6a: было 7 шагов (… l9 --check, pytest) → стало 8: перед pytest добавлен «m_proverka --bez-pytest» (цепочка честного отбора)
    assert n[4] == "сверка таблиц l6 и l7" and n[5] == "l9 --check" and n[6] == "m_proverka --bez-pytest"
    # M9a, замечание 3: после m_proverka — m_otchet --check и m_ustojch --check (секунды): подмена числа в отчёте и в таблицах
    # устойчивости ловится быстрой проверкой, а не только полной; шагов стало 10
    assert n[7:9] == ["m_otchet --check", "m_ustojch --check"]
    assert n[-1].startswith("pytest tests/diap") and len(n) == 10
    cmd = dict(AP.shagi())["pytest tests/diap -k 'not integr'"]
    assert "not integr" in cmd and "no:cacheprovider" in cmd  # без интеграционного теста L3 и без записи кэша


class _Zapusk:
    """Заглушка subprocess.run: коды по названию команды; помнит, что вызвано и с каким timeout."""
    def __init__(self, kody):
        self.kody, self.vyzvano, self.timeouts = kody, [], []

    def __call__(self, cmd, **kw):
        self.vyzvano.append(cmd)
        self.timeouts.append(kw.get("timeout"))
        kod = next((k for s, k in self.kody.items() if any(s in str(x) for x in cmd)), 0)
        return subprocess.CompletedProcess(cmd, kod, stdout="вывод шага\n", stderr="")


def test_proverka_vse_ok_kod_0_i_itog_OK(tmp_path, capsys):
    z = _Zapusk({})
    assert AP.zapustit(AP.shagi(), root=_koren(tmp_path), run=z) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[-1] == "OK" and sum(s.startswith("OK:") for s in out) == 10 and len(z.vyzvano) == 10  # было 8 → стало 10 (M9a)
    assert z.timeouts == [AP.LIMIT_S] * 10  # у каждого шага есть лимит времени


def test_proverka_odin_shag_ne_ok_kod_1_shagi_ne_obryvayutsya(tmp_path, capsys):
    z = _Zapusk({"l6_a_tablicy.py": 1})
    assert AP.zapustit(AP.shagi(), root=_koren(tmp_path), run=z) == 1
    out = capsys.readouterr().out
    assert "НЕ OK: l6 --check" in out and out.rstrip().splitlines()[-1] == "НЕ OK: l6 --check"
    assert len(z.vyzvano) == 10 and "вывод шага" in out  # (было 8 → стало 10, M9a) после красного шага идут остальные; вывод красного показан


def test_proverka_otkaz_l7_kod_2_tozhe_ne_ok(tmp_path, capsys):
    assert AP.zapustit(AP.shagi(), root=_koren(tmp_path), run=_Zapusk({"--sverka": 2})) == 1
    assert "НЕ OK: l7 --bez-rascheta --sverka" in capsys.readouterr().out


def test_proverka_net_l9_otchet_ne_propusk_a_ne_ok(tmp_path, capsys):
    """Раньше шаг l9 при отсутствии скрипта молча пропускался и цепочка была зелёной; теперь это красное."""
    z = _Zapusk({})
    assert AP.zapustit(AP.shagi(), root=_koren(tmp_path, bez=("scripts/diap/l9_otchet.py",)), run=z) == 1
    out = capsys.readouterr().out
    assert "НЕ OK: l9 --check (нет файла scripts/diap/l9_otchet.py" in out and out.rstrip().splitlines()[-1] == "НЕ OK: l9 --check"
    assert len(z.vyzvano) == 9  # шаг без файла не запускается, остальные идут (шагов 10, M9a)


@pytest.mark.parametrize("fajl", ["scripts/diap/l7_otbory.py", "scripts/diap/l6_a_tablicy.py", "scripts/diap/a_proverka.py"])
def test_proverka_net_lyubogo_shaga_ne_ok(tmp_path, fajl, capsys):
    assert AP.zapustit(AP.shagi(), root=_koren(tmp_path, bez=(fajl,)), run=_Zapusk({})) == 1
    assert "нет файла " + fajl in capsys.readouterr().out


def test_proverka_net_kataloga_testov_ne_ok(tmp_path, capsys):
    k = _koren(tmp_path)
    (k / "tests/diap").rmdir()
    assert AP.zapustit(AP.shagi(), root=k, run=_Zapusk({})) == 1
    assert "нет файла tests/diap" in capsys.readouterr().out


def test_proverka_zavisshij_shag_ne_ok_po_vremeni_nastoyashchij_process(tmp_path, capsys):
    """Шаг спит 30 с, лимит 0,5 с: НЕ OK «превышено время», код 1, ждали не дольше нескольких секунд; следующий шаг идёт."""
    spisok = [("завис", [sys.executable, "-c", "import time; time.sleep(30)"]), ("быстрый", ODIN)]
    t0 = time.time()
    assert AP.zapustit(spisok, root=tmp_path, limit=0.5) == 1
    out = capsys.readouterr().out
    assert time.time() - t0 < 15
    assert "НЕ OK: завис (превышено время: больше 0.5 с" in out and "OK: быстрый" in out
    assert out.rstrip().splitlines()[-1] == "НЕ OK: завис"


def test_proverka_zavisshij_shag_zaglushka_timeoutexpired(tmp_path, capsys):
    def run(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, kw["timeout"])
    assert AP.zapustit([("шаг", ODIN)], root=tmp_path, run=run, limit=7) == 1
    assert "превышено время: больше 7 с" in capsys.readouterr().out


def test_proverka_ne_pishet_tolko_proverki_bez_zapisyvayushchih_klyuchej():
    """Ни один шаг не вызывается в режиме записи: l7 — только с --sverka/--check/--proverka-svoda, l6 и l9 — только с --check."""
    for imya, cmd in AP.shagi():
        if "l7_otbory.py" in " ".join(cmd):
            assert "--sverka" in cmd or "--check" in cmd or "--proverka-svoda" in cmd
        if "l6_a_tablicy.py" in " ".join(cmd) or "l9_otchet.py" in " ".join(cmd):
            assert "--check" in cmd


# ── сверка таблиц l6 и l7 между собой ─────────────────────────────────────────────────────────────────────
def _tablicy(tmp_path, ew=1.2, pechat=1.3, sdvig=0.0, bez_p2=False):
    """l7_svod (V0 и один V1-двойник с другим числом) и l6_spravochnye/l6_svod с известными числами: S6 = S5 + 0,5."""
    l7, sp, sv = [], [], []
    for per in ("P1", "P2"):
        if bez_p2 and per == "P2":
            continue
        for st, d in (("S5", 0.0), ("S6", 0.5)):
            l7 += [{"variant": "V0", "period": per, "strategiya": st, "sharpe_ew": ew + d + sdvig, "sharpe_pechat": pechat + d},
                   {"variant": "V1", "period": per, "strategiya": st, "sharpe_ew": 9.0, "sharpe_pechat": 9.0}]
            sp.append({"tip": "ravnye_17", "period": per, "strategiya": st, "sharpe_stavka": ew + d})
            sp.append({"tip": "bez_bumagi", "period": per, "strategiya": st, "sharpe_stavka": 9.0})
            sv.append({"pokazatel": "sharpe_skhema_pechati", "period": per, "strategiya": st, "vosproizvedeno": pechat + d})
    for imya, rows in (("l7_svod", l7), ("l6_spravochnye", sp), ("l6_svod", sv)):
        pd.DataFrame(rows).to_csv(tmp_path / f"{imya}.csv", index=False)
    return tmp_path


def test_sverka_tablic_sovpadayut_ok(tmp_path):
    info, bad = AP.sverit_tablicy(_tablicy(tmp_path))
    assert bad == [] and len(info) == 8  # 2 периода × 2 стратегии × (равные веса, схема печати)


def test_sverka_tablic_sdvig_ravnyh_vesov_l7_lovitsya(tmp_path):
    _, bad = AP.sverit_tablicy(_tablicy(tmp_path, sdvig=1e-4))
    assert len(bad) == 4 and all("равные веса" in b for b in bad)
    assert AP.sverit_tablicy(_tablicy(tmp_path, sdvig=5e-7))[1] == []  # в пределах допуска 1e-6


def test_sverka_tablic_net_perioda_ili_stroki_ne_molchit(tmp_path):
    _, bad = AP.sverit_tablicy(_tablicy(tmp_path, bez_p2=True))
    assert len(bad) == 4 and all("P2" in b and "нет строки" in b for b in bad)


def test_sverka_tablic_perepyutannye_strategii_lovyatsya(tmp_path):
    """S5 и S6 в l6_svod поменяны местами: числа разные, значит, расхождение."""
    t = _tablicy(tmp_path)
    sv = pd.read_csv(t / "l6_svod.csv")
    sv["strategiya"] = sv["strategiya"].map({"S5": "S6", "S6": "S5"})
    sv.to_csv(t / "l6_svod.csv", index=False)
    _, bad = AP.sverit_tablicy(t)
    assert len(bad) == 4 and all("схема печати" in b for b in bad)


@pytest.mark.parametrize("tablica,pole,kluch", [
    ("l7_svod", "sharpe_ew", {"variant": "V0"}), ("l7_svod", "sharpe_pechat", {"variant": "V0"}),
    ("l6_spravochnye", "sharpe_stavka", {"tip": "ravnye_17"}), ("l6_svod", "vosproizvedeno", {"pokazatel": "sharpe_skhema_pechati"})])
def test_sverka_tablic_nan_i_pustaya_yachejka_ne_ok(tmp_path, tablica, pole, kluch):
    """NaN (пустая ячейка CSV) в любом сверяемом числе — расхождение, а не молчаливое «сошлось» (сравнение с NaN всегда ложно)."""
    t = _tablicy(tmp_path)
    f = pd.read_csv(t / f"{tablica}.csv")
    m = (f["period"] == "P2") & (f["strategiya"] == "S5")
    for k, v in kluch.items():
        m &= f[k] == v
    assert m.sum() == 1
    f.loc[m, pole] = float("nan")
    f.to_csv(t / f"{tablica}.csv", index=False)
    assert pd.read_csv(t / f"{tablica}.csv").loc[m, pole].isna().all()  # в файле ячейка пуста
    info, bad = AP.sverit_tablicy(t)
    assert len(bad) == 1 and bad[0].startswith("P2 S5") and "nan" in bad[0]


def test_sverka_tablic_nastoyashchie_tablicy_vetki(capsys):
    """Таблицы, записанные в ветке: l7_svod = l6 (то, что запускает шаг 5 цепочки)."""
    assert AP.main(["--sverka-tablic"]) == 0
    assert capsys.readouterr().out.rstrip().splitlines()[-1] == "OK"
