"""A: одна команда на всю цепочку (a_proverka.py) — порядок шагов, итог, код возврата, отсутствие записи. Тесты не запускают реальные шаги."""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/diap"))
import a_proverka as AP  # noqa: E402


def _imena(root=AP.ROOT):
    return [n for n, _ in AP.shagi(root)]


def test_proverka_poryadok_shagov_l7_l6_l9_pytest():
    n = _imena()
    assert n[0] == "l7 --bez-rascheta --sverka" and n[1] == "l7 --bez-rascheta --check" and n[2] == "l6 --check"
    assert n[-2] == "l9 --check" and n[-1].startswith("pytest tests/diap") and len(n) == 5
    cmd = dict(AP.shagi())["pytest tests/diap -k 'not integr'"]
    assert "not integr" in cmd and "no:cacheprovider" in cmd  # без интеграционного теста L3 и без записи кэша


def test_proverka_bez_l9_shag_l9_propuskaetsya(tmp_path):
    assert "l9 --check" not in _imena(tmp_path) and len(_imena(tmp_path)) == 4  # нет scripts/diap/l9_otchet.py


class _Zapusk:
    """Заглушка subprocess.run: коды по названию команды; помнит, что вызвано."""
    def __init__(self, kody):
        self.kody, self.vyzvano = kody, []

    def __call__(self, cmd, **kw):
        self.vyzvano.append(cmd)
        kod = next((k for s, k in self.kody.items() if any(s in str(x) for x in cmd)), 0)
        return subprocess.CompletedProcess(cmd, kod, stdout="вывод шага\n", stderr="")


def test_proverka_vse_ok_kod_0_i_itog_OK(capsys):
    z = _Zapusk({})
    assert AP.zapustit(AP.shagi(), run=z) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[-1] == "OK" and sum(s.startswith("OK:") for s in out) == 5 and len(z.vyzvano) == 5


def test_proverka_odin_shag_ne_ok_kod_1_shagi_ne_obryvayutsya(capsys):
    z = _Zapusk({"l6_a_tablicy.py": 1})
    assert AP.zapustit(AP.shagi(), run=z) == 1
    out = capsys.readouterr().out
    assert "НЕ OK: l6 --check" in out and out.rstrip().splitlines()[-1] == "НЕ OK: l6 --check"
    assert len(z.vyzvano) == 5 and "вывод шага" in out  # после красного шага идут остальные; вывод красного показан


def test_proverka_otkaz_l7_kod_2_tozhe_ne_ok(capsys):
    assert AP.zapustit(AP.shagi(), run=_Zapusk({"--sverka": 2})) == 1
    assert "НЕ OK: l7 --bez-rascheta --sverka" in capsys.readouterr().out


def test_proverka_ne_pishet_tolko_proverki_bez_zapisyvayushchih_klyuchej():
    """Ни один шаг не вызывается в режиме записи: l7 — только с --sverka/--check, l6 — только с --check, l9 — только с --check."""
    for imya, cmd in AP.shagi():
        if "l7_otbory.py" in " ".join(cmd):
            assert "--sverka" in cmd or "--check" in cmd
        if "l6_a_tablicy.py" in " ".join(cmd) or "l9_otchet.py" in " ".join(cmd):
            assert "--check" in cmd
