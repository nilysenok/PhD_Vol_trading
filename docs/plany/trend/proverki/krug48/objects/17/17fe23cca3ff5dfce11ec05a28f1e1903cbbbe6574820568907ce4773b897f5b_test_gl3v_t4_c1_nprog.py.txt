"""T4-F1: `c1_rep --check` закрытого этапа не зависит от записей реестра других команд (класс № 178 / 212 б).

Воспроизведение: N программы вырос после записи C1_STATS.csv (37290 → 37370), числа D1/p/DM те же.
"""
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4 import c1_final as FIN, c1_rep as R


def _check(capsys) -> int:
    with pytest.raises(SystemExit) as e:
        R.main(["--check"])
    capsys.readouterr()
    return e.value.code


def test_check_ignores_later_registry_growth(monkeypatch, capsys):
    real = reestr.n_program()
    monkeypatch.setattr(FIN, "n_program", lambda: real + 80)
    assert _check(capsys) == 0


def test_check_still_catches_shrunk_n(monkeypatch, capsys):
    """Мутация: N записи оказался больше текущего реестра (подмена) — проверка обязана падать."""
    monkeypatch.setattr(FIN, "n_program", lambda: 37289 - 5)
    assert _check(capsys) == 1


def test_check_catches_substituted_p(tmp_path, monkeypatch, capsys):
    """Мутация: p Холма по 9 подменён в файле — проверка обязана падать."""
    import shutil

    from models_v2.gl3v.t4 import c1_out as O

    for f in O.DOC.glob("C1_*"):
        shutil.copy(f, tmp_path / f.name)
    p = tmp_path / "C1_STATS.csv"
    s = p.read_text(encoding="utf-8").replace("0.03745958587527804", "0.04745958587527804", 1)
    p.write_text(s, encoding="utf-8")
    monkeypatch.setattr(O, "DOC", tmp_path)
    assert _check(capsys) == 1
