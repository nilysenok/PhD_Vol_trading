"""HARJ-ITOG2, блок 11, Т6: `--check` пакета версии не зависит от формы пути (К8). Прежние тесты (027964b2c) звали `check` с абсолютным каталогом; К8 вернул независимость: путь в README и `VERSIYA.json` — не абсолютный.
Абсолютный и относительный каталоги рядов и выхода, любое сочетание, — код 0 «check: ок»; запуск из другого каталога с абсолютными путями — тоже; в пакете нет абсолютного пути; мутант — лишний байт — даёт код 1."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from models_v2.gl3v.harj_itog2 import i2_b11 as B, i2_spec as S, i2_versiya as VR

CASES = [(B.OLD, "data/regen/gl3v/HARJ/SRAVN_K11", "docs/plany/harj/SRAVN_K11"), (B.SECOND, "data/regen/gl3v/HARJ/CENTR/KANDIDAT2", "docs/plany/harj/KANDIDAT2")]
pytestmark = pytest.mark.skipif(not all((S.ROOT / o / "VERSIYA.json").exists() for _, _, o in CASES), reason="пакеты версий не собраны")


@pytest.mark.parametrize("vid,rows,out", CASES, ids=["K11", "second"])
def test_check_does_not_depend_on_path_form(vid, rows, out, capsys, monkeypatch):
    pk = S.ROOT / out
    for r in (S.ROOT / rows, Path(rows)):
        for o in (pk, Path(out)):
            monkeypatch.chdir(S.ROOT)
            assert VR.check(vid, r, o) == 0 and "check: ок" in capsys.readouterr().out, (vid, r, o)
    monkeypatch.chdir(S.ROOT / "docs")
    assert VR.check(vid, S.ROOT / rows, pk) == 0 and "check: ок" in capsys.readouterr().out  # абсолютные пути из другого каталога
    text = (pk / "ryady" / "README.md").read_text(encoding="utf-8") + (pk / "VERSIYA.json").read_text(encoding="utf-8")
    assert str(S.ROOT) not in text  # абсолютного пути в пакете нет


def test_check_with_absolute_path_catches_tamper(tmp_path, capsys, monkeypatch):
    """Мутант: один лишний байт в таблице копии пакета K11.Jl15 — код 1 и при абсолютном пути (независимость от формы пути не прячет расхождение)."""
    monkeypatch.chdir(S.ROOT)
    shutil.copytree(S.ROOT / CASES[0][2], tmp_path / "pk")
    p = tmp_path / "pk" / "PERIOD_CHISLA.csv"
    p.write_bytes(p.read_bytes() + b" ")
    assert VR.check(B.OLD, S.ROOT / CASES[0][1], tmp_path / "pk") == 1 and "PERIOD_CHISLA.csv" in capsys.readouterr().out
