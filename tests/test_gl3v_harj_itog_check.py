"""HARJ-ITOG: `--check` ничего не пишет и проходит; контроль воспроизведения общего ряда до 1e-9; неизвестный флаг — отказ."""
from __future__ import annotations

import pytest

from models_v2.gl3v.harj_itog import it_komanda as K, it_spec as S, it_vyhody as V

pytestmark = pytest.mark.skipif(not (S.DOCS / "ITOG.md").exists(), reason="итог ещё не собран (`--out`)")


def snapshot() -> dict:
    return {str(p): (p.stat().st_mtime_ns, p.stat().st_size) for p in sorted(S.DOCS.rglob("*")) if p.is_file()} | {str(S.ROOT / "docs/otchety/gl3v/REESTR.csv"): (lambda s: (s.st_mtime_ns, s.st_size))((S.ROOT / "docs/otchety/gl3v/REESTR.csv").stat())}


def test_check_passes_and_writes_nothing(capsys):
    before = snapshot()
    assert K.main(["--check"]) == 0
    assert "check: ок" in capsys.readouterr().out
    assert snapshot() == before


def test_unknown_flag_refused(capsys):
    assert K.main(["--freeze"]) == 2 and K.main([]) == 2
    assert not V._bad_control(V.build())  # noqa: SLF001 — контроль 1e-9 по шести рядам
