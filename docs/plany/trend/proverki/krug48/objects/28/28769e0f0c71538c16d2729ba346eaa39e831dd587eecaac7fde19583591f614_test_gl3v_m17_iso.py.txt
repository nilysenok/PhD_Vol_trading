"""М17 (Р1-A): подмены не остаются в процессе (класс № 43/52); код под тестом — оригинал; мутанты вне репозитория."""
from __future__ import annotations

import sys

import gl3v_m17_helpers as H


def test_mutant_registered_then_dropped_and_original_functions_untouched():
    m = H.mutant("m17", ('q.std(ddof=1)', 'q.std(ddof=0)'), tag="iso_probe")
    assert any("__mut_" in k for k in sys.modules)
    H.drop_mutants()
    assert not any("__mut_" in k for k in sys.modules)
    r = H.real("m17")
    assert r is not m and r.robust.__code__.co_filename == str(H.COMMON / "m17.py")
    t = H.real("m17_table")
    assert t.m17 is r and t.m17.robust.__code__.co_filename == str(H.COMMON / "m17.py")


def test_mutants_dir_is_outside_repository_and_original_has_no_mutation_markers():
    assert H.ROOT not in H.MUT_DIR.parents
    for n in ("m17.py", "m17_table.py"):
        src = (H.COMMON / n).read_text(encoding="utf-8")
        assert "ddof=0" not in src and "tol=0.0" not in src and "cmds.get(" not in src
    assert "q.std(ddof=1)" in (H.COMMON / "m17.py").read_text(encoding="utf-8")


def test_no_leftover_mutant_modules_at_start_of_every_test():
    assert not any("__mut_" in k for k in sys.modules)
