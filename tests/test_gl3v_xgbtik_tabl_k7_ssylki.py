"""tabl круга 7: ссылки приложения «файл:строка» к описанию модели ищутся в файле по фрагменту при каждой сборке (не вписаны числами). Проверки: каждая ссылка реального приложения
указывает на строку, где есть названный фрагмент (пересчёт независимым чтением файла); фрагмент неоднозначен или не найден — отказ; вставка строк в файл сдвигает номер.

Мутанты (копия пакета): номер строки на единицу меньше; неоднозначный фрагмент принимается (первое вхождение).
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest
import test_gl3v_xgbtik_helpers as HH
import test_gl3v_xgbtik_tabl_k7_helpers as K
from test_gl3v_xgbtik_tabl_k7_helpers import k7world  # noqa: F401  (фикстура)

from models_v2.gl3v.xgbtik import consts, tabl_refs
from models_v2.gl3v.xgbtik.tabl_refs import Refs, REFS


def test_every_static_reference_resolves_to_one_line_with_its_fragment():
    R = Refs()
    for key, (path, needle, what) in REFS.items():
        lines = (consts.ROOT / path).read_text(encoding="utf-8").splitlines()
        n = int(R(key).strip("[]"))
        file_line = R.items[n - 1][1]
        assert file_line.startswith(path + ":"), key
        assert needle in lines[int(file_line.rsplit(":", 1)[1]) - 1], key
        assert sum(needle in x for x in lines) == 1, key


def test_appendix_of_built_description_points_to_real_lines(k7world):
    t = K.build(k7world)["OPIS.md"]
    app = t.split("## Приложение А")[1].split("## Приложение Б")[0]
    by_what = {(p, w): n for p, n, w in REFS.values()}
    rows = re.findall(r"^\| (\d+) \| (.*?) \| `(.+?):(\d+)` \|$", app, re.M)
    assert len(rows) > len(REFS) // 2
    for _, what, path, line in rows:
        src = (consts.ROOT / path if not Path(path).is_absolute() else Path(path)).read_text(encoding="utf-8").splitlines()
        assert 1 <= int(line) <= len(src)
        if (path, what) in by_what:
            assert by_what[(path, what)] in src[int(line) - 1], (path, what)
        else:  # строки данных (справка, выбранная версия): названа ступень и форма из строки
            assert what.startswith("строка") and src[int(line) - 1].count(";") >= 3, (path, what)


def make_tree(tmp, extra_top=0, dup=False):
    f = tmp / "pkg" / "x.py"
    f.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# заголовок"] * extra_top + ["a = 1", "NEEDLE = 2", "b = 3"] + (["NEEDLE = 4"] if dup else [])
    f.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return Refs(root=tmp, table={"k": ("pkg/x.py", "NEEDLE", "что-то")})


def test_line_follows_the_file_not_a_constant(tmp_path):
    R = make_tree(tmp_path)
    assert R("k") == "[1]" and "`pkg/x.py:2`" in R.appendix()
    R2 = make_tree(tmp_path, extra_top=2)
    R2("k")
    assert "`pkg/x.py:4`" in R2.appendix()


def test_ambiguous_or_missing_fragment_is_refused(tmp_path):
    R = make_tree(tmp_path, dup=True)
    with pytest.raises(ValueError, match="найден в 2 строках"):
        R("k")
    R = make_tree(tmp_path)
    R.table = {"k": ("pkg/x.py", "НЕТ ТАКОГО", "что-то")}
    with pytest.raises(ValueError, match="найден в 0 строках"):
        R("k")


def scen_shift(tmp, m):
    R = m.Refs(root=tmp, table={"k": ("pkg/x.py", "NEEDLE", "что-то")})
    (tmp / "pkg").mkdir(exist_ok=True)
    (tmp / "pkg" / "x.py").write_text("# z\n# z\na = 1\nNEEDLE = 2\n", encoding="utf-8")
    R("k")
    assert "`pkg/x.py:4`" in R.appendix()


def scen_ambiguous(tmp, m):
    (tmp / "pkg").mkdir(exist_ok=True)
    (tmp / "pkg" / "x.py").write_text("NEEDLE = 1\nNEEDLE = 2\n", encoding="utf-8")
    R = m.Refs(root=tmp, table={"k": ("pkg/x.py", "NEEDLE", "что-то")})
    try:
        R("k")
    except ValueError:
        return
    raise AssertionError("неоднозначный фрагмент принят")


MUTANTS = [("return hit[0]", "return hit[0] - 1", scen_shift), ("if len(hit) != 1:", "if len(hit) < 1:", scen_ambiguous)]


@pytest.mark.parametrize("old,new,sc", MUTANTS)
def test_mutants_are_caught(tmp_path, old, new, sc):
    real, mut = tmp_path / "real", tmp_path / "mut"
    real.mkdir()
    mut.mkdir()
    sc(real, tabl_refs)  # на настоящем пакете проходит
    mod = HH.mod(HH.mutant(tmp_path, "tabl_refs.py", old, new), "tabl_refs")
    assert K.killed(sc, mut, mod)
