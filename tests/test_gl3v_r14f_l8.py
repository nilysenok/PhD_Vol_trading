"""L8 (142), решение (а): простой версии HAR-J на h22 нет — на графике слайда 7 и в BLOCKS строка «HAR-J (простая)» на h22 прочерк, числа точной под этой подписью нет.

Исполнение мутантов — monkeypatch (восстанавливается); живые манифесты и таблицы только читаются.
"""
import re

import pytest

from models_v2.gl3v.pres import build, s_res
from models_v2.gl3v.pres.src import BuildError, Src
from models_v2.gl3v.tab3 import blocks, calc, snap as S, spec

DASH = "—"
OT = spec.TAB


def _cells(line: str) -> list:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _chart_rows(text: str) -> tuple:
    exact = next(_cells(ln) for ln in text.splitlines() if ln.startswith("| HAR-J (точная) |"))
    simple = [_cells(ln) for ln in text.splitlines() if ln.startswith(f"| {s_res.SIMPLE} |")]
    return exact, simple


def test_slide7_chart_simple_row_dash_on_h22_number_on_h1_h5():
    text = build.render_all(Src())["SLAJD_7.md"]
    exact, simple = _chart_rows(text)
    assert len(simple) == 1
    s = simple[0]
    assert s[1] == s[3] == s[5] == DASH  # «было» простой нет нигде; h22 «было» — прочерк
    assert s[2] != DASH and s[4] != DASH and s[6] == DASH  # итог h1, h5 — число; h22 — прочерк
    assert exact[6] != DASH and exact[6] not in s  # число точной на h22 есть в строке HAR-J и не стоит под подписью простой
    assert s[2] != exact[2] and s[4] != exact[4]  # на h1 и h5 числа простой и точной разные


def _mutant_slide7(monkeypatch, edit):
    """Подмена выхода слайда 7: `edit(text)` -> text; остальные слайды нетронуты."""
    real = build.SLIDES

    def wrap(fn):
        class _S:
            def render(self):
                return edit(fn(Src()).render())
        return lambda src: _S()

    monkeypatch.setattr(build, "SLIDES", tuple((n, wrap(f) if n == 7 else f) for n, f in real))


def test_mutant_slide7_exact_value_under_simple_label_on_h22_is_caught(monkeypatch):
    def edit(text):
        exact, _ = _chart_rows(text)
        out = []
        for ln in text.splitlines():
            if ln.startswith(f"| {s_res.SIMPLE} |"):
                c = _cells(ln)
                c[6] = exact[6]  # значение точной под подписью простой на h22
                ln = "| " + " | ".join(c) + " |"
            out.append(ln)
        return "\n".join(out) + "\n"

    _mutant_slide7(monkeypatch, edit)
    with pytest.raises(BuildError, match=r"слайд 7: \(142\): строка «HAR-J \(простая\)» — число на h1 и h5, прочерк на h22"):
        build.render_all(Src())


def test_mutant_slide7_simple_row_dash_on_h1_is_caught(monkeypatch):
    """Обратный мутант: простая потеряна на h1 графика (прочерк вместо числа) — сборка отказывает."""
    monkeypatch.setattr(s_res, "SIMPLE_H", (5,))
    with pytest.raises(BuildError, match=r"слайд 7: \(142\)"):
        build.render_all(Src())


def _blocks_text() -> str:
    return (OT / f"{spec.OUT_PREFIX}BLOCKS.md").read_text(encoding="utf-8")


def test_blocks_simple_rows_dash_on_h22_and_no_exact_number():
    lines = _blocks_text().splitlines()
    simple_idx = [i for i, ln in enumerate(lines) if ln.startswith(f"| {spec.HJR} |") and len(_cells(ln)) == 4]
    assert len(simple_idx) == 5  # В2, В3, В4, В5, В6: h1, h5, h22
    for i in simple_idx:
        s = _cells(lines[i])
        ex = next(_cells(lines[j]) for j in range(i - 1, i - 3, -1) if lines[j].startswith("| HAR-J |"))
        assert s[1] != DASH and s[2] != DASH and s[3] == DASH  # h22 — прочерк
        assert ex[3] != DASH and ex[3] not in s  # число точной на h22 есть в основной строке и не под подписью простой


def test_blocks_by_year_has_no_simple_column_on_h22():
    text = _blocks_text()
    heads = re.findall(r"^\| год \|.*$", text, flags=re.M)
    with_simple = [h for h in heads if spec.HJR in h]
    assert len(heads) == 3 and len(with_simple) == 2  # В7: h1, h5 с колонкой простой; h22 без


def test_tab38_simple_rows_exist_only_for_h1_h5():
    t = (OT / f"{spec.OUT_PREFIX}3.8.md").read_text(encoding="utf-8")
    rows = [ln for ln in t.splitlines() if ln.startswith(("| QLIKE HAR-J (простая)", "| RMSE (×10⁴) HAR-J (простая)", "| MAE (×10⁴) HAR-J (простая)"))]
    assert len(rows) == 6 and not any("h = 22" in ln for ln in rows)  # на h22 строк простой нет вовсе
    wide = [_cells(ln) for ln in t.splitlines() if ln.startswith("| HAR-J (простая) |")]
    assert wide and all(c[-1] == DASH for c in wide)  # таблицы по горизонтам: h22 — прочерк


@pytest.fixture(scope="module")
def res():
    return calc.all_h(S.build())


def _simple_layout_problems(text: str, res: dict) -> list:
    """Оракул, независимый от `blocks.has_simple`: простая есть там, где ряды рекомендованной и точной разные (series_id манифеста), прочерк — где ряд один."""
    want = [res[h]["hjx"]["meta"]["series_id"] != res[h]["meta"]["HAR-J"]["series_id"] for h in spec.HS]
    assert want == [True, True, False]
    rows = [_cells(ln) for ln in text.splitlines() if ln.startswith(f"| {spec.HJR} |") and len(_cells(ln)) == 4]
    assert len(rows) == 5
    return [r for r in rows if [c != DASH for c in r[1:]] != want]


def _blocks_of(res) -> str:
    return "\n".join(blocks.v_blocks(res) + blocks.e_blocks(res)) + "\n"


def test_blocks_honest_rebuild_matches_independent_oracle(res):
    assert _simple_layout_problems(_blocks_of(res), res) == []
    assert blocks.harj_problems(_blocks_of(res), res) == []


def test_blocks_written_file_matches_independent_oracle(res):
    assert _simple_layout_problems(_blocks_text(), res) == []


def test_mutant_blocks_exact_value_under_simple_label_is_caught(monkeypatch, res):
    """Мутант: `has_simple` всегда истина — на h22 под подписью простой значение точной (ряд один). `blocks.harj_problems` опирается на ту же `has_simple` и мутанта не видит (самосогласован); ловит независимый оракул."""
    monkeypatch.setattr(blocks, "has_simple", lambda r, h: True)
    assert len(_simple_layout_problems(_blocks_of(res), res)) == 5


def test_mutant_blocks_dash_on_h1_where_simple_exists_is_caught(monkeypatch, res):
    monkeypatch.setattr(blocks, "has_simple", lambda r, h: False)
    assert len(_simple_layout_problems(_blocks_of(res), res)) == 5
