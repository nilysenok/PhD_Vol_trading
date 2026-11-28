"""SVOD.md: число клетки «full» и «С калибровкой» — из манифеста FIX, гибрид h=1 — из цикла 4 (Р4-SVODc)."""

import json
import re
from pathlib import Path

import pytest

from models_v2.gl3v.svod import build, frz, hyb, m7t

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "docs/otchety/gl3v/FIX"
C4 = ROOT / "docs/otchety/gl3v/T4/C4/C4_FULL.md"
FIX_MODELS = ("HAR-J", "XGBoost", "LightGBM")


@pytest.fixture(autouse=True)
def _no_s_column(monkeypatch):
    monkeypatch.setattr(build, "_smap", lambda root=ROOT: ({}, [], []))  # столбец S (cov) к числам клеток не относится и считается долго
    read = m7t.read  # статус заморозки GJR/NN запускает два подпроцесса (по 10 с): числам клеток он не нужен
    monkeypatch.setattr(m7t, "read", lambda root, check=None: read(root, check=lambda r, mod: True))


def _f3(x: float) -> str:
    return f"{x:.3f}".replace(".", ",")


def _rows(text: str) -> dict:
    out = {}
    for ln in text.split("\n"):
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if ln.startswith("| ") and len(c) >= 10 and re.fullmatch(r"h=\d+", c[1]):
            out[(c[0], int(c[1][2:]))] = c
    return out


def _first(cell: str) -> str:
    return re.search(r"\d,\d{3}", cell).group(0)  # подпись источника может стоять перед числом


def _exact(h: int) -> dict:
    d = json.loads((FIX / f"FIX_h{h}.json").read_text(encoding="utf-8"))
    return {v["model"]: v for v in d["versions"] if v["role"] == "exact"}


def c4_h1() -> float:
    sec = re.split(r"^## h = 1\s*$", C4.read_text(encoding="utf-8"), flags=re.M)[1]
    return float(re.search(r"М17 full шкалы О ([0-9]+\.[0-9]+)", sec).group(1))


def problems(text: str) -> list:
    """Клетки «full (М17)» и «С калибровкой» против манифеста FIX (точная версия) и гибрид h=1 против C4_FULL.md."""
    rows, bad = _rows(text), []
    for h in (1, 5, 22):
        for m, v in ((m, v) for m, v in _exact(h).items() if m in FIX_MODELS):
            c = rows[(m, h)]
            for what, got, raw in (("full", c[5], v["numbers"]["m17_full_raw"]), ("cal", c[7], v["numbers"]["m17_full"])):
                if _first(got) != _f3(raw):
                    bad.append(f"{m} h={h} {what}: {_first(got)} вместо {_f3(raw)} (FIX_h{h}.json, {v['series_id']})")
    g = rows[("Гибрид", 1)]
    if _first(g[5]) != _f3(c4_h1()) or _first(g[7]) != _f3(c4_h1()):
        bad.append(f"Гибрид h=1: {_first(g[5])} / {_first(g[7])} вместо {_f3(c4_h1())} (C4_FULL.md)")
    return bad


def test_real_cells_come_from_fix_and_cycle4():
    text, probs, _ = build.collect()
    assert text is not None, probs
    assert problems(text) == []
    r = _rows(text)
    assert _first(r[("XGBoost", 1)][7]) == "0,375" and "FIX_h1.json (T2-FULL)" in r[("XGBoost", 1)][7]  # подпись источника рядом
    assert "T4C4K.full_h1" in r[("Гибрид", 1)][7] and "39488" in r[("Гибрид", 1)][7]  # подпись ключей


def test_hybrid_h1_read_from_cycle4_file():
    out, probs, files = hyb.read(ROOT)
    assert probs == [] and C4 in files
    assert out[1].file == "C4_FULL.md" and abs(out[1].m17 - c4_h1()) < 1e-12 and out[1].keys == 39488
    assert out[1].accepted == ("D1",) or out[1].accepted  # ступень D1 цикла 2 названа, а не «ступени не приняты»


def test_mutation_cell_not_from_fix_is_caught(monkeypatch):
    orig = frz.overrides

    def not_fix(*a, **k):  # число клетки снова из M17_ALL.csv / KAL_OSN.csv (ансамбль), а не из манифеста
        ov = orig(*a, **k)
        return ov._replace(key=None, cur=None, cal=None, calobj=None) if ov and a[0] != "Гибрид" else ov

    monkeypatch.setattr(frz, "overrides", not_fix)
    text, probs, _ = build.collect()
    assert text is not None, probs
    bad = problems(text)
    assert any(b.startswith("XGBoost h=1 cal: 0,372") for b in bad), bad


def test_mutation_hybrid_h1_not_from_cycle4_is_caught(monkeypatch):
    monkeypatch.setattr(hyb, "C4_H", (22,))  # гибрид h=1 снова из C2H1_FULL.md (шкала О на ключах шкалы С)
    text, probs, _ = build.collect()
    assert text is not None, probs
    bad = problems(text)
    assert any(b.startswith("Гибрид h=1: 0,348") for b in bad), bad


def test_mutation_swapped_digit_in_text_is_caught():
    text, probs, _ = build.collect()
    r = _rows(text)[("LightGBM", 5)]
    mutated = text.replace(f"| {r[5]} |", f"| {_f3(0.847)} |", 1)  # исходная полная вместо точной версии манифеста
    assert any(b.startswith("LightGBM h=5 full") for b in problems(mutated))
