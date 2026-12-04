"""LEST HJ1: выходы (STUPENI.csv, RESHENIE.csv, REZULTAT.md) на синтетических строках с известным ответом; `out.check` пересчитывает решение из CSV и ловит подмену числа, итога и первой строки.
Выходы пишутся во временный каталог (S.REZ, S.OUT подменены), боевые выходы листа не затрагиваются."""
from __future__ import annotations

import pytest

from models_v2.gl3v.lest_hj1 import b2, out, spec as S

THR, GATE, TGT = S.thresholds(), S.gate(), S.target()
META = {"card_sha": "a" * 64, "code_sha": "b" * 64, "inputs_sha": "c" * 64, "reg_before": {"all": 10, "reg": 0, "res": 0, "n_program": 100}, "reg_after": {"all": 34, "reg": 12, "res": 12, "n_program": 112},
        "controls": ["контроль-1", "контроль-2"], "not_done": ["не сделано-1"], "deviations": ["отступление-1"]}


def dev(**kw) -> dict:
    return {"m17": 0.30, "loss_pct": 0.5, "tick_pct": {f"T{i}": 0.5 for i in range(17)}, "year_pct": {2017 + i: 0.5 for i in range(5)}, "crisis_pct": 0.2} | kw


def build(e2_crisis=0.2, e2_full=0.40):
    rows, devs = [], {}
    for s in S.ALL:
        d = dev(m17=0.2847 + 0.001 * s.n)
        if s.name == "E2":
            d = dev(crisis_pct=e2_crisis)
        devs[s.name] = d
        rows.append(b2.make_row(s, d, {"m17": e2_full if s.name == "E2" else 0.3763}, TGT, THR, GATE))
    return rows, devs, b2.decide(rows)


@pytest.fixture()
def tmp_out(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "REZ", tmp_path / "rez")
    monkeypatch.setattr(S, "OUT", tmp_path / "ser")
    S.OUT.mkdir()
    return tmp_path


def test_write_and_check_known_answer_e2_selected(tmp_out):
    rows, devs, dec = build()
    assert dec == {"B2": "E2", "B1": "DJ", "B3": "DJ"}
    out.write_all(rows, devs, dec, META)
    assert out.check() == []
    head = (S.REZ / "REZULTAT.md").read_text(encoding="utf-8").splitlines()[0]
    assert head.startswith("Выбрана по В2: E2 (UPR12.HJ1.E2), М17 full 0.4000") and "запас к цели 16.7 %" in head
    st = (S.REZ / "STUPENI.csv").read_text(encoding="utf-8").splitlines()
    assert st[0].startswith("# разработка") and len(st) == 2 + 13 and st[1].split(",")[:2] == ["n", "name"]
    rs = (S.REZ / "RESHENIE.csv").read_text(encoding="utf-8")
    assert "нет — на выбор не влияет" in rs and rs.count("справочно") == 2
    assert "не сделано-1" in (S.REZ / "REZULTAT.md").read_text(encoding="utf-8")


def test_k1e1_is_selected_when_e2_fails_crisis(tmp_out):
    rows, devs, dec = build(e2_crisis=2.0)
    assert dec["B2"] == "K1E1" and dec["B1"] == "DJ"
    out.write_all(rows, devs, dec, META)
    assert out.check() == [] and (S.REZ / "REZULTAT.md").read_text(encoding="utf-8").splitlines()[0].startswith("Выбрана по В2: K1E1 (T1S5.h1.Z.K1E1)")
    assert "кризис 2020-02…04: +2.00 % > 1.0" in (S.REZ / "REZULTAT.md").read_text(encoding="utf-8")


def test_outputs_are_not_overwritten(tmp_out):
    rows, devs, dec = build()
    out.write_all(rows, devs, dec, META)
    with pytest.raises(SystemExit):
        out.write_all(rows, devs, dec, META)


def _replace_in(path, old, new):
    t = path.read_text(encoding="utf-8")
    assert old in t
    path.write_text(t.replace(old, new, 1), encoding="utf-8")


def test_check_catches_substituted_values(tmp_out):
    rows, devs, dec = build()
    out.write_all(rows, devs, dec, META)
    # 1) подменён итог В2 у E2
    _replace_in(S.REZ / "STUPENI.csv", ",да,да,да,да,да,0.30000000", ",да,да,да,да,да,0.30000000")  # контроль самого замещения: строка существует
    st = (S.REZ / "STUPENI.csv").read_text(encoding="utf-8").splitlines()
    i = next(k for k, ln in enumerate(st) if ln.startswith("12,E2,"))
    cells = st[i].split(",")
    col = out.HEAD.index("b2_pass")
    cells[col] = "нет"
    st[i] = ",".join(cells)
    (S.REZ / "STUPENI.csv").write_text("\n".join(st) + "\n", encoding="utf-8")
    assert any("итог В2" in b for b in out.check()) and any("первая строка" in b or "РЕШЕНИЕ" in b or "RESHENIE" in b or "В2" in b for b in out.check())


def test_check_catches_substituted_gate_value_and_decision_file(tmp_out):
    rows, devs, dec = build()
    out.write_all(rows, devs, dec, META)
    st = (S.REZ / "STUPENI.csv").read_text(encoding="utf-8").splitlines()
    i = next(k for k, ln in enumerate(st) if ln.startswith("12,E2,"))
    cells = st[i].split(",")
    cells[out.HEAD.index("m17_full")] = "0.50000000"  # М17 full подменён, «прошла» осталась «да»
    st[i] = ",".join(cells)
    (S.REZ / "STUPENI.csv").write_text("\n".join(st) + "\n", encoding="utf-8")
    assert any("ворота не пересчитываются" in b for b in out.check())
    _replace_in(S.REZ / "RESHENIE.csv", "нет — на выбор не влияет", "да")
    assert any("пометки влияния" in b for b in out.check())


def test_check_catches_wrong_first_line(tmp_out):
    rows, devs, dec = build()
    out.write_all(rows, devs, dec, META)
    _replace_in(S.REZ / "REZULTAT.md", "Выбрана по В2: E2", "Выбрана по В2: DJ")
    assert any("первая строка" in b for b in out.check())


def test_b2_choice_independent_of_b1_b3_columns():
    """В1 и В3 — только справочные колонки: решение В2 не меняется от того, что В1/В3 указывают другую ступень."""
    rows, _, dec = build()
    assert dec["B1"] != dec["B2"] and dec["B3"] != dec["B2"]
    flipped = [dict(r, gate=False if r["name"] == "DJ" else r["gate"], b3=False) for r in rows]
    assert b2.decide(flipped)["B2"] == dec["B2"] and b2.decide(flipped)["B1"] != dec["B1"]
