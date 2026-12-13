"""UPR11 G2–G4: регистрация до счёта, скачки в каждой ступени (мутант «ступень без скачков регистрируется»), ряды не перезаписываются, имена несут окно, проверка выбора ловит выбор по full.
Тесты не пишут в боевой реестр и каталоги листа: пути подменяются на временные (класс № 226 (а))."""
from __future__ import annotations

import hashlib
import json

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.upr11 import harj, lad, run, series, spec as S

REAL_REG = reestr.REESTR


def sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else ""


@pytest.fixture
def tmp_world(tmp_path, monkeypatch):
    before = sha(REAL_REG)
    monkeypatch.setattr(S, "REGISTRY", tmp_path / "REESTR.csv")
    monkeypatch.setattr(S, "DOCS", tmp_path / "docs")
    monkeypatch.setattr(S, "OUT", tmp_path / "out")
    yield tmp_path
    assert sha(REAL_REG) == before, "тест записал в боевой реестр"


def rows() -> list:
    return [r for r in reestr.read(S.registry()) if r["kind"] == "reg"]


def test_register_cell_writes_all_steps_and_two_combo_places_to_tmp_registry_only(tmp_world):
    ids = lad.register_cell("HJ1")
    assert ids == [S.rid("HJ1", k) for k in list(S.CAND["HJ1"]) + ["C1", "C2"]] and len(rows()) == 6
    assert all(r["h"] == "1" and r["scope"] == "dev" and "карточка" in r["note"] for r in rows())
    lad.register_cell("HJ5")
    assert len(rows()) == 6 + 10 and {r["h"] for r in rows()} == {"1", "5"}


def test_register_twice_refused_by_registry(tmp_world):
    lad.register_cell("HJ1")
    with pytest.raises(reestr.RegistryError):
        lad.register_cell("HJ1")


def test_unregistered_step_is_not_computed(tmp_world):
    with pytest.raises(SystemExit, match="не зарегистрирована"):
        lad._one("HJ1", "R3", ["R3"], [], {})


def jumpless_refused(monkeypatch=None) -> bool:
    """Честный путь: ступень без скачков не регистрируется (до первой записи реестра) и не считается."""
    S.CAND["HJ1"]["ZZ"] = ("W", "мутант: без скачков", {"rv": "d", "jump": False})
    try:
        try:
            lad.register_cell("HJ1")
        except harj.JumpRefused:
            return len(rows()) == 0
        return False
    finally:
        del S.CAND["HJ1"]["ZZ"]


def test_jumpless_step_is_refused_before_any_registry_write(tmp_world):
    assert jumpless_refused()


def test_mutation_register_without_jump_check_is_caught(tmp_world, monkeypatch):
    """Мутант: проверка скачков при регистрации снята — ступень без скачков регистрируется (детектор это видит); вторая линия — `harj.need_jump` в движке — всё равно отказывает при счёте."""
    monkeypatch.setattr(lad, "need_jump_cand", lambda cfg: None)
    assert not jumpless_refused()  # честный детектор возвращает True; на мутанте — False
    from dataclasses import replace
    with pytest.raises(harj.JumpRefused):
        harj.series_of(replace(S.BASE["HJ1"], jump=False), "dev")


def test_mutation_both_lines_removed_is_caught_by_matrix_assert(tmp_world, monkeypatch):
    """Мутант: сняты и проверка при регистрации, и `need_jump` в движке — утверждение о столбце скачка в `forecast` всё равно отказывает."""
    from dataclasses import replace
    monkeypatch.setattr(harj, "need_jump", lambda sp, control=False: None)
    with pytest.raises(AssertionError, match="скачк"):
        harj.series_of(replace(S.BASE["HJ1"], jump=False), "dev")


def fake_decision(cell: str, tried_ids: list, passed_ids: list, steps_full: dict) -> dict:
    steps = [{"id": S.rid(cell, k), "steps": [k], "cx": {"estimates": e}, "m17_dev": m, "verdict": {"passed": S.rid(cell, k) in passed_ids}, "kl": "KL0", "cfg": {"jump": True}, "vs_base": {"loss_pct": 0.0}}
             for k, e, m in (("A", 10, 0.30), ("B", 20, 0.29), ("C", 30, 0.28))]
    return {"steps": steps, "target": 0.5, "choice": {"winner": S.rid(cell, tried_ids[-1]), "tried": [{"id": S.rid(cell, k), "m17_full": 0.4 if k == tried_ids[-1] else 0.9, "ok": k == tried_ids[-1]} for k in tried_ids]}, "full": steps_full,
            "base": {"cx": {}}}


def test_choice_check_accepts_dev_order_and_catches_order_by_full(tmp_world):
    S.DOCS.mkdir(parents=True)
    ids = [S.rid("HJ1", k) for k in "ABC"]
    full = {i: {"m17_cand": 0.4} for i in ids}
    ok = fake_decision("HJ1", ["A", "B"], ids, {i: full[i] for i in ids[:2]})
    lad.dec_path("HJ1").write_text(json.dumps(ok))
    assert [b for b in run.choice_check() if b.startswith("HJ1")] == []
    bad = fake_decision("HJ1", ["C", "B"], ids, {i: full[i] for i in (ids[2], ids[1])})  # порядок по full / по М17 dev, не по оценкам
    lad.dec_path("HJ1").write_text(json.dumps(bad))
    assert any("не по full" in b or "порядок" in b for b in run.choice_check() if b.startswith("HJ1"))
    third = fake_decision("HJ1", ["A", "B"], ids, {ids[0]: full[ids[0]]})  # full у принятой не записан / записан не у тех
    third["choice"]["tried"][0]["ok"] = True  # full посчитан после принятой
    lad.dec_path("HJ1").write_text(json.dumps(third))
    assert any("после принятой" in b for b in run.choice_check() if b.startswith("HJ1"))


def test_series_names_carry_window_and_second_write_is_refused(tmp_world):
    S.DOCS.mkdir(parents=True)
    lad.register_cell("HJ1")
    wid = S.rid("HJ1", "R3")
    dec = {"choice": {"winner": wid, "tried": []}, "steps": [{"id": wid, "steps": ["R3"], "kl": "KL0", "m17_dev": 0.0}], "full": {wid: {"m17_cand": 0.0}}}
    lad.dec_path("HJ1").write_text(json.dumps(dec))
    ps = series.write("HJ1")
    assert [p.split("/")[-1] for p in ps] == [f"{wid}.dev.parquet", f"{wid}.full.parquet"]
    meta = json.loads(S.series_path("HJ1", "R3", "dev").with_suffix(".json").read_text())
    assert meta["files_by_window"] == {"dev": f"{wid}.dev.parquet", "full": f"{wid}.full.parquet"} and meta["cfg"]["k"] == 3 and meta["cfg"]["jump"] is True
    with pytest.raises(SystemExit, match="уже записан"):
        series.write("HJ1")


def test_series_not_written_without_winner(tmp_world):
    S.DOCS.mkdir(parents=True)
    lad.dec_path("HJ5").write_text(json.dumps({"choice": {"winner": None, "tried": []}, "steps": [], "full": {}}))
    with pytest.raises(SystemExit, match="выбранной ступени нет"):
        series.write("HJ5")


def test_run_cell_refuses_second_decision(tmp_world):
    S.DOCS.mkdir(parents=True)
    lad.dec_path("HJ1").write_text("{}")
    with pytest.raises(SystemExit, match="уже записано"):
        lad.run_cell("HJ1")


def test_cli_unknown_flag_refuses_without_write(tmp_world, capsys):
    assert run.main(["--help"]) == 2 and run.main(["--chek"]) == 2 and run.main(["--dev", "HJ22"]) == 2
    assert not S.registry().exists()
