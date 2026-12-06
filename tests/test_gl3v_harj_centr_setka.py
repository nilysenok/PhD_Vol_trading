"""HARJ-CENTR, гейт G4: развёртка сетки `--krug N --kletki` — детерминированно, без счёта. Пример (`tmp/harj_centr_k/SETKA_primer.json`): плоскость S — 2 степени × 7 наборов лагов (подмножества {1, 2, 5} размера 0…2) = 14, плоскость W —
1 степень × 1 набор × 2 окна × 2 k_up = 4, одна клетка общая → 17. Настоящая `K12/SETKA.json` (если лежит) — 244 клетки (210 + 35 − 1). Формат id и поля; повтор клетки между плоскостями — одна; отказы на неверной сетке."""
from __future__ import annotations

import json
import shutil

from models_v2.gl3v.harj_centr import ct_komanda as KM, ct_setka as ST, ct_spec as S
from tests.test_gl3v_harj_centr_kit import cell, must_raise

PRIMER = S.ROOT / "tmp/harj_centr_k/SETKA_primer.json"
REAL = S.ROOT / "docs/plany/harj/CENTR/K12/SETKA.json"


def test_primer_expands_to_17_cells_via_command(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "DOCS", tmp_path)
    (tmp_path / "K12").mkdir()
    shutil.copy(PRIMER, tmp_path / "K12" / "SETKA.json")
    assert KM.main(["--krug", "12", "--kletki"]) == 0
    first = (tmp_path / "K12" / "KLETKI.csv").read_text(encoding="utf-8")
    assert first.count("\n") == 18  # шапка + 17 клеток
    assert KM.main(["--krug", "12", "--kletki"]) == 0 and (tmp_path / "K12" / "KLETKI.csv").read_text(encoding="utf-8") == first  # детерминированно


def test_primer_cells_ids_and_order():
    cells = ST.expand(json.loads(PRIMER.read_text(encoding="utf-8")))
    ids = [c.id for c in cells]
    assert len(cells) == 17 and len(set(ids)) == 17 and ids[0] == "K12.L6000.J0.W66.U100" and "K12.L6250.J1-5.W66.U100" in ids
    assert S.key_of_id("K12.L6250.J1-5.W66.U100") == S.BASE_KEY and S.key_of_id("K12.L6250.J1-5.W66.U100") in {c.key for c in cells}
    assert [c.lagi for c in cells[:7]] == [(), (1,), (2,), (5,), (1, 2), (1, 5), (2, 5)]


def test_real_k12_has_244_cells():
    assert REAL.exists()
    cells = ST.expand(json.loads(REAL.read_text(encoding="utf-8")))
    assert len(cells) == 244 and sum(c.k_up == 1.0 and c.okno_mes == 66 for c in cells) == 210  # плоскость S (210); из плоскости W при k_up = 1 и окне 66 в круг добавляется только общая с S клетка — сама K11.Jl15
    assert len([c for c in cells if c.okno_mes != 66 or c.k_up != 1.0]) == 34 and S.BASE_KEY in {c.key for c in cells}
    csv = (REAL.parent / "KLETKI.csv")
    if csv.exists():
        assert csv.read_text(encoding="utf-8") == S.kletki_text(cells)


def test_subsets_count_and_validation():
    assert len(ST.subsets((1, 2, 3, 5, 10, 22), 3)) == 42 and ST.subsets((1, 2), 0) == [()]
    base = {"imya": "S", "forma": [0.5], "okno_mes": [66], "k_up": [1.0]}
    for bad in ({**base, "lagi_iz": [1, 23], "lagi_max": 1}, {**base, "lagi": [[1]], "lagi_iz": [1], "lagi_max": 1}, {**base, "lagi": [[1]], "лишнее": 1}, {**base, "lagi": [[1]], "forma": [1.5]}, {**base, "lagi": [[1]], "k_up": [0]},
                {**base, "lagi": [[1]], "okno_mes": [0]}, {**base, "lagi": [[1]], "forma": [0.62501]}, {"imya": "S", "forma": [0.5], "lagi": [[1]]}):
        must_raise(SystemExit, ST.expand, {"krug": 12, "ploskosti": [bad]})


def test_cell_without_jt_model_is_not_allowed_and_empty_lags_means_only_jt():
    c = cell(0.5, ())
    assert c.jcols == ("jump",) and c.param == 5  # J_t есть всегда
    must_raise(SystemExit, ST.expand, {"krug": 12, "ploskosti": []})


def test_kletki_refused_after_registration(tmp_path, monkeypatch):
    from models_v2.gl3v.harj_centr import ct_reestr as RE
    monkeypatch.setattr(S, "DOCS", tmp_path)
    (tmp_path / "K12").mkdir()
    shutil.copy(PRIMER, tmp_path / "K12" / "SETKA.json")
    ST.cmd_kletki(12)
    (tmp_path / "K12" / "KARTOCHKA.md").write_text("к", encoding="utf-8")
    RE.register(12, S.read_cells(12), "c", "k")
    setka = json.loads((tmp_path / "K12" / "SETKA.json").read_text(encoding="utf-8"))
    setka["ploskosti"][0]["forma"] = [0.6]
    (tmp_path / "K12" / "SETKA.json").write_text(json.dumps(setka), encoding="utf-8")
    must_raise(SystemExit, ST.cmd_kletki, 12)  # после регистрации KLETKI.csv не переписывается
