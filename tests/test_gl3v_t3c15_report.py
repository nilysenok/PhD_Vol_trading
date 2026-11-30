"""T3C15, отчёты C15_DEV / C15_FULL: правило регистрации, MDE из таблицы мощности, число регистраций из реестра, сверка с пересборкой.
Мутации: порог `>=` вместо `>`; верхняя граница вместо середины ожидания; MDE чужого семейства или горизонта; «ступеней нет» при непустом реестре; вердикт «исчерпано» при кандидате выше MDE;
неизвестный флаг; `--check` пишет. Боевой реестр и боевые отчёты тестами не пишутся (№ 222 (г)): пути — во временный каталог; ряды dev только читаются."""
from __future__ import annotations

import json

import pytest

from models_v2.gl3v.t3c15 import razbor as Z, report as R
from tests.gl3v_t3c15_helpers import caught, mutant

C = {"id": "X", "h": 1, "repeat": False, "name": "n", "novel": "v", "ceiling": "c {a:.1f}", "exp_lo": 0.0, "exp_hi": 2.0}


def test_verdict_known_answer_boundary_strict_midpoint_and_repeat():
    assert R.verdict(C, 1.0) == "ниже MDE — не регистрируется", "середина 1,0 = MDE — не выше (строго)"
    assert R.verdict({**C, "exp_hi": 2.2}, 1.0) == "к регистрации"
    assert R.verdict({**C, "exp_lo": -2.0, "exp_hi": 3.0}, 1.0) == "ниже MDE — не регистрируется", "верхняя граница выше MDE, середина — нет"
    assert R.verdict({**C, "repeat": True, "exp_lo": 9, "exp_hi": 9}, 1.0).startswith("повтор")


def test_verdict_mutations_are_caught():
    def chk(mod):
        assert mod.verdict(C, 1.0) == "ниже MDE — не регистрируется"
        assert mod.verdict({**C, "exp_lo": -2.0, "exp_hi": 3.0}, 1.0) == "ниже MDE — не регистрируется"

    ge = mutant("report", ('/ 2.0 > mde else', '/ 2.0 >= mde else'), tag="ge")
    hi = mutant("report", ('(c["exp_lo"] + c["exp_hi"]) / 2.0 > mde', 'c["exp_hi"] > mde'), tag="hi")
    assert not caught(chk, R) and caught(chk, ge) and caught(chk, hi)


def _csv(tmp_path):
    p = tmp_path / "pow.csv"
    rows = ["section,h,family,mde50_pct", "chain,1,lgb,3.0", "chain,1,lgb,1.0", "chain,1,lgb,2.0", "chain,1,xgb,0.1", "chain,22,lgb,0.5", "mde,1,lgb,0.01", "chain,22,lgb,7.0", "chain,22,lgb,9.0"]
    p.write_text("\n".join(rows) + "\n")
    return p


def test_mde_min_reads_chain_of_family_and_horizon_only(tmp_path):
    p = _csv(tmp_path)
    assert R.mde_min(1, p) == (1.0, 2.0) and R.mde_min(22, p) == (0.5, 7.0)

    def chk(mod):
        assert mod.mde_min(1, p) == (1.0, 2.0)

    fam = mutant("report", (' and r["family"] == "lgb"', ''), tag="no_family")
    hh = mutant("report", (' and int(r["h"]) == h', ''), tag="no_h")
    assert caught(chk, fam) and caught(chk, hh)


def test_real_mde_table_has_both_horizons_and_known_minimum():
    assert R.mde_min(1)[0] == pytest.approx(1.04, abs=0.005) and R.mde_min(22)[0] == pytest.approx(4.31, abs=0.005)


@pytest.fixture(scope="module")
def nums():
    return Z.ceilings()


@pytest.fixture()
def tmp_paths(tmp_path, monkeypatch, nums):
    monkeypatch.setattr(R, "PATH", {"dev": tmp_path / "C15_DEV.md", "full": tmp_path / "C15_FULL.md"})
    monkeypatch.setattr(R.razbor, "ceilings", lambda: nums)
    monkeypatch.setattr(R, "own_rows", lambda: [])
    return tmp_path


def test_candidates_placeholders_resolve_and_ids_are_unique(nums):
    cands = json.loads(R.CAND.read_text(encoding="utf-8"))["candidates"]
    assert len({c["id"] for c in cands}) == len(cands) and all(c["exp_lo"] <= c["exp_hi"] for c in cands)
    for c in cands:
        c["ceiling"].format(**nums)  # KeyError — потолок ссылается на число, которого нет в разборе


def test_real_verdict_is_exhausted_and_text_comes_from_series(tmp_paths, nums):
    t = R.build("dev")
    assert "Направление исчерпано" in t and "К регистрации по правилу" not in t
    assert f"{nums['h1_seed_more_pct']:.2f} %" in t and f"{nums['h22_t22_deficit_pct']:.1f} %" in t and f"{nums['h1_common_pct']:.1f} %" in t, "числа — из рядов, не вписаны"
    assert "принятых нет" in R.build("full")


def test_candidate_above_mde_flips_verdict_and_hardcoded_exhausted_is_caught(tmp_paths, monkeypatch, nums):
    spec = json.loads(R.CAND.read_text(encoding="utf-8"))
    spec["candidates"][0].update(exp_lo=5.0, exp_hi=6.0)
    cand = tmp_paths / "cand.json"
    cand.write_text(json.dumps(spec, ensure_ascii=False))

    def chk(mod):
        monkeypatch.setattr(mod, "CAND", cand)
        monkeypatch.setattr(mod.razbor, "ceilings", lambda: nums)
        monkeypatch.setattr(mod, "own_rows", lambda: [])
        t = mod.build("dev")
        assert "К регистрации по правилу карточки: H1-A" in t and "Направление исчерпано" not in t

    mut = mutant("report", ('left = [c["id"] for c in cands if verdict(c, mde_min(c["h"])[0]) == "к регистрации"]', "left = []"), tag="always_exhausted")
    assert not caught(chk, R) and caught(chk, mut)


def test_nonempty_registry_refuses_and_hardcoded_zero_is_caught(tmp_paths, monkeypatch, nums):
    monkeypatch.setattr(R, "own_rows", lambda: [{"id": "T3c15.F1"}])
    with pytest.raises(SystemExit):
        R.build("dev")

    def chk(mod):
        monkeypatch.setattr(mod, "own_rows", lambda: [{"id": "T3c15.F1"}])
        monkeypatch.setattr(mod.razbor, "ceilings", lambda: nums)
        mod.build("dev")

    mut = mutant("report", ("n_reg = len(own_rows())", "n_reg = 0"), tag="zero_rows")
    assert caught(chk, R) and not caught(chk, mut)  # честный путь отказывает (SystemExit), мутант молча пишет «0 строк»


def test_own_rows_counts_only_prefix_rows_of_real_registry():
    assert R.own_rows() == [], "в боевом реестре строк T3c15.* быть не должно: ступени C15 не регистрировались"


def test_unknown_flag_writes_nothing_check_reads_only_and_tamper_is_caught(tmp_paths):
    for a in (["--chek", "dev"], ["--help"], ["--write"], ["--write", "x"]):
        assert R.main(a) == 2
    assert not list(tmp_paths.glob("C15_*.md"))
    assert R.main(["--check", "dev"]) == 1, "нет файла — не совпадение"
    for sc in ("dev", "full"):
        assert R.main(["--write", sc]) == 0 and R.main(["--check", sc]) == 0
        mt = R.PATH[sc].stat().st_mtime_ns
        assert R.main(["--check", sc]) == 0 and R.PATH[sc].stat().st_mtime_ns == mt
        R.PATH[sc].write_text(R.PATH[sc].read_text().replace("0", "1", 1))
        assert R.main(["--check", sc]) == 1, "подменённое число ловится"


def test_committed_reports_match_rebuild():
    assert R.main(["--check", "dev"]) == 0 and R.main(["--check", "full"]) == 0
