"""Р9-R12: код выпуска FIX R12 — простая версия гибрида (`hybrid.simple`, все h) по правилу (134) из абляции T4/ABL; заморозка — только во временный каталог.

Известный ответ правила — синтетическая таблица (наибольшее сокращение атомов; при равенстве наименьшая потеря dev; ворота (131), деградация, строгое сокращение, JOINT, имя).
Мутанты правила подменяют `fix_h_abl.rank` и обязаны ронять известный ответ. Числа блока сверяются с независимым путём — столбцом `m17_full` таблицы `ABL_TABLE.csv`."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from models_v2.gl3v.common import fix_h, fix_h_abl as ABL, fix_h_hyb as HB, fix_h_r4 as R4

ROOT = Path(__file__).resolve().parents[1]
EXPECT = {1: "A_L", 5: "HH_B", 22: "P_F0"}


def _row(h, id_, atoms, loss, atoms_b=10, final=ABL.CANDIDATE, gate="True", degraded="", role="off"):
    return {"h": str(h), "id": id_, "role": role, "atoms": str(atoms), "atoms_b": str(atoms_b), "loss_pct": str(loss), "gate_ok": gate, "degraded": degraded, "final": final,
            "status": "подтверждена по принятому критерию", "status_b": "подтверждена по принятому критерию", "text": "x"}


SYN = [_row(7, "b_small_cut", 9, 0.01), _row(7, "a_big_cut_worse", 6, 0.30), _row(7, "c_big_cut_better", 6, 0.10), _row(7, "d_big_cut_same_loss", 6, 0.10),
       _row(7, "e_gate_fails", 3, -0.50, gate="False"), _row(7, "f_degraded", 3, -0.50, degraded="full"), _row(7, "g_no_cut", 10, -0.50),
       _row(7, "h_necessary", 3, -0.50, final="необходима"), _row(7, "i_joint", 2, -0.50, role="joint"), _row(7, "j_base", 2, -0.50, role="base"),
       _row(7, "k_unstable", 3, -0.50, final="не принято: устойчивость"), _row(8, "other_h", 1, -1.0)]
ORDER = ["c_big_cut_better", "d_big_cut_same_loss", "a_big_cut_worse", "b_small_cut"]


def known_answer(rank=None) -> None:
    got = [r["id"] for r in (rank or ABL.rank)(SYN, 7)]
    assert got == ORDER, got
    assert ABL.select(7, SYN)["id"] == "c_big_cut_better" or rank is not None


def test_rule_known_answer_synthetic():
    known_answer()
    assert ABL.select(9, SYN) is None  # нет кандидатов — None, блок отказывает


def _mut_loss_only(rows, h):
    return sorted((r for r in rows if int(r["h"]) == h and ABL.eligible(r)), key=lambda r: (float(r["loss_pct"]), r["id"]))


def _mut_ascending_cut(rows, h):
    return sorted((r for r in rows if int(r["h"]) == h and ABL.eligible(r)), key=lambda r: (ABL.cut(r), float(r["loss_pct"]), r["id"]))


def _mut_no_gate(rows, h):
    return sorted((r for r in rows if int(r["h"]) == h and r["final"] == ABL.CANDIDATE and int(r["atoms"]) < int(r["atoms_b"]) and r["role"] not in ("base", "joint")),
                  key=lambda r: (-ABL.cut(r), float(r["loss_pct"]), r["id"]))


def _mut_loss_first(rows, h):
    return sorted((r for r in rows if int(r["h"]) == h and ABL.eligible(r)), key=lambda r: (float(r["loss_pct"]), -ABL.cut(r), r["id"]))


@pytest.mark.parametrize("mut", (_mut_loss_only, _mut_ascending_cut, _mut_no_gate, _mut_loss_first), ids=lambda f: f.__name__)
def test_mutation_rule_is_caught_by_known_answer(mut):
    with pytest.raises(AssertionError):
        known_answer(mut)


def test_mutation_non_strict_atoms_is_caught():
    """Кандидат без сокращения атомов (atoms = atoms_b) в выбор не входит (карточка ABL, критерий 4)."""
    assert not ABL.eligible(_row(7, "g", 10, -0.5)) and ABL.eligible(_row(7, "g", 9, -0.5))


@pytest.fixture(scope="module")
def plans():
    return {h: fix_h.plan(h) for h in (1, 5, 22)}


def test_release_is_12():
    """Закрытый R12; с R13 номер выпуска растёт (класс № 224 г): свойство «блок простой версии введён в R12» — RELEASE ≥ 12."""
    assert R4.RELEASE >= 12


@pytest.mark.parametrize("h", (1, 5, 22))
def test_live_rule_picks_the_expected_candidate(h):
    sel = ABL.select(h)
    assert sel["id"] == EXPECT[h]  # если правило выберет другой — это сообщение дирижёру, не правка списка (134)
    assert "НЕ совпадает" not in ABL.describe(h, sel)


@pytest.mark.parametrize("h", (1, 5, 22))
def test_simple_block_every_h(plans, h):
    b = plans[h]["hybrid"]
    s = b["simple"]
    assert s["problems"] == [] and s["id"] == f"T4ABLH{h}.{EXPECT[h]}" and s["role"] == "hybrid_simple" and s["stage"] == EXPECT[h]
    assert s["frame"]["forecast"] == f"lnf_{EXPECT[h]}" and s["frame"]["base"]["col"] == "lnf_BASE" and s["frame"]["file"] == f"data/regen/gl3v/T4/T4ABLH{h}.full_h{h}.parquet"
    assert s["verify"]["status"] in HB.OK and s["selection"]["chosen"] == EXPECT[h] and s["selection"]["matches_expected"] is True
    assert b["id"].startswith("T4C") and b["id"].endswith(".F")  # канал (точная) не менялся: цикл 12 у h1, цикл 9 у h5 и h22


@pytest.mark.parametrize("h", (1, 5, 22))
def test_numbers_equal_independent_abl_table(plans, h):
    t = pd.read_csv(ROOT / "docs/otchety/gl3v/T4/ABL/ABL_TABLE.csv").set_index(["h", "id"])
    s = plans[h]["hybrid"]["simple"]
    assert abs(s["numbers"]["m17_full"] - t.loc[(h, EXPECT[h]), "m17_full"]) < 5e-5
    assert abs(s["numbers"]["m17_full_b0"] - t.loc[(h, "BASE"), "m17_full"]) < 5e-5
    assert abs(s["numbers"]["m17_dev"] - t.loc[(h, EXPECT[h]), "m17_dev"]) < 5e-5


def test_selection_records_rule_table_sha_and_ranking(plans):
    sel = plans[5]["hybrid"]["simple"]["selection"]
    assert sel["rule"] == ABL.RULE and [x["id"] for x in sel["ranked"]] == ["HH_B", "HH_D"] and sel["atoms"] == [10, 6]
    assert sel["gate"]["vacuous"] is True  # h5: база F5s не подтверждена — ворота выполнены формально, печатается


@pytest.mark.parametrize("h", (1, 5, 22))
def test_mutation_no_verdict_refuses(monkeypatch, h):
    monkeypatch.setattr(HB.V, "read_registry", lambda *a, **k: [])
    b = HB.block(h)
    assert any(x.startswith("простая версия:") and "нет вердикта" in x for x in b["problems"]) and fix_h.blockers({"teams": {}, "hybrid": b})


def test_mutation_verdict_not_reproduced_refuses(monkeypatch):
    rows = [(o, "не воспроизведено" if o.startswith("ABL h5 HH_B") else st, raw, w) for o, st, raw, w in HB.V.read_registry()]
    monkeypatch.setattr(HB.V, "read_registry", lambda *a, **k: rows)
    assert any("нет вердикта" in x for x in HB.block(5)["problems"])


def test_mutation_no_candidate_refuses(monkeypatch):
    monkeypatch.setattr(ABL, "read_table", lambda *a, **k: [r for r in SYN if r["h"] == "8"][:0])
    assert any("не нашло кандидата" in x for x in HB.block(5)["problems"])


def test_mutation_series_file_missing_refuses(monkeypatch):
    monkeypatch.setattr(HB, "T4", ROOT / "data/regen/gl3v/T4_net_r12")
    assert any("нет файла" in x for x in HB.block(5)["problems"])


@pytest.fixture(scope="module")
def frozen(tmp_path_factory):
    out = tmp_path_factory.mktemp("fix_r12")
    for h in (1, 5):
        assert fix_h.freeze(h, "HEAD", out) == 0
    return out


def _load(out: Path, h: int) -> dict:
    return json.loads((out / f"FIX_h{h}.json").read_text(encoding="utf-8"))


def _write(h: int, doc: dict, tmp_path: Path) -> Path:
    d = tmp_path / "fx"
    d.mkdir()
    (d / f"FIX_h{h}.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return d


def test_freeze_release_12_simple_at_every_h_and_check_green(frozen):
    """Закрытый R12: номер выпуска — действующий (RELEASE ≥ 12, класс № 224 г); блок простой версии гибрида на каждом h."""
    assert R4.RELEASE >= 12 and _load(frozen, 1)["release"] == R4.RELEASE and _load(frozen, 1)["hybrid"]["simple"]["stage"] == "A_L" and _load(frozen, 5)["hybrid"]["simple"]["stage"] == "HH_B"
    assert fix_h.check(1, frozen) == 0 and fix_h.check(5, frozen) == 0


def test_mutation_simple_series_substituted_is_red(frozen, tmp_path, capsys):
    fz = _load(frozen, 5)
    fz["hybrid"]["simple"]["series"][next(iter(fz["hybrid"]["simple"]["series"]))] = "0" * 64
    assert fix_h.check(5, _write(5, fz, tmp_path)) == 1 and "простая" in capsys.readouterr().out


def test_mutation_simple_number_changed_is_red(frozen, tmp_path, capsys):
    fz = _load(frozen, 5)
    fz["hybrid"]["simple"]["numbers"]["m17_full"] += 0.01
    assert fix_h.check(5, _write(5, fz, tmp_path)) == 1 and "m17_full" in capsys.readouterr().out


def test_mutation_r12_manifest_without_simple_at_h1_is_red(frozen, tmp_path, capsys):
    fz = _load(frozen, 1)
    del fz["hybrid"]["simple"]
    assert fix_h.check(1, _write(1, fz, tmp_path)) == 1 and "hybrid.simple" in capsys.readouterr().out


def test_mutation_selection_table_sha_changed_is_red(frozen, tmp_path, capsys):
    fz = _load(frozen, 5)
    fz["hybrid"]["simple"]["selection"]["table_sha"] = "0" * 64
    assert fix_h.check(5, _write(5, fz, tmp_path)) == 1 and "таблица выбора" in capsys.readouterr().out


def test_r11_manifest_without_simple_at_h1_stays_green(frozen, tmp_path):
    """Закрытый выпуск R11 (release 11): у h1 простой версии нет, блок не требуется; у release 11 при h5 блок требуется."""
    fz = _load(frozen, 1)
    del fz["hybrid"]["simple"]
    fz["release"] = 11
    assert fix_h.check(1, _write(1, fz, tmp_path)) == 0


def test_second_freeze_refused_and_manifest_untouched(frozen):
    before = (frozen / "FIX_h1.json").read_bytes()
    assert fix_h.freeze(1, "HEAD", frozen) == 2 and (frozen / "FIX_h1.json").read_bytes() == before


def test_missing_table_is_empty_not_traceback(tmp_path):
    assert ABL.read_table(tmp_path / "net.csv") == []


@pytest.mark.parametrize("h", (1, 5, 22))
def test_live_manifests_check_green_after_role_change(h, capsys):
    """Манифесты действующего выпуска (R11 до заморозки R12, затем R12) проверяются кодом R12: роли версий могли смениться, ряды и числа — по id и КЛ; красного нет (G9)."""
    assert fix_h.check(h) == 0, capsys.readouterr().out


def test_stat_r11_znach_accepts_release_12_without_new_module(tmp_path):
    """`stat.r11_eval.release_of` читает номер из манифестов: R12 принимается тем же модулем; разные номера — отказ."""
    from models_v2.gl3v.stat import r11_eval as E

    for h in (1, 5, 22):
        (tmp_path / E.P / "FIX").mkdir(parents=True, exist_ok=True)
        (tmp_path / E.P / f"FIX/FIX_h{h}.json").write_text(json.dumps({"release": 12 if h != 22 else 11}), encoding="utf-8")
    with pytest.raises(E.ZnachError):
        E.release_of(tmp_path)
    (tmp_path / E.P / "FIX/FIX_h22.json").write_text(json.dumps({"release": 12}), encoding="utf-8")
    assert E.release_of(tmp_path) == 12
