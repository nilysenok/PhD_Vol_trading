"""Р5-FIXV2/R6, толкования (101), (107): основание HAR-J h1/h5 называет версию со скачками и HAR-RV как контроль; h22 — без пометки;
роли HAR-J в живом FIX содержат скачки, архив промежуточного выпуска хранит прежние роли (HAR-RV) без изменений."""
import copy
import json
from pathlib import Path

import pytest

from models_v2.gl3v.cov import cells as C, status as S, src
from models_v2.gl3v.t1s4 import s4_spec as SP

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "docs/otchety/gl3v/FIX"
ARH = "5f5e6188"  # промежуточный выпуск: роли HAR-J на HAR-RV
OLD_ROLES = {1: {"T1-FULL-FINAL": ["exact"], "T1S2.R1": ["simplest", "recommended"]},
             5: {"T1-FULL-FINAL": ["exact"], "T1-U5-K6x0": ["simplest", "recommended"]}}


def _rows():
    return {(r["модель"], int(r["h"])): r for r in S.rows(C.build(), src.ROOT)}


def _basis_ok(text: str) -> bool:
    return "со скачками" in text and "HAR-RV" in text and "контроль" in text and "(101)" in text


def _harj_roles(m: dict) -> dict:
    return {v["series_id"]: v["r4"]["roles"] for v in m["versions"] if v["model"] == "HAR-J" and v["r4"]["roles"]}


def _live(h): return json.loads((FIX / f"FIX_h{h}.json").read_text(encoding="utf-8"))
def _arch(h): return json.loads((FIX / "arhiv" / f"FIX_h{h}_{ARH}.json").read_text(encoding="utf-8"))


def test_har_j_h1_h5_basis_names_jump_version_and_har_rv_control_h22_not():
    rs = _rows()
    assert _basis_ok(rs[("HAR-J", 1)]["основание"]) and _basis_ok(rs[("HAR-J", 5)]["основание"])
    assert "HAR-RV" not in rs[("HAR-J", 22)]["основание"]
    assert all("HAR-RV — контроль" not in r["основание"] for k, r in rs.items() if k[0] != "HAR-J")


def test_mutant_basis_without_control_word_is_caught():
    text = _rows()[("HAR-J", 1)]["основание"]
    assert _basis_ok(text)
    assert not _basis_ok(text.replace("контроль", "замена"))
    assert not _basis_ok(text.replace("со скачками", "без скачков"))


def test_live_fix_harj_roles_have_jumps_and_archive_keeps_previous_roles():
    for h in (1, 5):
        assert SP.roles_without_jump({h: _live(h)}) == []
        assert _harj_roles(_arch(h)) == OLD_ROLES[h]  # архив не переписан
        assert set(_harj_roles(_live(h))) != set(OLD_ROLES[h])  # живые роли вынесены на версии со скачками
        assert SP.roles_without_jump({h: _arch(h)})  # прежние роли без скачков ловятся
    # h22: R12 — роли HAR-J держит UPR8.HJ22.N1 (скачок — доля скачка в её листе `upr8.lad.merged`); `s4_spec` версии UPR8 не знает — дефект кода, xfail strict в test_gl3v_t1s4_roles.py
    from models_v2.gl3v.upr8 import lad

    bad = SP.roles_without_jump({22: _live(22)})
    own = [v["series_id"] for v in _live(22)["versions"] if v["model"] == "HAR-J" and v["r4"]["roles"] and v["series_id"].startswith("UPR8.HJ22.")]
    assert [b[1] for b in bad] == own  # нарушения — только версии UPR8; прежней проверкой остальные роли чисты
    assert all(lad.merged("HJ22", [s.rsplit(".", 1)[1]]).jump is True for s in own)


def test_mutant_archive_rewritten_to_new_roles_is_caught():
    for h in (1, 5):
        mut = copy.deepcopy(_arch(h))
        new = _harj_roles(_live(h))
        for v in mut["versions"]:
            if v["model"] == "HAR-J":
                v["r4"]["roles"] = new.get(v["series_id"], [])
        assert _harj_roles(mut) != OLD_ROLES[h]  # проверка архива такую подмену заметит
