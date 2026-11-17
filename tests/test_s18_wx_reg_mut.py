"""W9-X, мутанты переразметки `REG.json` (TX-r*) и файлов команды после допуска (TX-f*). Подложенные данные в tmp_path; боевые файлы не правятся."""
from __future__ import annotations

import json
import shutil

import pytest

import test_s18_wx_regver as R
import test_s18_wx_ver as V
from models_v2.s18 import wx_chk as XC

CAUGHT = V.CAUGHT


def test_control_marking_clean():
    R.a_reg_marking()
    R.a_files_since_admit()


@pytest.mark.parametrize("k", list(R.MUT), ids=list(R.MUT))
def test_reg_mutant_caught_by_marking_check(k):
    with pytest.raises(AssertionError):
        R.a_reg_marking(cur=R.mutated(R.MUT[k]))


@pytest.mark.parametrize("k", list(R.MUT), ids=list(R.MUT))
def test_reg_mutant_caught_by_files_check(k):
    now = {f: R.admit_files()[f] for f in R.admit_files()}
    now[R.REG_REL] = "0" * 64
    with pytest.raises(AssertionError):
        R.a_files_since_admit(now=now, cur_reg=R.mutated(R.MUT[k]))


@pytest.mark.parametrize("f", [f for f in R.admit_files() if f != R.REG_REL], ids=lambda f: f.rsplit("/", 1)[-1])
def test_other_team_file_changed_caught(f):
    now = dict(R.admit_files())
    now[f] = "0" * 64
    with pytest.raises(AssertionError):
        R.a_files_since_admit(now=now)


@pytest.mark.parametrize("k", ["TX-r05_rol_U1n", "TX-r08_rol_U1ne_ctrl"], ids=lambda k: k)
def test_k_reg_message_changes_on_role_or_card_mutation(tmp_path, monkeypatch, k):
    """Мутанты ролей / card_sha256: точный текст `k_reg()` перестаёт совпадать (мутанты formula/params/name/status — только `a_reg_marking`: `k_reg` их не видит по определению)."""
    shutil.copy(R.OUTD / "CARD.md", tmp_path / "CARD.md")
    (tmp_path / "REG.json").write_text(json.dumps(R.mutated(R.MUT[k]), ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(XC, "OUTD", tmp_path)
    with pytest.raises(AssertionError):
        R.a_k_reg(XC)
