"""W1-EVAL-ROLES-T: стык регистратора и оценщика — `roles: {}` в ключе (в `REG.json` нет полей `role`) не должен считаться ролями:
`W1_STAT_PLAN.md` разд. 2 — main = первая «кандидат», abl = первая «контроль». Только копии в tmp_path; боевые файлы не читаются и не пишутся."""
import hashlib
import importlib.util
import json
import re
from pathlib import Path

import pytest

from models_v2.s18 import w1_eval_cfg as EC

SRC = Path(EC.__file__)
IDS = ["B1", "B2", "B3", "B4", "B5"]
STATUS = ["кандидат: форма", "контроль: без части", "контроль: перестановка", "вариант: другая база", "диагностика: разложение"]
DEFAULT = {"B1": "main", "B2": "abl", "B3": "ctrl", "B4": "var", "B5": "diag"}


def manifest(tmp: Path, extra=None) -> Path:
    rows = [dict(id=i, name="имя " + i, formula="ф", params="п", status=s, **((extra or {}).get(i, {}))) for i, s in zip(IDS, STATUS)]
    p = tmp / "REG.json"
    p.write_text(json.dumps(dict(team="B", card_sha256="0" * 64, rows=rows), ensure_ascii=False), encoding="utf-8")
    return p


def ckpt(reg: Path, roles, with_sha: bool = True) -> dict:
    k = dict(n=933, n_base=885, n_wide=3571, n_wide_base=3475, rows=5, ids=IDS, roles=roles)
    if with_sha:
        k["reg_sha256"] = hashlib.sha256(reg.read_bytes()).hexdigest()
    return {"S.W1.B.registered": k}


def role_map(rows) -> dict:
    return {r["id"]: r["role"] for r in rows}


def _mutant(tmp: Path):
    """Копия модуля, где пустой словарь снова считается ролями (условие `if` над `k.get("roles")` заменено на isinstance(list, dict))."""
    src = SRC.read_text(encoding="utf-8")
    body = src[src.index("def roles("):]
    m = re.search(r'^( +)if [^\n]*k\.get\("roles"\)[^\n]*$', body, re.M)
    assert m, "в roles() не найдено условие над k.get('roles')"
    new = src.replace(m.group(0), m.group(1) + 'if isinstance(k.get("roles"), (list, dict)):', 1)
    f = tmp / "w1_eval_cfg_mut.py"
    f.write_text(new, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("w1_eval_cfg_mut", f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# (1) ключ с roles: {} и манифест без ролей -> правило по умолчанию. До правки статистика падает (пустой словарь -> «нет main»).
@pytest.mark.parametrize("empty", [{}, []])
def test_empty_roles_in_key_use_default_rule(tmp_path, empty):
    reg = manifest(tmp_path)
    rows, remark = EC.roles(ckpt(reg, empty), "B", reg)
    assert role_map(rows) == DEFAULT
    assert EC.abl_of(rows) == "B2"          # abl — ПЕРВАЯ «контроль», а не вторая


def test_empty_roles_without_roles_key_same_result(tmp_path):
    reg = manifest(tmp_path)
    cp = ckpt(reg, None)
    del cp["S.W1.B.registered"]["roles"]
    assert role_map(EC.roles(cp, "B", reg)[0]) == DEFAULT


def test_empty_roles_manifest_changed_after_registration_refused(tmp_path):
    reg = manifest(tmp_path)
    cp = ckpt(reg, {})
    reg.write_text(reg.read_text(encoding="utf-8").replace("имя B1", "правка"), encoding="utf-8")
    with pytest.raises(SystemExit):
        EC.roles(cp, "B", reg)                # ключ без ролей: sha манифеста обязан совпасть (разд. 2)


# (2) явные роли в ключе берутся как есть, даже если умолчание дало бы другое
def test_explicit_roles_in_key_taken_as_is(tmp_path):
    reg = manifest(tmp_path)
    roles = {"B1": {"role": "main", "abl": "S-RCK"}, "B2": "ctrl", "B3": "ctrl", "B4": {"role": "var", "base": "S-RCD"}, "B5": "diag"}
    rows, _ = EC.roles(ckpt(reg, roles), "B", reg)
    assert role_map(rows) == {"B1": "main", "B2": "ctrl", "B3": "ctrl", "B4": "var", "B5": "diag"}      # по умолчанию B2 был бы abl
    assert EC.abl_of(rows) == "S-RCK"
    assert {r["id"]: r["base"] for r in rows}["B4"] == "S-RCD"


def test_explicit_roles_swap_main_and_abl_not_overridden_by_status(tmp_path):
    reg = manifest(tmp_path)
    rows, _ = EC.roles(ckpt(reg, {"B1": "abl", "B2": "main", "B3": "ctrl", "B4": "var", "B5": "diag"}), "B", reg)
    assert role_map(rows)["B1"] == "abl" and role_map(rows)["B2"] == "main" and EC.abl_of(rows) == "B1"


# (3) мутация «пустой словарь считается ролями» ловится тестом (1)
def test_mutation_empty_dict_taken_as_roles_is_caught(tmp_path):
    reg = manifest(tmp_path)
    mut = _mutant(tmp_path)
    with pytest.raises(SystemExit):
        mut.roles(ckpt(reg, {}), "B", reg)    # мутант: пустые роли -> «main 0, abl 0» — отказ вместо умолчания
    # и честный путь для явных ролей на мутанте не затронут
    assert role_map(mut.roles(ckpt(reg, {"B1": "main", "B2": "abl", "B3": "ctrl", "B4": "var", "B5": "diag"}), "B", reg)[0])["B2"] == "abl"
