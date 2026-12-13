"""S-B10-FIX (тестировщик, Ж-260/261; проверка S_B10_VERIFY.md, дефект 2): `b10_eval.check` (→ `b10_eval_chk.problems`) обязан сообщать о проблеме, если sha `S_B10_COMP.csv` не равен записанному в ключе `S.B10.eval` (inputs)
и нет поля `amended` с обновлённым sha. Всё на копиях ключа и таблиц в tmp_path (настоящие файлы только читаются; sha настоящих выходов до и после равны). Комментарий «#» в конце COMP.csv не меняет прочитанных значений: пересчёт таблиц тот же,
меняется только sha файла — ровно ситуация дефекта 2 (файл перезаписан после ключа, вердикт тот же).
На текущем коде проверка сверяет только sha NULL: тест 2 — xfail(strict) до правки автора; контрольные тесты 1 и 3 проходят."""
import hashlib
import json
import shutil

import pytest

from models_v2.s18 import b10_eval as E

COMP = "S_B10_COMP.csv"
COMP_KEY = "docs/otchety/harj_struct/S_B10_COMP.csv"
NEEDS = E.OUTS + ("S_B10_NULL.csv", COMP, "S_RCD_TABLE.csv")


def sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def copy_world(tmp_path, comp_in_key="actual"):
    """Копии таблиц и ключа; sha COMP в ключе: «actual» — равен файлу (согласованное состояние)."""
    rep, ckpt = tmp_path / "rep", tmp_path / "CHECKPOINT.json"
    rep.mkdir()
    for n in NEEDS:
        shutil.copy2(E.REP / n, rep / n)
    cp = json.loads(E.CKPT.read_text(encoding="utf-8"))
    if comp_in_key == "actual":
        cp[E.KEY]["inputs"][COMP_KEY] = sha(rep / COMP)
    cp[E.KEY].pop("amended", None)
    ckpt.write_text(json.dumps(cp, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    return rep, ckpt


def touch_comp(rep) -> None:
    with open(rep / COMP, "a", encoding="utf-8", newline="") as f:
        f.write("# перезаписан после ключа S.B10.eval (тест дефекта 2)\n")


def real_hashes() -> dict:
    return {n: sha(E.REP / n) for n in NEEDS} | {"ckpt": sha(E.CKPT)}


def test_control_consistent_sha_of_comp_has_no_problems(tmp_path):
    h0 = real_hashes()
    rep, ckpt = copy_world(tmp_path)
    assert E.check(rep, ckpt) == []
    assert real_hashes() == h0


def test_comp_sha_differs_from_key_without_amended_is_reported(tmp_path):
    rep, ckpt = copy_world(tmp_path)
    touch_comp(rep)
    bad = E.check(rep, ckpt)
    assert bad and any("COMP" in s for s in bad), bad


def test_control_comp_changed_with_amended_and_new_sha_has_no_problems(tmp_path):
    rep, ckpt = copy_world(tmp_path)
    touch_comp(rep)
    cp = json.loads(ckpt.read_text(encoding="utf-8"))
    cp[E.KEY]["inputs"][COMP_KEY] = sha(rep / COMP)
    cp[E.KEY]["amended"] = dict(at="12.11.2026 17:15:00", reason="тест: COMP перезаписан, DEC без изменений", tables=[])
    ckpt.write_text(json.dumps(cp, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    assert E.check(rep, ckpt) == []
