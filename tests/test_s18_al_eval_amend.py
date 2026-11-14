"""S-AL-EVAL, тестировщик: `al_eval.amend_labels` (одноразовая правка подписей рядов, 14.11) — на копиях. Состояние «до» собирается из честной записи заменой новых подписей на прежние (`OLD_LABELS`) с согласованным sha в ключе.
Числа текста побитно те же; ключ получает amended_at, amended_reason, text_before = прежний текст, outputs = sha нового; `check` пуст; второй вызов — отказ; изменение не только подписей — отказ без записи."""
import json
import re

import pytest

import test_s18_al_doc_h as K
import test_s18_al_reg_h as H
from models_v2.s18 import al_eval as E
from test_s18_al_doc_h import untouched  # noqa: F401


def before_state(tp):
    w = K.world(tp)
    p, tx = w["rep"] / "S_AL_DEC.csv", (w["rep"] / "S_AL_DEC.csv").read_text(encoding="utf-8")
    old = tx
    for new, prev in E.OLD_LABELS:
        assert new in old, new
        old = old.replace(new, prev)
    assert old != tx
    p.write_text(old, encoding="utf-8")
    j = json.loads(w["ck"].read_text(encoding="utf-8"))
    j[E.KEY]["outputs"] = {E.DEC: E._sha_text(old)}
    H.dump(w["ck"], j)
    return w, old, tx


def nums(s):
    return re.findall(r"[+\-−]?\d+[.,]\d+|\d+", s)


def test_amend_labels_numbers_bitwise_key_fields_and_second_call_refused(tmp_path):
    w, old, tx = before_state(tmp_path)
    assert E.check(w["rep"], w["ck"]) != []                                          # прежний текст ≠ dec0 по ключам
    new = E.amend_labels(w["rep"], w["ck"])
    assert new == tx and (w["rep"] / "S_AL_DEC.csv").read_text(encoding="utf-8") == tx and nums(new) == nums(old) and "AM−" not in new
    k = json.loads(w["ck"].read_text(encoding="utf-8"))[E.KEY]
    assert k["text_before"] == old and k["outputs"] == {E.DEC: E._sha_text(tx)} and k["amended_at"] and k["amended_reason"] and (k["decision"], k["answer"]) == ("AL-DEC-0д", "не проверено")
    assert E.check(w["rep"], w["ck"]) == []
    snap = {p.name: K.sha(p) for p in (*w["rep"].glob("*"), w["ck"])}
    with pytest.raises(SystemExit):
        E.amend_labels(w["rep"], w["ck"])
    assert {p.name: K.sha(p) for p in (*w["rep"].glob("*"), w["ck"])} == snap


def test_amend_refused_when_more_than_labels_changed(tmp_path):
    w, old, tx = before_state(tmp_path)
    p = w["rep"] / "S_AL_DEC.csv"
    p.write_text(old.replace("0,1", "0,2", 1), encoding="utf-8")                      # изменено число, не только подпись
    j = json.loads(w["ck"].read_text(encoding="utf-8"))
    j[E.KEY]["outputs"] = {E.DEC: E._sha_text(p.read_text(encoding="utf-8"))}
    H.dump(w["ck"], j)
    snap = {q.name: K.sha(q) for q in (*w["rep"].glob("*"), w["ck"])}
    with pytest.raises(SystemExit, match="отказана"):
        E.amend_labels(w["rep"], w["ck"])
    assert {q.name: K.sha(q) for q in (*w["rep"].glob("*"), w["ck"])} == snap


def test_amend_refused_without_key_and_when_sha_mismatch(tmp_path):
    w, old, tx = before_state(tmp_path)
    (w["rep"] / "S_AL_DEC.csv").write_text(old + " ", encoding="utf-8")               # sha таблицы ≠ ключу
    with pytest.raises(SystemExit):
        E.amend_labels(w["rep"], w["ck"])
    j = json.loads(w["ck"].read_text(encoding="utf-8"))
    del j[E.KEY]
    H.dump(w["ck"], j)
    with pytest.raises(SystemExit):
        E.amend_labels(w["rep"], w["ck"])


def test_mutation_amend_without_text_check_is_caught(tmp_path):
    m = H.mutant(E, tmp_path / "m", ('    if k.get("outputs") != {DEC: _sha_text(old)} or back != old or new == old:\n', "    if False:\n"))
    def tampered(tp):
        w, old, _ = before_state(tp)
        bad = old.replace("0,1", "0,2", 1)
        (w["rep"] / "S_AL_DEC.csv").write_text(bad, encoding="utf-8")
        j = json.loads(w["ck"].read_text(encoding="utf-8"))
        j[E.KEY]["outputs"] = {E.DEC: E._sha_text(bad)}
        H.dump(w["ck"], j)
        return w
    w = tampered(tmp_path / "w")
    m.amend_labels(w["rep"], w["ck"])                                                 # мутант принял чужое число и переписал таблицу
    w2 = tampered(tmp_path / "w2")
    with pytest.raises(SystemExit):                                                   # честный код — отказ
        E.amend_labels(w2["rep"], w2["ck"])
