"""W1-REG-T: регистрация (`w1_reg.register`, контракт `W1_STAT_PLAN.md` разд. 5: N единый 933 / 3571, не максимум по ключам и не база + строки). Только копии в tmp_path.
Проверка `check` — `test_s18_w1_reg_chk.py`; мутации — `test_s18_w1_reg_mut.py`."""
import hashlib
import json
import os

import pandas as pd
import pytest
from w1_reg_common import BATTLE, KEYS, NOW, RG, chk, dump, key_of, reg, rewrite_reg, sha, snap, team, world


def test_register_known_answer(tmp_path):
    kw = team(world(tmp_path))
    prior = kw["trials"].read_bytes()
    assert reg(kw) == 3
    raw = kw["ckpt"].read_text(encoding="utf-8")
    cp = json.loads(raw)
    assert dump(cp) == raw                                           # формат indent 1 / sorted keys сохранён
    assert {k: v for k, v in cp.items() if k != "S.W1.A.registered"} == KEYS   # прочие ключи не потеряны
    k = cp["S.W1.A.registered"]
    assert (k["n_base"], k["n_wide_base"]) == (885, 3475)            # база волны; S.AA (2000) и S.CC.eval в счёт не идут
    assert (k["n"], k["n_wide"], k["rows"]) == (933, 3571, 3)        # 885 + 48 / 3475 + 96, не база + строки (№ 103)
    assert k["ids"] == ["A1", "A2", "A3"] and k["registered_at"] == NOW and k["note"] == "н" and k["roles"] == {} and "bases" not in k
    assert k["card_sha256"] == sha(kw["docs"] / "CARD.md") and k["reg_sha256"] == sha(kw["docs"] / "REG.json") and k["plan_sha256"] == sha(RG.PLAN)
    assert k["prior_bytes"] == len(prior) and k["prior_sha256"] == hashlib.sha256(prior).hexdigest()
    assert kw["trials"].read_bytes().startswith(prior)               # реестр только дописывается
    df = pd.read_csv(kw["trials"], dtype=str, keep_default_na=False)
    assert list(df["id"]) == ["S0", "S1", "A1", "A2", "A3"] and set(df["registered_at"][2:]) == {NOW}
    assert df["formula"][2] == "a, b = A1"                           # запятая в поле — кавычки
    assert chk(kw) == []


@pytest.mark.parametrize("n_rows", [1, 8])
def test_n_does_not_depend_on_row_count(tmp_path, n_rows):
    kw = team(world(tmp_path), ids=["A%d" % i for i in range(n_rows)])
    reg(kw)
    k = key_of(kw)
    assert (k["n"], k["n_wide"], k["rows"]) == (933, 3571, n_rows)


def test_registry_without_trailing_newline(tmp_path):
    w = world(tmp_path)
    w["trials"].write_bytes(w["trials"].read_bytes().rstrip(b"\n"))
    kw = team(w)
    reg(kw)
    assert list(pd.read_csv(kw["trials"], dtype=str)["id"]) == ["S0", "S1", "A1", "A2", "A3"]
    assert chk(kw) == []


def test_second_command_gets_same_n_as_first(tmp_path):
    w = world(tmp_path)
    a, b = team(w, "A"), team(w, "B", ["B1", "B2"])
    reg(a)
    reg(b)
    ka, kb = key_of(a), key_of(b, "B")
    assert (kb["n"], kb["n_wide"], kb["n_base"], kb["n_wide_base"]) == (933, 3571, 885, 3475) == (ka["n"], ka["n_wide"], ka["n_base"], ka["n_wide_base"])
    assert chk(a) == [] and chk(b) == []                             # проверка A жива после регистрации B (№ 178)


IDS3 = ("A1", "A2", "A3")


@pytest.mark.parametrize("extra,expect", [
    (dict(role="abl"), "abl"), (dict(role="diag"), "diag"), (dict(role="main"), "main"),        # только role -> строка
    (dict(role="abl", base="S-RCK"), dict(role="abl", base="S-RCK")),                          # base или abl -> словарь {role, base, abl}
    (dict(role="main", abl="S-RCK"), dict(role="main", abl="S-RCK")),
    (dict(role="var", base="B", abl="S-RCD"), dict(role="var", base="B", abl="S-RCD")),
    (dict(base="S-RCK"), dict(base="S-RCK")), (dict(abl="K2"), dict(abl="K2")),               # без role — как в манифесте
])
def test_roles_known_answer_string_or_dict_keeps_five_columns(tmp_path, extra, expect):
    kw = team(world(tmp_path), extra=extra)
    reg(kw)
    k = key_of(kw)
    assert k["roles"] == {i: expect for i in IDS3} and "bases" not in k
    assert (k["n"], k["n_wide"], k["rows"]) == (933, 3571, 3)
    assert list(pd.read_csv(kw["trials"]).columns) == ["id", "name", "formula", "params", "status", "registered_at"]
    assert chk(kw) == []


def _mixed(kw):       # 8 строк: 1 main с abl, 1 abl, 5 ctrl, 1 diag
    roles = [dict(role="main", abl="S-RCK"), dict(role="abl")] + [dict(role="ctrl")] * 5 + [dict(role="diag")]
    rewrite_reg(kw, lambda m: [r.update(x) for r, x in zip(m["rows"], roles)])


def test_diag_known_answer_counts_in_reserve_and_not_in_n(tmp_path):
    kw = team(world(tmp_path), ids=["A%d" % i for i in range(8)])
    _mixed(kw)
    reg(kw)
    k = key_of(kw)
    assert (k["n"], k["n_wide"], k["rows"], len(k["ids"])) == (933, 3571, 8, 8)        # diag — строка реестра и резерва; N не растёт (разд. 5)
    assert k["roles"]["A7"] == "diag" and k["roles"]["A0"] == dict(role="main", abl="S-RCK") and k["roles"]["A2"] == "ctrl"
    assert chk(kw) == []


def test_diag_counts_against_reserve_41_plus_8_refused(tmp_path):
    w = world(tmp_path, extra={"S.W1.F.registered": dict(rows=41)})
    kw = team(w, ids=["A%d" % i for i in range(8)])
    _mixed(kw)
    before = snap(kw)
    with pytest.raises(SystemExit):
        reg(kw)                                                  # 41 + 8 = 49 > 48, хотя без diag было бы 48
    assert snap(kw) == before
    rewrite_reg(kw, lambda m: m["rows"][-1].update(role="ctrl"))
    with pytest.raises(SystemExit):
        reg(kw)


def test_out_dir_empty_or_missing_allows(tmp_path):
    kw = team(world(tmp_path))
    kw["out"].mkdir(parents=True)
    assert reg(kw) == 3


def test_register_default_stamp_parses_and_check_ok(tmp_path):
    kw = team(world(tmp_path))
    kw.pop("now")
    reg(kw)
    assert chk(kw) == []


def _ckpt_set(kw, **upd):
    cp = json.loads(kw["ckpt"].read_text(encoding="utf-8"))
    cp.update(upd)
    kw["ckpt"].write_text(dump(cp), encoding="utf-8")


def _fmt2(kw):
    kw["ckpt"].write_text(json.dumps(json.loads(kw["ckpt"].read_text(encoding="utf-8")), indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")


def _unsorted(kw):
    kw["ckpt"].write_text(json.dumps(dict(reversed(list(json.loads(kw["ckpt"].read_text(encoding="utf-8")).items()))), indent=1, ensure_ascii=False), encoding="utf-8")


def _out(kw):
    (kw["out"] / "sub").mkdir(parents=True)
    (kw["out"] / "sub" / "f.txt").write_text("x")


def _rows(kw, n):
    rewrite_reg(kw, lambda m: m.update(rows=[dict(m["rows"][0], id="R%d" % i) for i in range(n)]))


REFUSALS = {
    "outs": lambda kw: (kw["out"].mkdir(parents=True), (kw["out"] / "x.parquet").write_text("x")),
    "outs_nested": _out,
    "id_in_trials": lambda kw: kw["trials"].write_text(kw["trials"].read_text(encoding="utf-8") + "A2,n,f,p,s,t\n", encoding="utf-8"),
    "key": lambda kw: _ckpt_set(kw, **{"S.W1.A.registered": {"n": 1}}),
    "card": lambda kw: (kw["docs"] / "CARD.md").write_text("другая\n", encoding="utf-8"),
    "fmt": _fmt2,
    "fmt_unsorted": _unsorted,
    "team": lambda kw: (rewrite_reg(kw, lambda m: m.update(team="G")), kw.update(team="G")),     # манифест согласован: отказ только по списку A…F
    "dup_id": lambda kw: rewrite_reg(kw, lambda m: m["rows"].append(dict(m["rows"][0]))),
    "empty_field": lambda kw: rewrite_reg(kw, lambda m: m["rows"][0].update(params="  ")),
    "extra_field": lambda kw: rewrite_reg(kw, lambda m: m["rows"][0].update(zz="1")),
    "nonstr_field": lambda kw: rewrite_reg(kw, lambda m: m["rows"][0].update(params=5)),
    "bad_role": lambda kw: rewrite_reg(kw, lambda m: m["rows"][0].update(role="boss")),
    "empty_base": lambda kw: rewrite_reg(kw, lambda m: m["rows"][0].update(base=" ")),
    "no_rows": lambda kw: rewrite_reg(kw, lambda m: m.update(rows=[])),
    "rows_9": lambda kw: _rows(kw, 9),
    "team_mismatch": lambda kw: rewrite_reg(kw, lambda m: m.update(team="B")),
    "no_reg": lambda kw: (kw["docs"] / "REG.json").unlink(),
    "no_card": lambda kw: (kw["docs"] / "CARD.md").unlink(),
    "no_rr_key": lambda kw: kw["ckpt"].write_text(dump({k: v for k, v in KEYS.items() if k != "S.RR.registered"}), encoding="utf-8"),
    "rr_n_changed": lambda kw: _ckpt_set(kw, **{"S.RR.registered": dict(n=886, n_wide=3475)}),
    "rr_n_wide_changed": lambda kw: _ckpt_set(kw, **{"S.RR.registered": dict(n=885, n_wide=3476)}),
    "reserve_exceeded": lambda kw: _ckpt_set(kw, **{"S.W1.F.registered": dict(rows=46)}),     # 46 + 3 > 48
    "reserve_sum_of_two": lambda kw: _ckpt_set(kw, **{"S.W1.E.registered": dict(rows=24), "S.W1.F.registered": dict(rows=24)}),
}


@pytest.mark.parametrize("name", sorted(REFUSALS))
def test_refusals_before_any_write(tmp_path, name):
    kw = team(world(tmp_path))
    REFUSALS[name](kw)
    before = snap(kw)
    with pytest.raises(SystemExit):
        reg(kw)
    assert snap(kw) == before, "отказ после записи (№ 174)"


def test_no_plan_file_refused_before_write(tmp_path, monkeypatch):
    kw = team(world(tmp_path))
    monkeypatch.setattr(RG, "PLAN", tmp_path / "нет_плана.md")
    before = snap(kw)
    with pytest.raises(SystemExit):
        reg(kw)
    assert snap(kw) == before


def test_reserve_boundaries_exactly_48_ok_and_49_refused(tmp_path):
    w = world(tmp_path, extra={"S.W1.F.registered": dict(rows=40), "S.W1.Q.eval": dict(rows=45)})    # не-registered ключ в сумму не входит
    a, b = team(w, "A", ["A%d" % i for i in range(8)]), team(w, "B", ["B1"])
    reg(a)                                                           # 40 + 8 = 48
    before = snap(b)
    with pytest.raises(SystemExit):
        reg(b)                                                       # 48 + 1 = 49
    assert snap(b) == before
    assert key_of(a)["n"] == 933 and chk(a) == []


def test_repeat_registration_refused_and_nothing_changes(tmp_path):
    kw = team(world(tmp_path))
    reg(kw)
    before = snap(kw)
    with pytest.raises(SystemExit):
        reg(kw)
    assert snap(kw) == before


def test_w1_n_known_answers():
    cp = {"S.RR.registered": dict(n=885, n_wide=3475)}
    assert RG.w1_n(cp, 1) == RG.w1_n(cp, 8) == (933, 885, 3571, 3475)
    for bad in (0, 9, -1):
        with pytest.raises(SystemExit):
            RG.w1_n(cp, bad)
    assert RG.w1_n({**cp, "S.W1.A.registered": dict(rows=40)}, 8)[0] == 933
    with pytest.raises(SystemExit):
        RG.w1_n({**cp, "S.W1.A.registered": dict(rows=41)}, 8)
    assert RG.w1_n({**cp, "S.W1.A.registered": dict(rows=48)}, 8, key="S.W1.A.registered")[0] == 933    # свой ключ в сумму не входит


@pytest.mark.skipif(bool(os.environ.get("W1_MUT_DIR")), reason="мутант с записью в check не должен получать боевые пути")
def test_battle_untouched_by_main_check():
    h0 = {str(p): sha(p) for p in BATTLE}
    assert RG.main(["--check", "A"]) in (0, 1)
    assert RG.main([]) == 2
    assert {str(p): sha(p) for p in BATTLE} == h0
