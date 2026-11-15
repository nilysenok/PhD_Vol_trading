"""W1-REG-T: `w1_reg.check` (только чтение, по id, не по позиции — № 164, № 123, № 178) и `require`. Только копии в tmp_path."""
import json
import os

import pandas as pd
import pytest
from w1_reg_common import NOW, RG, append_row, chk, dump, edit_key, edit_trials, reg, rewrite_reg, sha, snap, team, world


def _col(kw, col, rid, val):
    edit_trials(kw, lambda d: d.__setitem__(col, d[col].where(d["id"] != rid, val)))


def _eval_key(kw, t):
    cp = json.loads(kw["ckpt"].read_text(encoding="utf-8"))
    cp["S.W1.A.eval"] = dict(written_at=t)
    kw["ckpt"].write_text(dump(cp), encoding="utf-8")


def _drop_key(kw):
    cp = json.loads(kw["ckpt"].read_text(encoding="utf-8"))
    del cp["S.W1.A.registered"]
    kw["ckpt"].write_text(dump(cp), encoding="utf-8")


def _old_out(kw):
    kw["out"].mkdir(parents=True)
    (kw["out"] / "x.csv").write_text("x")
    os.utime(kw["out"] / "x.csv", (1.6e9, 1.6e9))


TAMPER = {
    "status": lambda kw: _col(kw, "status", "A3", "посчитано"),
    "formula": lambda kw: _col(kw, "formula", "A3", "иная"),
    "name": lambda kw: _col(kw, "name", "A1", "иное"),
    "prior": lambda kw: _col(kw, "name", "S0", "иное"),
    "stamps": lambda kw: _col(kw, "registered_at", "A3", "02.01.2026 00:00:00"),
    "missing": lambda kw: edit_trials(kw, lambda d: d.drop(d.index[d["id"] == "A3"], inplace=True)),
    "dup": lambda kw: append_row(kw, 'A1,имя A1,"a, b = A1",п,зарегистрирована,%s\n' % NOW),
    "n": lambda kw: edit_key(kw, n=999),
    "n_sequential": lambda kw: edit_key(kw, n=888, n_wide=3481),            # старое правило: база + строки
    "n_equals_rows": lambda kw: edit_key(kw, n=3, n_wide=6),
    "n_wide": lambda kw: edit_key(kw, n_wide=3575),
    "n_base": lambda kw: edit_key(kw, n_base=884),
    "n_wide_base": lambda kw: edit_key(kw, n_wide_base=3474),
    "rows": lambda kw: edit_key(kw, rows=2),
    "ids": lambda kw: edit_key(kw, ids=["A1", "A2", "A9"]),
    "roles": lambda kw: edit_key(kw, roles={"A1": "main"}),
    "roles_dict": lambda kw: (rewrite_reg(kw, lambda m: m["rows"][0].update(role="abl", base="S-RCK")), edit_key(kw, reg_sha256=sha(kw["docs"] / "REG.json"), roles={"A1": {"role": "abl"}})),
    "plan_sha_missing": lambda kw: edit_key(kw, plan_sha256=""),
    "card_in_key": lambda kw: edit_key(kw, card_sha256="0" * 64),
    "reg_in_key": lambda kw: edit_key(kw, reg_sha256="0" * 64),
    "card_file": lambda kw: (kw["docs"] / "CARD.md").write_text("правка\n", encoding="utf-8"),
    "reg_file": lambda kw: rewrite_reg(kw, lambda m: m.update(note="правка")),
    "no_key": _drop_key,
    "out_older": _old_out,
    "eval_key_earlier": lambda kw: _eval_key(kw, "31.12.2025 00:00:00"),
}


@pytest.mark.parametrize("name", sorted(TAMPER))
def test_check_catches_tampering(tmp_path, name):
    kw = team(world(tmp_path))
    reg(kw)
    assert chk(kw) == []
    TAMPER[name](kw)
    assert chk(kw) != [], name


def test_check_time_order_ok_cases(tmp_path):
    kw = team(world(tmp_path))
    reg(kw)
    kw["out"].mkdir(parents=True)
    (kw["out"] / "x.csv").write_text("x")                          # выход после регистрации
    _eval_key(kw, "02.01.2026 00:00:00")                           # ключ оценки после регистрации
    assert chk(kw) == []


def test_check_is_by_id_not_by_position(tmp_path):
    kw = team(world(tmp_path))
    reg(kw)
    append_row(kw, 'Z9,чужая,f,p,зарегистрирована,03.01.2026 00:00:00\n')      # чужая строка после наших (№ 164)
    assert chk(kw) == []
    df = pd.read_csv(kw["trials"], dtype=str, keep_default_na=False)
    pd.concat([df.iloc[:2], df.iloc[[5, 4, 3, 2]]]).to_csv(kw["trials"], index=False, lineterminator="\n")   # наши в обратном порядке, чужая внутри
    assert chk(kw) == []


def test_check_survives_full_reserve_and_later_registrations(tmp_path):
    # № 178: проверка закрытой команды не зависит от резерва и регистраций других; пересчёт N «с учётом себя» тут бы отказал (40 + 8 + 8 > 48)
    w = world(tmp_path, extra={"S.W1.F.registered": dict(rows=40)})
    a = team(w, "A", ["A%d" % i for i in range(8)])
    reg(a)
    assert chk(a) == []


def test_check_is_read_only(tmp_path):
    kw = team(world(tmp_path))
    reg(kw)
    kw["out"].mkdir(parents=True)
    (kw["out"] / "x.csv").write_text("x")
    before, mt = snap(kw), (kw["out"] / "x.csv").stat().st_mtime
    assert chk(kw) == [] and snap(kw) == before and (kw["out"] / "x.csv").stat().st_mtime == mt
    edit_key(kw, n=5)
    before = snap(kw)
    assert chk(kw) and snap(kw) == before                          # и при красном — только чтение


def test_check_unknown_team_and_no_reg(tmp_path):
    kw = team(world(tmp_path))
    (kw["docs"] / "REG.json").unlink()
    assert chk(kw)
    with pytest.raises(SystemExit):
        RG.check("Q", trials=kw["trials"], ckpt=kw["ckpt"])


def test_require(tmp_path):
    w = world(tmp_path)
    RG.require("A", "S0", trials=w["trials"])
    for bad in ("A1", ""):
        with pytest.raises(SystemExit):
            RG.require("A", bad, trials=w["trials"])


def test_key_of_and_teams():
    assert RG.key_of("C") == "S.W1.C.registered" and RG.TEAMS == tuple("ABCDEF")
