"""UE, Т-А (`due_reg`): отказы до записи, дописывание ALL_TRIALS, остальные ключи CHECKPOINT побитно, N = 1101 / N_wide = 3959 (константы плана). Только копии во временном каталоге.
Сценарии `chk_*(M, tmp)` принимают модуль — те же вызываются на мутантах в `test_s18_due_reg_mut.py`."""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest
import s18_due_helpers as H

from models_v2.s18 import due_reg as REG
from models_v2.s18 import due_rule as R

NOW = "23.11.2026 12:00:00"
ROWS = "UE-x,n,f,p,s,01.01.2026 00:00:00\n"


@pytest.fixture(scope="module", autouse=True)
def guard():
    before = H.guard_snapshot()
    yield
    assert H.guard_snapshot() == before, "тесты изменили боевые CHECKPOINT / ALL_TRIALS / выходы UE"


def dump(cp) -> str:
    return json.dumps(cp, indent=1, sort_keys=True, ensure_ascii=False)


def edit_ckpt(r, fn):
    p = R.Paths(r).ckpt
    cp = json.loads(p.read_text(encoding="utf-8"))
    fn(cp)
    p.write_text(dump(cp), encoding="utf-8")


def edit_reg(r, fn):
    p = R.Paths(r).reg
    reg = json.loads(p.read_text(encoding="utf-8"))
    fn(reg)
    p.write_text(json.dumps(reg, indent=1, ensure_ascii=False), encoding="utf-8")


def trials(r, fn):
    p = R.Paths(r).trials
    p.write_text(fn(p.read_text(encoding="utf-8")), encoding="utf-8")


def admit(r, **kw):
    R.Paths(r).admit.write_text(json.dumps(kw), encoding="utf-8")


VARIANTS = {
    "no_admit": lambda r: R.Paths(r).admit.unlink(),
    "admit_false": lambda r: admit(r, v="due-admit-1", admitted=False),
    "admit_foreign_v": lambda r: admit(r, v="x", admitted=True),
    "key_exists": lambda r: edit_ckpt(r, lambda cp: cp.update({R.KEY: {"n": 1}})),
    "id_exists_tail": lambda r: trials(r, lambda t: t + ROWS),
    "id_exists_middle": lambda r: trials(r, lambda t: "".join((lambda L: L[:3] + [ROWS] + L[3:])(t.splitlines(True)))),
    "ckpt_format": lambda r: R.Paths(r).ckpt.write_text(json.dumps(json.loads(R.Paths(r).ckpt.read_text(encoding="utf-8")), indent=2), encoding="utf-8"),
    "rg_n": lambda r: edit_ckpt(r, lambda cp: cp["S.RG.registered"].update(n=1097)),
    "rg_n_wide": lambda r: edit_ckpt(r, lambda cp: cp["S.RG.registered"].update(n_wide=3952)),
    "no_rg_key": lambda r: edit_ckpt(r, lambda cp: cp.pop("S.RG.registered")),
    "later_key": lambda r: edit_ckpt(r, lambda cp: cp.update({"S.ZZ.registered": {"registered_at": "23.11.2026 09:00:00", "n": 1}})),
    "reg_card_sha": lambda r: edit_reg(r, lambda g: g.update(card_sha256="0" * 64)),
    "reg_role": lambda r: edit_reg(r, lambda g: g["rows"][0].update(role="ctrl")),
    "reg_id": lambda r: edit_reg(r, lambda g: g["rows"][0].update(id="UE-q")),
    "reg_empty_field": lambda r: edit_reg(r, lambda g: g["rows"][1].update(formula=" ")),
    "reg_v": lambda r: edit_reg(r, lambda g: g.update(v="x")),
    "reg_team": lambda r: edit_reg(r, lambda g: g.update(team="RG")),
    "reg_missing": lambda r: R.Paths(r).reg.unlink(),
    "out_exists": lambda r: (R.Paths(r).out.mkdir(parents=True), (R.Paths(r).out / "UE-x.parquet").write_bytes(b"x")),
}


def chk_refusals(M, tmp) -> None:
    """Каждый отказ — SystemExit, ALL_TRIALS и CHECKPOINT побитно прежние, .tmp нет (до любой записи)."""
    for name, mk in VARIANTS.items():
        r = H.copy_reg_root(Path(tmp) / name)
        mk(r)
        ps = R.Paths(r)
        before = (H.sha(ps.ckpt), H.sha(ps.trials))
        H.must_refuse(lambda: M.register(r, now=NOW, write=True), name)
        assert (H.sha(ps.ckpt), H.sha(ps.trials)) == before, name
        assert not list(ps.ckpt.parent.glob("*.tmp")), name


def chk_success(M, tmp) -> None:
    r = H.copy_reg_root(Path(tmp) / "ok")                     # хвостовая строка ZZ-extra: N ≠ числу строк, реестр проверяется по id, не по позиции
    ps = R.Paths(r)
    prior_t, prior_c = ps.trials.read_bytes(), ps.ckpt.read_text(encoding="utf-8")
    M.register(r, now=NOW, write=True)
    t = ps.trials.read_bytes()
    assert t.startswith(prior_t) and prior_t.endswith(b"\n")
    rows = list(csv.reader(io.StringIO(t[len(prior_t):].decode("utf-8"))))
    reg = {x["id"]: x for x in json.loads(ps.reg.read_text(encoding="utf-8"))["rows"]}
    assert [x[0] for x in rows] == list(R.IDS) and all(len(x) == 6 and x[5] == NOW for x in rows)
    assert all(x[1:5] == [reg[x[0]][f] for f in ("name", "formula", "params", "status")] for x in rows)
    c, old = json.loads(ps.ckpt.read_text(encoding="utf-8")), json.loads(prior_c)
    assert set(c) == set(old) | {R.KEY} and all(dump(c[k]) == dump(old[k]) for k in old), "остальные ключи CHECKPOINT не побитно"
    assert ps.ckpt.read_text(encoding="utf-8") == dump(c)
    k = c[R.KEY]
    assert (k["n"], k["n_base"], k["n_wide"], k["n_wide_base"], k["rows"]) == (1101, 1098, 3959, 3953, 3) and k["ids"] == list(R.IDS) and k["registered_at"] == NOW
    assert k["roles"] == {"UE-x": "main", "UE-c": "ctrl", "UE-k": "ctrl"} and k["reg_sha256"] == H.sha(ps.reg) and k["admit_sha256"] == H.sha(ps.admit)
    assert k["card_sha256"] == H.sha(ps.doc / "CARD.md") and k["plan_sha256"] == H.sha(ps.doc / "STAT_PLAN.md")
    assert k["prior_bytes"] == len(prior_t) and set(k["code_sha256"]) == {"due_rule.py", "due_reg.py"}
    assert R.require(ps)["n"] == 1101
    after = (H.sha(ps.ckpt), H.sha(ps.trials))
    H.must_refuse(lambda: M.register(r, now=NOW, write=True), "повторный write")
    assert (H.sha(ps.ckpt), H.sha(ps.trials)) == after and not list(ps.ckpt.parent.glob("*.tmp"))


def chk_dry(M, tmp) -> None:
    r = H.copy_reg_root(Path(tmp) / "d")
    ps = R.Paths(r)
    before = (H.sha(ps.ckpt), H.sha(ps.trials))
    p = M.register(r, now=NOW, write=False)
    assert p["admit"] == [] and p["key"]["n"] == 1101 and [x["id"] for x in p["rows"]] == list(R.IDS)
    assert (H.sha(ps.ckpt), H.sha(ps.trials)) == before and not list(ps.ckpt.parent.glob("*.tmp"))
    ps.admit.unlink()
    assert M.register(r, now=NOW, write=False)["admit"] and (H.sha(ps.ckpt), H.sha(ps.trials)) == before
    H.must_refuse(lambda: M.register(r, now=NOW, write=True), "write без ADMIT")
    assert (H.sha(ps.ckpt), H.sha(ps.trials)) == before


def chk_cli(M, tmp) -> None:
    import os
    import subprocess
    import sys
    env = dict(os.environ, W1_ROOT=str(tmp), PYTHONPATH=str(H.ROOT))
    p = subprocess.run([sys.executable, "-W", "ignore", str(M.__file__), "--write"], cwd=H.ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode != 0 and "REG.json" in p.stderr and not (Path(tmp) / "data").exists()
    p = subprocess.run([sys.executable, "-W", "ignore", str(M.__file__)], cwd=H.ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode == 2 and "использование" in p.stdout


def test_write_refusals_before_any_write(tmp_path):
    chk_refusals(REG, tmp_path)


def test_write_appends_rows_keeps_other_keys_and_refuses_repeat(tmp_path):
    chk_success(REG, tmp_path)


def test_dry_run_writes_nothing_and_reports_admit(tmp_path):
    chk_dry(REG, tmp_path)


def test_cli_wrong_args_rc2_and_entry_guard(tmp_path):
    assert REG.main([]) == 2 and REG.main(["--x"]) == 2 and REG.main(["--dry-run", "--write"]) == 2
    chk_cli(REG, tmp_path)


def test_n_constants_are_plan_not_rows_or_max_or_rg_key(tmp_path):
    """N = 1098 + 3 и N_wide = 3953 + 6 — константы плана; максимум n по ключам ≠ 1101, строк реестра + 3 ≠ 1101, n ключа RG = 1098."""
    r = H.copy_reg_root(tmp_path)
    cp = json.loads(R.Paths(r).ckpt.read_text(encoding="utf-8"))
    assert max(v["n"] for v in cp.values() if isinstance(v, dict) and "n" in v) != 1101 and cp["S.RG.registered"]["n"] == 1098
    assert len(R.Paths(r).trials.read_text(encoding="utf-8").splitlines()) - 1 + 3 != 1101
    k = REG.register(r, now=NOW)["key"]
    assert (k["n"], k["n_wide"]) == (1101, 3959) and (REG.N, REG.NW) == (1101, 3959)


def test_dry_run_on_real_root_is_read_only_and_real_reg_json_is_accepted():
    """Стык с боевым `UE/REG.json` (пишет другой кодер): dry-run на боевом корне ничего не пишет; REG.json, если он есть, проходит разбор `load_reg`."""
    ps = R.Paths(H.ROOT)
    if not ps.reg.exists():
        pytest.skip("UE/REG.json ещё не написан")
    before = H.guard_snapshot()
    p = REG.register(H.ROOT, now=NOW, write=False)
    assert [x["id"] for x in p["rows"]] == list(R.IDS) and p["key"]["n"] == 1101 and H.guard_snapshot() == before
    assert p["admit"] and "нет UE/ADMIT.json" in p["admit"][0] or p["admit"] == []
