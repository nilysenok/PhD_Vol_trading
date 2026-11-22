"""RG, T1 (регистрация `drg_reg`): отказы до записи, дописывание ALL_TRIALS, остальные ключи CHECKPOINT побитно, N = 1098 / N_wide = 3953. Только копии во временном каталоге."""
from __future__ import annotations

import pytest
import s18_drg_helpers as H
import s18_drg_reg_checks as G

from models_v2.s18 import drg_reg as REG
from models_v2.s18 import drg_rule as R


@pytest.fixture(scope="module", autouse=True)
def guard():
    before = H.guard_snapshot()
    yield
    assert H.guard_snapshot() == before, "тесты изменили боевые CHECKPOINT / ALL_TRIALS / выходы RG"


def test_write_refusals_before_any_write(tmp_path):
    G.refusals(REG, tmp_path)


def test_write_appends_rows_keeps_other_keys_and_refuses_repeat(tmp_path):
    G.success(REG, tmp_path)


@pytest.mark.parametrize("name", sorted(G.VARIANTS))
def test_each_refusal_variant_names_a_reason(tmp_path, name):
    r = H.copy_reg_root(tmp_path)
    G.VARIANTS[name](r)
    with pytest.raises(SystemExit) as e:
        REG.register(r, now=G.NOW, write=True)
    assert str(e.value).startswith("RG:") or "REG.json" in str(e.value) or "ADMIT" in str(e.value) or "нет или кривой" in str(e.value)


def test_dry_run_writes_nothing_and_reports_admit(tmp_path):
    r = H.copy_reg_root(tmp_path)
    ps = R.Paths(r)
    before = (H.sha(ps.ckpt), H.sha(ps.trials))
    p = REG.register(r, now=G.NOW, write=False)
    assert p["admit"] == [] and p["key"]["n"] == 1098 and [x["id"] for x in p["rows"]] == list(R.IDS)
    ps.admit.unlink()
    p = REG.register(r, now=G.NOW, write=False)
    assert p["admit"] and (H.sha(ps.ckpt), H.sha(ps.trials)) == before
    H.must_refuse(lambda: REG.register(r, now=G.NOW, write=True), "write без ADMIT")
    assert (H.sha(ps.ckpt), H.sha(ps.trials)) == before


def test_cli_wrong_args_rc2():
    assert REG.main([]) == 2 and REG.main(["--x"]) == 2 and REG.main(["--dry-run", "--write"]) == 2


def test_n_constants_are_plan_not_rows_or_max(tmp_path):
    """N = 1091 + 4 + 3 и N_wide 3953 — константы плана; в копии максимум n по ключам (S.W15.*.eval) = 2198 и строк реестра ≠ 1095."""
    import json
    r = H.copy_reg_root(tmp_path)
    cp = json.loads(R.Paths(r).ckpt.read_text(encoding="utf-8"))
    assert max(v["n"] for v in cp.values() if isinstance(v, dict) and "n" in v) != 1098
    n_rows = len(R.Paths(r).trials.read_text(encoding="utf-8").splitlines()) - 1
    assert n_rows + 3 != 1098
    assert REG.register(r, now=G.NOW)["key"]["n"] == 1098
