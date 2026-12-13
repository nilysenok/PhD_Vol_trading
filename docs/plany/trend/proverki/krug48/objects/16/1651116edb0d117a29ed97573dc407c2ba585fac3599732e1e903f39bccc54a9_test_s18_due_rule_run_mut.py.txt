"""UE, Т-А: мутанты процесса `due_rule` (CARD разд. 9 «процесс»: запись до отказа № 174, повторная запись иным содержимым, `--check` пишет № 123, сторож регистрации, CLI без `__main__` № 187).
Копии модуля в scratchpad `ut_a/`; каждый мутант обязан уронить сценарий `chk_*` из `test_s18_due_rule_run.py`, честный модуль — пройти."""
from __future__ import annotations

import pytest
import s18_due_helpers as H
import test_s18_due_rule_run as T

REQ_ADM = 'if ad.get("admitted") is not True:'
GUARD = 'if __name__ == "__main__":\n    sys.exit(main(sys.argv[1:]))'
BADRAISE = '    if bad:\n        raise SystemExit("UE: " + "; ".join(bad) + " — запись отказана до первой записи")'
MUT = {
    ("require_admitted_snyat", "require"): [(REQ_ADM, "if False:")],
    ("require_reg_sha_snyat", "require"): [(' and k.get("reg_sha256") == sha(ps.reg) and ps.reg.exists()', "")],
    ("require_ids_klyucha_snyaty", "require"): [('sorted(k.get("ids", [])) == sorted(IDS) and ', "")],
    ("require_net_proverki_reestra", "require"): [("miss = [i for i in IDS if i not in ids]", "miss = []")],
    ("require_admit_sha_snyat", "require"): [('elif isinstance(k, dict) and k.get("admit_sha256") != sha(ps.admit):', "elif False:")],
    ("run_bez_require", "require"): [("    ps = Paths(root)\n    require(ps)\n", "    ps = Paths(root)\n")],
    ("run_zapis_do_otkaza", "run"): [(BADRAISE, "    ps.out.mkdir(parents=True, exist_ok=True)\n    [fr[i].to_parquet(ps.series[i], index=False) for i in IDS if not ps.series[i].exists()]\n" + BADRAISE)],
    ("run_inoe_soderzhimoe_prinyato", "run"): [("return p.exists() and df.equals(pd.read_parquet(p))", "return p.exists()")],
    ("run_sklad_ne_sveryaetsya", "run"): [("if data is None or store is not None:", "if data is None:")],
    ("run_perezapis_sovpadayushchih", "ok"): [("new = [i for i in IDS if not ps.series[i].exists()]", "new = list(IDS)")],
    ("check_snimok_snyat", "check"): [('    return bad + (["проверка не только читает: %s изменён" % k for k, v in _snap(ps).items() if before[k] != v])', "    return bad")],
    ("check_pishet_v_katalog_vyhodov", "check"): [("    before, bad = _snap(ps), []\n", "    before, bad = _snap(ps), []\n    ps.out.mkdir(parents=True, exist_ok=True)\n    (ps.out / 'tmp.bak').write_bytes(b'x')\n")],
    ("check_pishet_v_korne_pustogo_kornya", "nest"): [("    before, bad = _snap(ps), []\n", "    before, bad = _snap(ps), []\n    ps.doc.mkdir(parents=True, exist_ok=True)\n")],
    ("check_vlozhenie_snyato", "nest"): [("] + _nest_bad(D)", "]")],
    ("check_chastichnye_ryady_ne_otkaz", "check"): [("if have and len(have) < len(IDS):", "if False:")],
    ("check_fajly_ne_sveryayutsya", "check"): [("if have and not _same(a[i], ps.series[i])", "if False")],
    ("cli_bez_main_guard", "cli"): [(GUARD, 'if False:\n    sys.exit(main(sys.argv[1:]))')],
    ("cli_oshibka_argumentov_rc0", "cli"): [('    print("использование: --run | --check")\n    return 2', '    print("использование: --run | --check")\n    return 0')],
}
SC = {"require": T.chk_require, "run": T.chk_run_refusals, "ok": T.chk_run_ok, "check": T.chk_check, "nest": T.chk_check_nest, "cli": T.chk_cli}


@pytest.fixture(scope="module", autouse=True)
def guard():
    before = H.guard_snapshot()
    yield
    assert H.guard_snapshot() == before


@pytest.mark.parametrize("sc", sorted(SC))
def test_honest_module_passes_scenario(sc, tmp_path):
    SC[sc](T.R, tmp_path)


@pytest.mark.parametrize("name,sc", sorted(MUT))
def test_process_mutant_caught(name, sc, tmp_path):
    M = H.mutant("due_rule", MUT[(name, sc)], name)
    with pytest.raises(H.CAUGHT):
        SC[sc](M, tmp_path)
