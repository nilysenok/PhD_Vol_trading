"""W12-AG `wag-pos-fix-1`, тестировщик: мутанты допуска `wag_fix_chk.admit` (замок, отказы до расчёта, ḡ из ключа, флаг проверочного набора, только чтение, статус) — каждый ловится проверкой `test_s18_wag_fix_admit.chk_*`.
Мутант — копия `wag_fix_chk.py` в tmp_path с точечной заменой (число вхождений проверяется); расчёт `syn` подменён заглушкой (проверочные seeds не вызываются, боевые `FIX/ADMIT.*` не создаются).
Честный модуль проходит те же проверки в `test_s18_wag_fix_admit.py`."""
import pytest

import test_s18_wag_fix_admit as A
import test_s18_wag_fix_common as H

LOCK_W = '(outd / "ADMIT.lock").write_text(json.dumps({"v": "wag-fix-lock-1"'
PRE = "bad = (pre or _pre)()"
M = {
    "repeat_allowed_with_existing_lock": ([("if out.exists() or lock.exists():", "if out.exists():", 1)], "refusals"),
    "foreign_tune_spec_sha_accepted": ([('if t.get("spec_sha256") != _sha(sp) or not t.get("ok"):', 'if not t.get("ok"):', 1)], "refusals"),
    "tune_not_ok_accepted": ([('if t.get("spec_sha256") != _sha(sp) or not t.get("ok"):', 'if t.get("spec_sha256") != _sha(sp):', 1)], "refusals"),
    "foreign_code_sha_accepted": ([('moved = [f for f in WORLD_FILES if t.get("sha256", {}).get("files", {}).get(f) != _sha(ROOT / f)]', "moved = []", 1)], "refusals"),
    "spec_different_from_code_declaration_accepted": ([("if not tp.exists() or not _spec_ok(sp):", "if not tp.exists():", 1)], "refusals"),
    "lock_not_written_before_calculation": ([(LOCK_W, LOCK_W.replace("ADMIT.lock", "ADMIT.lock.tmp"), 1)], "order"),
    "g_bar_not_from_tune_key": ([('syn(cfg, float(t["g_bar"]))', "syn(cfg, 1.0)", 1)], "order"),
    "valid_flag_not_reset_after_calculation": ([("finally:\n        F.set_valid_flag(False)\n    bad[\"syn\"] = b", "finally:\n        pass\n    bad[\"syn\"] = b", 1)], "order"),
    "valid_flag_raised_before_pre_checks": ([(PRE + "\n    F.set_valid_flag(True)", "F.set_valid_flag(True)\n    " + PRE, 1)], "order"),
    "lock_removed_on_exception_in_middle": ([(PRE, "try:\n        bad = (pre or _pre)()\n    except Exception:\n        lock.unlink()\n        raise", 1)], "exception"),
    "read_only_always_true": ([("ro = snapshot(skip) == before", "ro = True", 1)], "ro"),
    "failed_condition_still_admitted": ([('ok = ro and not any(bad.values())\n    rec = {"v": "wag-fix-admit-1"', 'ok = ro\n    rec = {"v": "wag-fix-admit-1"', 1)], "failed"),
}


def run(kind, K, tmp, mp):
    if kind == "refusals":
        return A.chk_refusals(K, tmp)
    d = tmp / "x"
    return dict(order=A.chk_lock_order_and_repeat, exception=A.chk_exception_keeps_lock, ro=A.chk_read_only_flag, failed=A.chk_failed_condition_not_admitted)[kind](K, d, mp)


def fails(kind, K, tmp, mp) -> bool:
    try:
        run(kind, K, tmp, mp)
    except BaseException as e:
        if isinstance(e, KeyboardInterrupt):
            raise
        return True
    return False


@pytest.fixture(autouse=True)
def _flag():
    yield
    H.real().set_valid_flag(False)


@pytest.mark.parametrize("name", sorted(M))
def test_admit_mutant_is_caught(tmp_path, monkeypatch, name):
    edits, kind = M[name]
    (tmp_path / "src").mkdir()
    with H.mutant_chk(edits, tmp_path / "src") as K:
        monkeypatch.setattr(K, "syn", A.fake_syn([], H.real()))
        assert fails(kind, K, tmp_path / "work", monkeypatch), name


def test_mutant_edits_hit_exactly_one_place_in_the_real_source():
    text = H.src("wag_fix_chk.py")
    for name, (edits, _) in M.items():
        for old, _new, cnt in edits:
            assert text.count(old) == cnt, (name, old)
