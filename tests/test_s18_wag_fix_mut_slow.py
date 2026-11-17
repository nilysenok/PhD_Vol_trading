"""W12-AG `wag-pos-fix-1`, тестировщик: медленные мутации (WAG_FIX_SLOW=1; 15–120 с каждая) и полный `--lock-test` на копии.
- «Y будущей пары в состоянии дня d» (AC-M2): `generate` берёт слои от Y следующей пары — проверка причинности (`chk_pit`) обязана упасть (в т. ч. отказом «Пикар не сошёлся»);
- остановка Пикара по допуску (AC-M16): истина не побитно неподвижна — `chk_fixed` падает;
- честный `--lock-test` (`SCR` → tmp_path): замок до расчёта, повтор — отказ, отказы до расчёта; боевые `FIX/ADMIT.*` не создаются.
Seeds 98000/98001 и dev 98190–98192 (lock-test); проверочные не вызываются."""
import pytest

import test_s18_wag_fix_chk as C1
import test_s18_wag_fix_common as H

slow = pytest.mark.skipif(not H.SLOW, reason="WAG_FIX_SLOW=1")
LAYGEN = "L = lay(f * z, c)"
LEAD = "L = lay(np.r_[f[1:], f[-1]] * np.r_[z[1:], z[-1]], c)"


@slow
def test_mutation_y_of_next_pair_in_state_caught_by_causality_check(tmp_path):
    H.honest_gen()
    with H.mutant_fix([(LAYGEN, LEAD, 1)], tmp_path) as w:
        with pytest.raises((AssertionError, SystemExit)):
            C1.chk_pit(w, 1000, "x7")


@slow
def test_mutation_picard_stop_by_tolerance_not_bitwise_fixed_caught(tmp_path):
    with H.mutant_fix([("if (fn == f).all():", "if np.allclose(fn, f, rtol=1e-6, atol=0):", 1)], tmp_path) as w:
        with pytest.raises(AssertionError):
            C1.chk_fixed(w)


@slow
def test_lock_test_on_copy_ok_and_no_battle_admit_files(tmp_path, monkeypatch):
    K = H.real_chk()
    if (K.OUTD / "ADMIT.json").exists() or (K.OUTD / "ADMIT.lock").exists():
        pytest.skip("боевой допуск уже запущен координатором")
    monkeypatch.setattr(K, "SCR", tmp_path)
    assert K.lock_test() == []
    assert not (K.OUTD / "ADMIT.json").exists() and not (K.OUTD / "ADMIT.lock").exists()
