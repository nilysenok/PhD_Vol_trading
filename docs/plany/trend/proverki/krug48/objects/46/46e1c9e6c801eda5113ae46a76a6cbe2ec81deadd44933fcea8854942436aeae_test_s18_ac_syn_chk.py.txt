"""AC-SYN-T, тестировщик: проверки `ac_syn_chk` / `ac_syn_chk_b` (`--check`, `--check-pre`, `--check-freeze`, `--check-iso`, `--check-weak`; Y.G1, Y.G3, Y.G4, A.G2) — только читают (AC-M12) и ловят нарушения.
Честные проверки — на копии CHECKPOINT в tmp со стендом `s18_ac_syn_write_env` (FREEZE честный, S.AC.SYN записан `write` на FakePool); подмены — sha до/после, времена, сиды, z_of с аргументом сценария (AC-M27), S-weak′ со статусом «допуск» (AC-M26),
другой вид шума, S-weak′ вне R повторов (AC-M29). Боевые файлы не тронуты. Медленное (`ac_syn_chk.check_all` с пересчётом боевым путём) — под `AC_SLOW=1` и только после записи боевого `S.AC.SYN`."""
import hashlib
import json
import os

import numpy as np
import pytest

import s18_ac_syn_helpers as H
from s18_ac_syn_write_env import Env
from test_s18_ac_syn_write import closure  # noqa: F401  (фикстура)


@pytest.fixture(scope="module", autouse=True)
def _env():
    yield
    H.restore()


@pytest.fixture()
def st(tmp_path, monkeypatch, closure):  # noqa: F811
    S, K, B = H.syn(), H.syn_chk(), H._imp("ac_syn_chk_b", True)
    e = Env(tmp_path, monkeypatch, closure)
    e.patch(S)
    monkeypatch.setattr(K, "WATCH", [e.csv, e.ck, H.TRIALS])
    ac = tmp_path / "AC"
    ac.mkdir()
    (ac / "x.npz").write_bytes(b"1")
    monkeypatch.setattr(K, "AC_DIR", ac)
    real, calls = H.sha(H.CKPT), list(e.AC.CALLS)
    yield dict(S=S, K=K, B=B, e=e, ac=ac)
    e.AC.CALLS[:] = calls                       # `check_iso` оставляет ("valid", 1, "cal") в журнале CALLS (малый дефект автора): возвращаем, иначе ломает test_s18_ac_world (класс № 43/185)
    e.close()
    assert H.sha(H.CKPT) == real


def written(st):
    st["S"].write()
    return st


def test_check_pre_honest_and_mutants_Y_G1(st):
    assert st["B"].check_pre() == []
    cp = json.loads(st["e"].ck.read_text(encoding="utf-8"))
    for name, mut in {"нет OR": lambda c: c.pop("S.AC.OR"), "не годен": lambda c: c["S.AC.OR"].update(verdict="x"), "нет TUNE": lambda c: c.pop("S.AC.TUNE"),
                      "n1": lambda c: c["S.AC.TUNE"].update(n1_ok=False), "sha FREEZE": lambda c: c["S.AC.FREEZE"]["modules"].update({sorted(c["S.AC.FREEZE"]["modules"])[0]: "0" * 64}),
                      "нет FREEZE": lambda c: c.pop("S.AC.FREEZE"), "R FREEZE": lambda c: c["S.AC.FREEZE"].update(R=64)}.items():
        c = json.loads(json.dumps(cp))
        mut(c)
        st["e"].ck.write_text(st["e"].RR._dump(c), encoding="utf-8")
        bad = st["B"].check_pre()                          # замечание строкой в списке, без исключения
        assert bad and all(isinstance(b, str) for b in bad), "check_pre не поймал «%s»" % name
    st["e"].ck.write_text(st["e"].RR._dump(cp), encoding="utf-8")


def test_check_pre_catches_validation_seed_equal_to_tune_AC_M6(st, monkeypatch):
    monkeypatch.setattr(st["S"], "SEED", st["S"].AC.SEEDS["tune"])
    assert any("AC-M6" in b or "проверочный Z" in b for b in st["B"].check_pre())


def test_check_freeze_Y_G3_honest_and_tampered_sha_times(st):
    written(st)
    assert st["B"].check_freeze() == []
    cp = json.loads(st["e"].ck.read_text(encoding="utf-8"))
    base = json.dumps(cp)
    for name, mut in {"sha_before": lambda c: c["S.AC.SYN"]["sha_before"].update({sorted(c["S.AC.SYN"]["sha_before"])[0]: "1" * 64}),
                      "sha_after": lambda c: c["S.AC.SYN"]["sha_after"].update({sorted(c["S.AC.SYN"]["sha_after"])[0]: "2" * 64}),
                      "started_at ранний": lambda c: c["S.AC.SYN"].update(started_at="01.01.2020 00:00:00"), "FREEZE module": lambda c: c["S.AC.FREEZE"]["modules"].update({sorted(c["S.AC.FREEZE"]["modules"])[0]: "3" * 64})}.items():
        c = json.loads(base)
        mut(c)
        st["e"].ck.write_text(st["e"].RR._dump(c), encoding="utf-8")
        assert st["B"].check_freeze(), "check_freeze не поймал «%s»" % name


def test_check_weak_A_G2_A_G3_honest_and_mutants(st, monkeypatch):
    S, AC = st["S"], st["e"].AC
    assert st["B"].check_weak() == []
    written(st)
    assert st["B"].check_weak() == []
    monkeypatch.setitem(AC.SCEN, "weak", (AC.SCEN["weak"][0], "stress"))                      # AC-M27: другой вид шума у S-weak′
    assert st["B"].check_weak()
    monkeypatch.setitem(AC.SCEN, "weak", ((0.3, 0.3, 0.0, 0.0, 0.0, 0.0), "cal"))
    monkeypatch.setattr(AC, "z_of", lambda name, r, kind, scen=None: AC.IS.noise(np.random.default_rng(1), AC.N, kind))        # AC-M27: аргумент сценария
    assert st["B"].check_weak()
    monkeypatch.undo()
    St = H.syn()
    monkeypatch.setattr(St, "run", lambda R: [(s, r) for r in range(R) for s in ("mem", "int", "null")])                    # AC-M29: S-weak′ вне R повторов
    assert any("AC-M29" in b for b in st["B"].check_weak())


def test_check_weak_catches_weak_status_admission_AC_M26(st, monkeypatch):
    D = st["S"].D
    real = D.derive
    monkeypatch.setattr(D, "derive", lambda F, R, gd: [(k, v, "допуск" if k.startswith("Y.weak.") and k.endswith("share_e.mean") else s) for k, v, s in real(F, R, gd)])
    monkeypatch.setattr(st["S"], "derive", D.derive)
    assert st["K"].check_derive()


def test_check_derive_and_verdict_honest_and_AC_M4_mutants_caught_by_chk(st, tmp_path, monkeypatch):
    assert st["K"].check_derive() == [] and st["K"].check_verdict() == []
    from test_s18_ac_syn_mut import MUT
    for name in ("A_instead_of_B_mem", "A_instead_of_B_int", "weak_in_admitted", "weak_status_not_marked", "weak_status_admission"):
        m = H.mutant("ac_syn_der", MUT[name], tmp_path)
        monkeypatch.setattr(st["S"], "derive", m.derive)
        assert st["K"].check_derive(), "check_derive не поймал мутант %s" % name
        monkeypatch.undo()
        st["S"].derive = st["S"].D.derive


@pytest.mark.parametrize("target", ["csv", "ck", "tr", "ac_new", "ac_changed"])
def test_run_wrapper_fails_when_check_writes(st, target, capsys):
    e, K = st["e"], st["K"]
    e.csv.write_text("a,b\n")

    def writer():
        if target == "ac_new":
            (st["ac"] / "n.npz").write_bytes(b"2")
        elif target == "ac_changed":
            (st["ac"] / "x.npz").write_bytes(b"3")
        else:
            p = {"csv": e.csv, "ck": e.ck, "tr": H.TRIALS}[target]
            if target == "tr":
                return []                                                                    # боевой ALL_TRIALS не пишем; остальные цели проверяют сам `run`
            p.write_bytes(p.read_bytes() + b" ")
        return []
    rc = K.run(writer, "--x")
    assert (rc == 1) == (target != "tr") and K.run(lambda: [], "--x") == 0


def test_check_iso_Y_G4_honest_reads_only_and_leaves_flag_off(st):
    AC = st["e"].AC
    before = list(AC.CALLS)
    assert st["B"].check_iso() == [] and AC._flag["valid"] is False            # шпион z_of: сид [20261114, 271, 2, r], флаг возвращён
    assert AC.CALLS == before                                                  # журнал CALLS прежний (дефект 4 исправлен)
    assert st["K"].run(st["B"].check_iso, "--check-iso") == 0


def test_check_modes_exist_and_main_usage(st):
    S = st["S"]
    assert S.main(["--bogus"]) == 2 and S.main([]) == 2 and S.main(["--check-pre", "--check"]) == 2


@pytest.mark.skipif(os.environ.get("AC_SLOW") != "1", reason="AC_SLOW=1: боевой пересчёт — только после записи S.AC.SYN")
def test_slow_check_all_on_real_outputs_reads_only():
    K = H.syn_chk()
    if "S.AC.SYN" not in json.loads(H.CKPT.read_text(encoding="utf-8")):
        pytest.skip("боевой S.AC.SYN ещё не записан")
    h0 = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in K.WATCH + sorted(K.AC_DIR.rglob("*")) if p.is_file()}
    assert K.run(K.check_all, "--check") == 0
    assert {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in K.WATCH + sorted(K.AC_DIR.rglob("*")) if p.is_file()} == h0
