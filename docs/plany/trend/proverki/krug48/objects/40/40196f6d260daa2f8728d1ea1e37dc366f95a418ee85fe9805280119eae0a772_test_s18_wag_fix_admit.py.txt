"""W12-AG `wag-pos-fix-1`, тестировщик, условие (6): seeds, допуск `--admit` (отказы до расчёта, замок до первого расчёта, повтор — отказ, только чтение), `--pre` только читает.
Все допуски — на копиях в tmp_path (`admit(outd=tmp_path/…, pre=…)`, расчёт `syn` подменён заглушкой): боевые `FIX/ADMIT.*` не создаются, проверочные seeds 98500–98999 не вызываются (проверяется только отказ без флага).
`chk_*` принимают модуль `K` (честный `wag_fix_chk` или мутант) и бросают AssertionError — их используют и мутационные тесты."""
import json
import time

import pytest

import test_s18_wag_fix_common as H

CFG = dict(pos=(98150,), null=(98151,), simple=(98152,), mech=0)
GBAR = 0.0123


@pytest.fixture(autouse=True)
def _flag():
    yield
    H.real().set_valid_flag(False)


def stub(K, d, spec_sha=None, ok=True, moved=None, spec_text=None, with_tune=True):
    d.mkdir(parents=True, exist_ok=True)
    for p in d.glob("*"):
        p.unlink()
    F = H.real()
    (d / "SPEC.json").write_text(spec_text or json.dumps(F.SPEC, ensure_ascii=False, indent=1), encoding="utf-8")
    fs = {f: ("0" * 64 if f == moved else H.sha(H.ROOT / f)) for f in K.WORLD_FILES}
    if with_tune:
        (d / "TUNE.json").write_text(json.dumps({"v": "wag-fix-tune-1", "ok": ok, "spec_sha256": spec_sha or H.sha(d / "SPEC.json"), "g_bar": GBAR, "R_pos": 1, "sha256": {"files": fs}}), encoding="utf-8")


def tripwire(called):
    def pre():
        called.append(1)
        return {}
    return pre


def refused(K, d, what, **kw):
    """Допуск отказан до расчёта: SystemExit, `pre` не вызван, замок и результат не записаны."""
    stub(K, d, **kw)
    called = []
    with pytest.raises(SystemExit):
        K.admit(d, CFG, pre=tripwire(called))
    assert not called, "расчёт начат: %s" % what
    assert not (d / "ADMIT.lock").exists() and not (d / "ADMIT.json").exists(), "замок/результат записаны при отказе: %s" % what


def chk_refusals(K, tmp):
    refused(K, tmp / "a", "чужой sha TUNE.spec_sha256", spec_sha="1" * 64)
    refused(K, tmp / "b", "SPEC.json ≠ объявлению кода", spec_text=json.dumps(dict(H.real().SPEC, share="другая формула")))
    refused(K, tmp / "c", "настройка не годна", ok=False)
    refused(K, tmp / "d", "нет TUNE.json", with_tune=False)
    for i, f in enumerate(K.WORLD_FILES):
        refused(K, tmp / ("m%d" % i), "чужой sha кода %s" % f, moved=f)
    d = tmp / "e"
    stub(K, d)
    (d / "ADMIT.lock").write_text('{"v": "old"}', encoding="utf-8")
    called = []
    with pytest.raises(SystemExit):
        K.admit(d, CFG, pre=tripwire(called))
    assert not called and (d / "ADMIT.lock").read_text(encoding="utf-8") == '{"v": "old"}' and not (d / "ADMIT.json").exists(), "существующий замок"


def fake_syn(log, F):
    def syn(cfg, g_bar):
        log.append((g_bar, F._flag["valid"], cfg))
        return [], {"pos": {}, "secs": 0.0}
    return syn


def chk_lock_order_and_repeat(K, d, mp):
    F = H.real()
    stub(K, d)
    out, lock, log, order = d / "ADMIT.json", d / "ADMIT.lock", [], []
    mp.setattr(K, "syn", fake_syn(log, F))
    flags = []
    rc = K.admit(d, CFG, pre=lambda: order.append(lock.exists()) or flags.append(F._flag["valid"]) or {})
    assert rc == 0 and order == [True], "замок должен существовать к началу расчёта"
    assert flags == [False], "флаг проверочного набора не должен быть поднят до проверок `--pre`"
    assert log and log[0][0] == GBAR and log[0][1] is True, "ḡ из ключа настройки и флаг только внутри syn"
    assert F._flag["valid"] is False and log[0][2] == CFG
    rec, lk = json.loads(out.read_text(encoding="utf-8")), json.loads(lock.read_text(encoding="utf-8"))
    assert rec["admitted"] is True and rec["read_only"] is True and lk["g_bar"] == GBAR
    assert lk["spec_sha256"] == H.sha(d / "SPEC.json") and lk["tune_sha256"] == H.sha(d / "TUNE.json") and lk["seeds"]["pos"] == [98150, 98150]
    assert lock.stat().st_mtime <= out.stat().st_mtime and rec["spec_sha256"] == lk["spec_sha256"]
    before = out.read_text(encoding="utf-8")
    called = []
    with pytest.raises(SystemExit):
        K.admit(d, CFG, pre=tripwire(called))
    assert not called and out.read_text(encoding="utf-8") == before, "повтор при замке и результате"
    out.unlink()
    with pytest.raises(SystemExit):
        K.admit(d, CFG, pre=tripwire(called))
    assert not called and not out.exists(), "повтор при существующем замке"


def chk_exception_keeps_lock(K, d, mp):
    stub(K, d)

    def boom():
        raise RuntimeError("подложено")
    with pytest.raises(RuntimeError):
        K.admit(d, CFG, pre=boom)
    assert (d / "ADMIT.lock").exists() and not (d / "ADMIT.json").exists()
    assert H.real()._flag["valid"] is False
    with pytest.raises(SystemExit):
        K.admit(d, CFG, pre=lambda: {})


def chk_read_only_flag(K, d, mp):
    """Охраняемые файлы изменились между «до» и «после» (подложено) → допуск не принят, rc 1."""
    stub(K, d)
    seq = iter([{"x": "1"}, {"x": "2"}])
    mp.setattr(K, "snapshot", lambda skip=(): next(seq))
    mp.setattr(K, "syn", fake_syn([], H.real()))
    rc = K.admit(d, CFG, pre=lambda: {})
    rec = json.loads((d / "ADMIT.json").read_text(encoding="utf-8"))
    assert rc == 1 and rec["read_only"] is False and rec["admitted"] is False


def chk_failed_condition_not_admitted(K, d, mp):
    stub(K, d)
    mp.setattr(K, "syn", lambda cfg, g: (["A-NZ′: подложено"], {"pos": {}}))
    rc = K.admit(d, CFG, pre=lambda: {})
    rec = json.loads((d / "ADMIT.json").read_text(encoding="utf-8"))
    assert rc == 1 and rec["admitted"] is False and rec["fail"]["syn"]


def test_admit_refuses_before_any_calculation_and_writes_no_lock(tmp_path):
    chk_refusals(H.real_chk(), tmp_path)


def test_lock_precedes_first_calculation_repeat_refused_g_bar_from_key(tmp_path, monkeypatch):
    chk_lock_order_and_repeat(H.real_chk(), tmp_path / "x", monkeypatch)


def test_exception_in_the_middle_keeps_lock_and_blocks_repeat(tmp_path, monkeypatch):
    chk_exception_keeps_lock(H.real_chk(), tmp_path / "x", monkeypatch)


def test_changed_protected_files_make_read_only_false_and_not_admitted(tmp_path, monkeypatch):
    chk_read_only_flag(H.real_chk(), tmp_path / "x", monkeypatch)


def test_failed_condition_is_recorded_and_not_admitted(tmp_path, monkeypatch):
    chk_failed_condition_not_admitted(H.real_chk(), tmp_path / "x", monkeypatch)


def test_no_seed_outside_sets_or_old_or_valid_without_flag():
    F = H.real()
    for sd in (98500, 98501, 98999, 98450, 98400, 98499, 97999, 63100, 73200, 65000, 99000):
        n = len(F.CALLS)
        with pytest.raises(SystemExit):
            F.z_of(sd)
        assert len(F.CALLS) == n, "отказ не должен писать вызов шума: %d" % sd
    assert [F.seed_set(s) for s in (98000, 98199, 98200, 98299, 98300, 98399, 98500, 98999)] == ["dev", "dev", "proverka", "proverka", "tune", "tune", "valid", "valid"]
    assert not [c for c in F.CALLS if c[0] == "valid"]


def test_dev_seed_allowed_and_logged_and_flag_default_false():
    F = H.real()
    n = len(F.CALLS)
    z = F.z_of(98002)
    assert F.CALLS[n:] == [("dev", 98002)] and len(z) == 2198 and F._flag["valid"] is False and (z > 0).all()


W2F = "models_v2/s18/w1_reg_w2.py"


def legit_sha(K, mp, raw=None):
    """Прецедент № 193/195 (`test_s18_wq_ver.frozen_w2_ok`): `w1_reg_w2.py` — единственный файл, у которого законная строка новой волны (Wk, k ≥ 7, в `WAVE_TEAMS`) не краснит замороженную проверку: sha считается
    после среза строк волн; любая другая правка файла — sha текущего содержимого (красный). `raw` — подмена содержимого (мутант). Код `wag_fix_chk` не правится."""
    import test_s18_wq_ver as Q
    old = json.loads((K.AGD / "ADMIT.json").read_text(encoding="utf-8"))["sha256"]
    want = {**old["files"], **old["closure"]}[W2F]
    orig = K._sha

    def sha(p):
        if str(p).endswith(W2F):
            r = (H.ROOT / W2F).read_bytes() if raw is None else raw
            return want if Q.frozen_w2_ok(r, want) else H.hashlib.sha256(r).hexdigest()
        return orig(p)
    mp.setattr(K, "_sha", sha)


def test_pre_only_reads_main_prints_read_only_true_and_ok(capsys, monkeypatch):
    K = H.real_chk()
    legit_sha(K, monkeypatch)
    t0 = time.time()
    rc = K.main(["--pre", "seeds", "c5", "carry"])
    out = capsys.readouterr().out
    assert rc == 0 and "только чтение" in out and "равны: True" in out and "pre: ok" in out
    assert "seeds: ok" in out and "c5: ok" in out and "carry: ok" in out, out[-400:]
    assert time.time() - t0 < 120


def test_carry_catches_any_other_edit_of_w1_reg_w2_and_accepts_only_wave_rows(capsys, monkeypatch):
    """Мутанты: (а) посторонняя правка файла; (б) правка внутри строки `WAVE_TEAMS` кроме строки волны ≥ W7; (в) правка волны ≤ W6; (г) удалена строка волны W2 — carry красный. Честно: текущее дерево (с W13) и дерево без W13/W12-подстрок — зелёный."""
    K = H.real_chk()
    raw =(H.ROOT / W2F).read_bytes()
    s = raw.decode("utf-8")
    line = next(ln for ln in s.splitlines() if ln.startswith("WAVE_TEAMS = "))
    assert '"W13": ("GT",), "W14": ("IT",)' in line

    def carry(r):
        with monkeypatch.context() as mp:
            legit_sha(K, mp, r)
            rc = K.main(["--pre", "carry"])
        capsys.readouterr()
        return rc
    assert carry(raw) == 0
    assert carry((s + "\n# посторонний комментарий\n").encode("utf-8")) == 1
    assert carry(s.replace('"W3": "KLMN"', '"W3": "KLMX"').encode("utf-8")) == 1
    assert carry(s.replace('"W6": "Q"', '"W6": "QZ"').encode("utf-8")) == 1
    assert carry(s.replace('"W2": "GHIJ", ', "").encode("utf-8")) == 1
    assert carry(s.replace('W14": ("IT",)}', 'W14": ("IT",), "W15": ("ZZ",)}').encode("utf-8")) == 0, "ещё одна законная строка следующей волны"
    assert carry(s.replace("WAVE_TEAMS = {", "WAVE_TEAMS_X = {").encode("utf-8")) == 1


def test_snapshot_covers_fix_files_and_old_admit_and_detects_change(tmp_path, monkeypatch):
    K = H.real_chk()
    s = K.snapshot()
    keys = " ".join(s)
    assert "ADMIT.json" in keys and "SPEC.json" in keys and "rck.parquet" in keys and "w5g.parquet" in keys
    monkeypatch.setattr(K, "OUTD", tmp_path)
    (tmp_path / "X.txt").write_text("1", encoding="utf-8")
    a = K.snapshot()
    (tmp_path / "X.txt").write_text("2", encoding="utf-8")
    assert K.snapshot() != a and K.snapshot(("X.txt",)) == K.snapshot(("X.txt",))


def test_main_without_mode_prints_usage_and_rc2(capsys):
    assert H.real_chk().main([]) == 2
