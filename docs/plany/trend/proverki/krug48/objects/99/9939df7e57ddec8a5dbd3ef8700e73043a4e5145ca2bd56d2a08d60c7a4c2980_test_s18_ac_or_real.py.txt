"""AC-OR-T, тестировщик: реальные выходы листа AC-OR (O.G1, O.G2; S_AC_SPEC разд. 5.6): `S_AC_OR.csv`, ключ `S.AC.OR` в `docs/otchety/harj_x1/CHECKPOINT.json`, кэш `data/regen/harj_struct/AC/tune/`.
Всё только читается; sha (CSV, CHECKPOINT, реестр, кэш) до и после каждой проверки. Записи (`--write`, `--weak`) — отказы на боевых файлах и полный прогон на копии CHECKPOINT в tmp_path (звенья счёта подменены).
`--check` (воспроизведение ē_Б по кэшу миров, десятки секунд) — под `AC_SLOW=1`."""
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import s18_ac_or_helpers as H

SLOW = os.environ.get("AC_SLOW") == "1"
KEY = "S.AC.OR"


@pytest.fixture(autouse=True)
def _guard():
    yield
    H.restore()


def cp_real():
    return json.loads(H.CKPT.read_text(encoding="utf-8"))


def csv_dict():
    t = pd.read_csv(H.CSV, dtype=str, keep_default_na=False)
    return dict(zip(t["key"], t["value"]))


def cli(*args):
    return subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s18.ac_or", *args], cwd=str(H.ROOT), capture_output=True, text=True)


def test_key_exists_and_csv_sha_matches():
    import hashlib
    cp = cp_real()[KEY]
    assert hashlib.sha256(H.CSV.read_bytes()).hexdigest() == cp["csv_sha256"] and cp["reps"] == 16 and cp["seeds"] == [20261114, 271, 1]


def test_gfull_and_lower_bound_reproduce_from_csv_independently():
    """ḡ_full, нижняя 90 % (t = 1,753, ddof = 1) и о2.ok пересчитаны с нуля из 16 значений g_r CSV — независимой формулой, не `precheck`."""
    c, cp = csv_dict(), cp_real()[KEY]
    for role in H.ROLES:
        g = np.array([float(c["S.%s.g_r%d" % (role, r)]) for r in range(16)])
        m, s = g.mean(), np.sqrt(((g - g.mean()) ** 2).sum() / 15)
        lo = m - 1.753 * s / np.sqrt(16)
        assert cp["g_full"][role] == pytest.approx(m, rel=1e-12, abs=0) and cp["g_full_lo90"][role] == pytest.approx(lo, rel=1e-12, abs=0)
        assert float(c["S.%s.o2.g_full" % role]) == pytest.approx(m, rel=1e-12) and float(c["S.%s.o2.lo90" % role]) == pytest.approx(lo, rel=1e-12)
        assert cp["o2"][role] is bool(m > 0 and lo > 0) and c["S.%s.o2.ok" % role] == repr(bool(m > 0 and lo > 0))
        assert H.real()[0].precheck(g)["ok"] is cp["o2"][role]


def test_csv_theta_and_cache_equal_key_and_g():
    c, cp = csv_dict(), cp_real()[KEY]
    for role in H.ROLES:
        name = cp["scen"][role]["name"]
        z = np.load(H.CACHE / "tune" / ("or_%s.npz" % name), allow_pickle=False)
        assert [float(c["S.%s.theta_or.%d" % (role, i)]) for i in range(6)] == cp["theta_or"][role] == [float(v) for v in z["theta_or"]]
        assert [float(c["S.%s.g_r%d" % (role, r)]) for r in range(16)] == [float(v) for v in z["g"]]
        assert c["S.%s.theta_or.source" % role] == cp["o1"][role]["source"] == str(z["sel"])
        assert cp["o1"][role]["converged"] is bool(z["converged"]) and cp["scen"][role]["theta"] == [float(v) for v in z["th_star"]]
        assert int(z["bad_calls"]) == 0 and int(z["leaked"]) == 0                 # шум вне настроечного набора и чтение rv не зафиксированы при счёте


def test_verdict_is_derived_from_o1_o2_only():
    cp = cp_real()[KEY]
    pos = [r for r in ("mem", "int") if cp["o2"][r] and cp["o1"][r]["converged"]]
    assert (cp["verdict"] == "годен") == (len(pos) == 2) and csv_dict()["verdict"] == cp["verdict"]
    assert all(not cp["scen"][r]["replaced"] for r in H.ROLES) or cp["verdict"] in ("годен", "AC-DEC-0п")
    assert set(cp["attempts"]) == set(H.ROLES)


def test_weak_is_diagnostic_and_not_in_main_decision():
    cp = cp_real()[KEY]
    O, K = H.real()[:2]
    csv = csv_dict()
    assert not any("weak" in k for k in csv) and "weak" not in cp["attempts"] and set(cp["scen"]) == set(H.ROLES)
    if "weak" in cp:
        assert "диагностика" in cp["weak"]["status"] and "weak" not in cp["g_full"]
    asked = []
    orig = O.load_or

    def spy(name):
        asked.append(name)
        o = orig(name)
        return o
    O_load = O.load_or
    O.load_or = spy
    try:
        R = K._replay()
    finally:
        O.load_or = O_load
    assert not any("weak" in n for n in asked) and R["verdict"] == cp["verdict"] and not any("weak" in n for n in R["res"])


def test_check_pre_and_iso_cli_read_only():
    snap = H.snapshot()
    p = cli("--check-pre")
    assert p.returncode == 0 and p.stdout.startswith("O.G2: OK"), (p.stdout, p.stderr[-500:])
    assert H.snapshot() == snap, H.changed(snap, H.snapshot())
    if SLOW:                                                               # динамика --check-iso тяжёлая (θ_A на мире mem r = 0)
        q = cli("--check-iso")
        assert q.returncode == 0 and q.stdout.startswith("A.G1: OK"), (q.stdout, q.stderr[-500:])
        assert H.snapshot() == snap, H.changed(snap, H.snapshot())


def test_check_pre_catches_tampered_csv_sha_and_verdict(tmp_path, monkeypatch):
    """Мутанты O.G2 на копии: подмена verdict / o2 / csv_sha в ключе (боевой файл не трогается)."""
    O, K = H.real()[:2]
    cp = cp_real()[KEY]
    assert K.check_pre(None, cp) == []
    assert K.check_pre(None, dict(cp, verdict="AC-DEC-0п")) != []
    assert K.check_pre(None, dict(cp, o2=dict(cp["o2"], mem=not cp["o2"]["mem"]))) != []
    assert K.check_pre(None, dict(cp, csv_sha256="0" * 64)) != []
    assert K.check_pre(None, dict(cp, scen=dict(cp["scen"], mem=dict(cp["scen"]["mem"], name="mem_k0.25")))) != []


def test_write_refuses_when_key_present_and_changes_nothing():
    cp = cp_real()
    assert KEY in cp
    snap, K = H.snapshot(), H.real()[1]
    with pytest.raises(SystemExit, match="уже в CHECKPOINT"):
        K.write()
    assert H.snapshot() == snap
    p = cli("--write")                                                     # повторная запись из CLI — отказ, ничего не записано
    assert p.returncode != 0 and "уже в CHECKPOINT" in (p.stderr + p.stdout) and H.snapshot() == snap


def tmp_ckpt(monkeypatch, tmp_path, edit=None, raw=None):
    from models_v2.s18 import r_reg as RR
    cp = cp_real()
    for later in ("S.AC.TUNE", "S.AC.FREEZE", "S.AC.SYN", "S.AC.registered", "S.AC.eval"):      # состояние «до допуска»: тест не зависит от стадии боевого CHECKPOINT (№ 178)
        cp.pop(later, None)
    if edit:
        edit(cp)
    f = tmp_path / "CHECKPOINT.json"
    f.write_text(RR._dump(cp) if raw is None else raw, encoding="utf-8")
    monkeypatch.setattr(RR, "CKPT", f)
    return f, RR


def test_refuse_before_variants_on_copy(monkeypatch, tmp_path):
    K = H.real()[1]
    f, _ = tmp_ckpt(monkeypatch, tmp_path)
    with pytest.raises(SystemExit, match="уже в CHECKPOINT"):
        K._refuse_before()
    f, _ = tmp_ckpt(monkeypatch, tmp_path, lambda c: (c.pop(KEY), c.update({"S.AC.SYN": {"x": 1}})))
    with pytest.raises(SystemExit, match="S.AC.SYN"):
        K._refuse_before()
    f, RR = tmp_ckpt(monkeypatch, tmp_path, lambda c: c.pop(KEY))
    assert KEY not in K._refuse_before() and KEY not in json.loads(f.read_text(encoding="utf-8"))      # чистый ключ: отказа нет и записи нет
    tmp_ckpt(monkeypatch, tmp_path, lambda c: c.pop(KEY), raw=json.dumps(json.loads(f.read_text(encoding="utf-8"))))
    with pytest.raises(SystemExit, match="формат"):
        K._refuse_before()


def test_weak_refusals_and_full_run_on_copy_with_negative_g(monkeypatch, tmp_path):
    O, K, X = H.real()
    snap = H.snapshot()
    with pytest.raises(SystemExit):                                         # боевой ключ: подключ weak уже есть или нет — отказ либо запись; проверяем только, если weak уже записан
        if "weak" not in cp_real()[KEY]:
            pytest.skip("подключ weak ещё не записан в боевой ключ")
        X.weak()
    assert H.snapshot() == snap
    f, RR = tmp_ckpt(monkeypatch, tmp_path, lambda c: c.pop(KEY))
    with pytest.raises(SystemExit, match="нужен ключ"):
        X.weak()
    f, RR = tmp_ckpt(monkeypatch, tmp_path, lambda c: c.update({"S.AC.SYN": {"x": 1}}))
    with pytest.raises(SystemExit, match="нужен ключ"):
        X.weak()
    f, RR = tmp_ckpt(monkeypatch, tmp_path, lambda c: c[KEY].pop("weak", None))
    before = json.loads(f.read_text(encoding="utf-8"))
    bad = dict(name="weak", g=-np.ones(16), theta_or=np.zeros(6), th_star=np.array(O.AC.SCEN["weak"][0]), ea_A=np.ones(16), converged=True, bad_calls=0, leaked=0)
    monkeypatch.setattr(O, "theta_or", lambda task: bad)
    X.weak()
    after = json.loads(f.read_text(encoding="utf-8"))
    w = after[KEY].pop("weak")
    assert after == before and w["precheck_ok"] is False and "диагностика" in w["status"]       # основные поля и прочие ключи не изменились
    assert K.check_pre(None, after[KEY]) == [] and after[KEY]["verdict"] == cp_real()[KEY]["verdict"]       # «годен» от отрицательного g S-weak′ не зависит
    with pytest.raises(SystemExit, match="нужен ключ"):                                              # повторная запись weak — отказ
        X.weak()
    assert H.snapshot() == snap


@pytest.mark.skipif(not SLOW, reason="AC_SLOW=1: воспроизведение ē_Б всех кандидатов по кэшу миров")
def test_check_full_cli_ok_read_only_and_only_tune_set():
    snap = H.snapshot()
    p = cli("--check")
    assert p.returncode == 0 and p.stdout.startswith("O.G1: OK"), (p.stdout, p.stderr[-800:])
    assert H.snapshot() == snap


@pytest.mark.skipif(not SLOW, reason="AC_SLOW=1")
def test_check_in_process_touches_only_tune_noise_set(capsys):
    O, K = H.real()[:2]
    seen = []
    orig = O.AC.z_of
    O.AC.z_of = lambda s, r, k: (seen.append(s), orig(s, r, k))[1]
    try:
        rc = K.check()
    finally:
        O.AC.z_of = orig
    assert rc == 0 and seen and set(seen) == {"tune"} and capsys.readouterr().out.startswith("O.G1: OK") and not O.G.leaked()
