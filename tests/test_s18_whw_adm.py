"""W15-HW, `whw_adm`: эталон sha и единственный допуск (замок до расчёта, отказ до замка, № 174, 192), пороги условий допуска, seeds. Мутанты HW-A* — копии `whw_adm` в tmp.
Все пути — tmp (`fr`, `out`, `lock`); боевые FREEZE.json, ADMIT.* не создаются и не читаются на запись; `CK.closure` кэшируется один раз за сессию (sha входных файлов).
Seeds допуска (диапазон 95-тысяч, 4-я сотня) не вызываются: `admit` получает только seeds тестов 85400…85499."""
from __future__ import annotations

import json

import numpy as np
import pytest
import s18_whw_helpers as H

CK, SW, SY = H.CK, H.SW, H.SY
CFG = dict(null=(85400, 85401), eff=(85401,), prop=(85402,))
_CL = {}


@pytest.fixture(autouse=True)
def _closure_cache(monkeypatch):
    if "c" not in _CL:
        _CL["c"] = CK.closure()
    monkeypatch.setattr(CK, "closure", lambda: dict(_CL["c"]))


def _msg(f, *a, **k) -> str:
    try:
        f(*a, **k)
    except SystemExit as e:
        return str(e)
    return ""


def paths(tmp):
    d = tmp / "adm"
    d.mkdir(parents=True, exist_ok=True)
    return d / "FREEZE.json", d / "ADMIT.json", d / "ADMIT.lock"


def a_freeze_once(AD, tmp):
    fr, out, lock = paths(tmp)
    assert H.caught(AD.admit, CFG, out, lock, lambda: {}, fr), "допуск без эталона не отказан"
    assert not lock.exists() and not out.exists(), "без эталона записан замок или результат"
    assert AD.freeze(fr, out, lock) == 0
    j = json.loads(fr.read_text(encoding="utf-8"))
    assert j["v"] == "whw-freeze-1" and list(j["sha256"]["files"]) == CK.FILES_FIX and j["sha256"]["closure"]
    assert not AD.freeze_diff(fr)
    assert H.caught(AD.freeze, fr, out, lock), "повторный --freeze не отказан"
    fr2, out2, lock2 = paths(tmp / "b")
    out2.write_text("{}")
    assert H.caught(AD.freeze, fr2, out2, lock2), "--freeze при существующем ADMIT не отказан"
    assert not fr2.exists()


def a_freeze_refuses_before_write(AD, tmp):
    """Нет файла фиксации — отказ до записи эталона (№ 174)."""
    fr, out, lock = paths(tmp)
    old = list(CK.FILES_FIX)
    CK.FILES_FIX.append("models_v2/s18/whw_net_takogo_fajla.py")
    try:
        assert H.caught(AD.freeze, fr, out, lock), "эталон при отсутствующем файле не отказан"
    finally:
        CK.FILES_FIX[:] = old
    assert not fr.exists(), "эталон записан до отказа"


def a_lock_before_calc(AD, tmp):
    fr, out, lock = paths(tmp)
    AD.freeze(fr, out, lock)
    order = []
    rc = AD.admit(CFG, out, lock, lambda: order.append(lock.exists()) or {}, fr)
    assert order == [True], "замок не существовал к началу расчёта"
    rec, lk = json.loads(out.read_text(encoding="utf-8")), json.loads(lock.read_text(encoding="utf-8"))
    assert lk["v"] == "whw-lock-1" and rec["v"] == "whw-admit-1" and rec["seeds"]["null"] == [85400, 85401] and "closure" in lk["sha256"]
    assert lock.stat().st_mtime <= out.stat().st_mtime and rc in (0, 1) and rec["read_only"] is True
    calls = []
    for what in ("замок и результат", "только замок"):
        if what == "только замок":
            out.unlink()
        assert H.caught(AD.admit, CFG, out, lock, lambda: calls.append(1) or {}, fr), "повтор допуска не отказан (%s)" % what
        assert not calls, "расчёт начат при существующем: " + what
    assert lock.exists() and not out.exists()


def a_exception_keeps_lock(AD, tmp):
    fr, out, lock = paths(tmp)
    AD.freeze(fr, out, lock)

    def boom():
        raise RuntimeError("подложено")
    try:
        AD.admit(CFG, out, lock, boom, fr)
    except RuntimeError:
        pass
    assert lock.exists() and not out.exists(), "исключение в середине: замок снят или записан результат"
    calls = []
    assert H.caught(AD.admit, CFG, out, lock, lambda: calls.append(1) or {}, fr) and not calls


def a_sha_each_file(AD, tmp):
    """№ 192: каждый файл списка и каждый файл замыкания сверяются отдельно; слияние словарей маскирует подмену."""
    fr, out, lock = paths(tmp)
    AD.freeze(fr, out, lock)
    j0 = json.loads(fr.read_text(encoding="utf-8"))
    both = [k for k in CK.FILES_FIX if k in j0["sha256"]["closure"]]
    assert both, "нет файла, входящего и в список, и в замыкание — проверка слепа"
    cases = {"подмена sha файла списка (он же в замыкании)": lambda j: j["sha256"]["files"].__setitem__(both[0], "0" * 64),
             "подмена sha файла замыкания": lambda j: j["sha256"]["closure"].__setitem__(sorted(j["sha256"]["closure"])[0], "0" * 64),
             "файла замыкания нет в эталоне": lambda j: j["sha256"]["closure"].pop(sorted(j["sha256"]["closure"])[-1])}
    for name, f in cases.items():
        j = json.loads(fr.read_text(encoding="utf-8"))
        f(j)
        fx = fr.parent / "FREEZE_x.json"
        fx.write_text(json.dumps(j), encoding="utf-8")
        assert AD.freeze_diff(fx), name
        calls = []
        assert H.caught(AD.admit, CFG, out, lock, lambda: calls.append(1) or {}, fx), name
        assert not lock.exists() and not calls, "отказ после замка или после начала расчёта: " + name


def a_seeds(AD, tmp):
    if CK.ADMIT.exists() or CK.LOCK.exists():
        pytest.skip("боевой допуск уже существует — путь отказа по seeds недостижим")
    _, _, lock = paths(tmp)
    calls = []
    m = _msg(AD.admit, CFG, CK.ADMIT, lock, lambda: calls.append(1) or {}, tmp / "нет_эталона.json")      # боевой выход: эталона нет, записать нечего
    assert "seeds" in m, m
    assert not lock.exists() and not calls
    assert not AD._seeds_ok(CFG) and not AD._seeds_ok(dict(a=tuple(range(85400, 85480))))


class _R:
    pass


def _fake_run(kind):
    """kind: 'dear' — F = 1,3·W9 (дороже базы); 'w9' — F = W9; 'part' — доля 0,15 пути к оракулу; 'orc' — оракул."""
    def run(Ds, v, **kw):
        df = H.run(SW, Ds, v)[1]
        F0 = Ds["F0"]
        if kind == "dear":
            F = F0 * 1.3
        elif kind == "w9":
            F = F0.copy()
        else:
            o = np.log(SY.oracle(H.D(), "eff") / F0)
            F = F0 * np.exp((0.15 if kind == "part" else 1.0) * o)
        df = df.copy()
        df["F"], df["lnA"], df["Fl"], df["Fs"] = F, np.log(F / F0), 0.5 * F, 0.5 * F
        return df
    return run


def a_thresholds(AD, tmp, monkeypatch):
    assert (AD.B8_MAX, AD.NZ_MIN, AD.DEN_MIN, AD.N_B8) == (0.50, 0.40, 0.01, 5)      # объявлено в GATES / CARD до запуска
    monkeypatch.setattr(CK, "run", _fake_run("dear"))
    b8 = AD._null(dict(null=(85400, 85401)), {})
    assert any(b.startswith("A-B8 ") for b in b8) and any(b.startswith("A-B8w") for b in b8), "A-B8 / A-B8w не видят +30 % к цене"
    monkeypatch.setattr(CK, "run", _fake_run("w9"))
    assert not AD._null(dict(null=(85400, 85401)), {})
    for kind, nz in (("w9", True), ("part", True), ("orc", False)):
        monkeypatch.setattr(CK, "run", _fake_run(kind))
        b = AD._world(dict(eff=(85401,)), "eff", {})
        assert any(x.startswith("A-NZ") for x in b) == nz, (kind, b)
    assert not any(x.startswith("A-DEN") for x in b)


CHECKS = (a_freeze_once, a_freeze_refuses_before_write, a_lock_before_calc, a_exception_keeps_lock, a_sha_each_file, a_seeds)
DIFF = '        old, new = fr["sha256"][part], cur[part]'
LK = "    lock.write_text(json.dumps({"
PRE = "    bad = (pre or CK.pre)()\n"
SEED_OK = "    return [s for v in cfg.values() for s in v] == list(range(95" + "400, 95" + "480))"
MUTS = {
    "HW-A1_freeze_perezapisyvaetsya": ([("    if path.exists() or admit_out.exists() or admit_lock.exists():", "    if False:")], (a_freeze_once,)),
    "HW-A2_zamok_posle_rascheta": ([(LK, "    _later = lambda: lock.write_text(json.dumps({"), (PRE, PRE + "    _later()\n")], (a_lock_before_calc,)),
    "HW-A3_zamok_snyat_pri_isklyuchenii": ([(PRE, "    try:\n        bad = (pre or CK.pre)()\n    except BaseException:\n        lock.unlink()\n        raise\n")], (a_exception_keeps_lock,)),
    "HW-A4_sverka_slovarej_sliyaniem": ([(DIFF, '        old, new = {**fr["sha256"]["files"], **fr["sha256"]["closure"]}, {**cur["files"], **cur["closure"]}')], (a_sha_each_file,)),
    "HW-A5_lishnie_fajly_ne_vidny": ([('        bad += ["%s: %s нет в эталоне" % (part, k) for k in new if k not in old]', "        pass")], (a_sha_each_file,)),
    "HW-A6_sverka_sha_otklyuchena": ([("    moved = freeze_diff(freeze_path)", "    moved = []")], (a_sha_each_file, a_seeds)),
    "HW-A7_seeds_ne_proveryayutsya": ([("    if out == CK.ADMIT and not _seeds_ok(cfg):", "    if False:")], (a_seeds,)),
    "HW-A8_povtor_dopuska_razreshen": ([("    if out.exists() or lock.exists():", "    if False:")], (a_lock_before_calc, a_exception_keeps_lock)),
    "HW-A9_seeds_ok_vsegda_true": ([(SEED_OK, "    return True")], (a_seeds,)),
    "HW-A13_etalon_pishetsya_do_proverki_faylov": ([("    if miss:\n", "    path.write_text('{}')\n    if miss:\n")], (a_freeze_refuses_before_write,)),
    "HW-A14_otsutstvuyushchij_fajl_ne_otkazyvaet": ([("    if miss:\n", "    if False:\n")], (a_freeze_refuses_before_write,)),
}


def test_control_copy_is_clean(tmp_path):
    for i, c in enumerate(CHECKS):
        AD = H.load_copy(tmp_path, "whw_adm", [(DIFF, DIFF)], "ctl%d" % i)
        c(AD, tmp_path / ("t%d" % i))


def test_real_module_freeze_and_admit_in_tmp(tmp_path):
    for i, c in enumerate(CHECKS):
        c(H.AD, tmp_path / ("r%d" % i))               # боевой эталон тесты не пишут (сторож — test_s18_whw_zz_guard)


@pytest.mark.parametrize("mid", sorted(MUTS))
def test_mutant_is_caught(mid, tmp_path):
    pairs, checks = MUTS[mid]
    AD = H.load_copy(tmp_path, "whw_adm", pairs, "m")
    assert any(H.caught(c, AD, tmp_path / ("mt%d" % j)) for j, c in enumerate(checks)), mid


def test_thresholds_real(tmp_path, monkeypatch):
    a_thresholds(H.AD, tmp_path, monkeypatch)


def test_thresholds_control_copy(tmp_path, monkeypatch):
    a_thresholds(H.load_copy(tmp_path, "whw_adm", [(DIFF, DIFF)], "thc"), tmp_path, monkeypatch)


THR = {
    "HW-A10_B8_max_5": ("B8_MAX, NZ_MIN, DEN_MIN, N_B8 = 0.50, 0.40, 0.01, 5", "B8_MAX, NZ_MIN, DEN_MIN, N_B8 = 5.0, 0.40, 0.01, 5"),
    "HW-A11_NZ_min_020": ("B8_MAX, NZ_MIN, DEN_MIN, N_B8 = 0.50, 0.40, 0.01, 5", "B8_MAX, NZ_MIN, DEN_MIN, N_B8 = 0.50, 0.20, 0.01, 5"),
    "HW-A12_usloviya_B8_bez_sravneniya": ('            bad += [] if r["b8"] <= B8_MAX else ["A-B8 W15-HW1: %.3f %% > %.2f %%" % (r["b8"], B8_MAX)]', "            pass"),
    # `mv < m0` в A-NZ при q̄_W9 > q̄_orc (A-DEN) следует из доли ≥ 0,40 — снятие условия эквивалентно (не мутант).
}


@pytest.mark.parametrize("mid", sorted(THR))
def test_threshold_mutant_is_caught(mid, tmp_path, monkeypatch):
    AD = H.load_copy(tmp_path, "whw_adm", [THR[mid]], "th")
    assert H.caught(a_thresholds, AD, tmp_path, monkeypatch), mid
