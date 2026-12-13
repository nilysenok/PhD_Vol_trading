"""W15-HR, тестировщик: `whr_chk` (заморозка, замок, единственность допуска, «только чтение», условия допуска, seeds), `whr_pre` (проверки до фиксации, их сила и слепые места), точки входа CLI.
`_shas`, `P.snapshot`, `P.connected`, `syn` подменены управляемыми заглушками; пути FREEZE / ADMIT / LOCK — tmp_path (глобалы модуля); расчёт допуска не вызывается;
seeds допуска 95500…95569 только читаются как константы. Seeds тестов 85500…85599: PIT 85501, мир эффекта 85502 (проверки силы `--pre`)."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import s18_whr_helpers as H
from models_v2.s18 import whr_chk as C0
from models_v2.s18 import whr_pre as P0
from models_v2.s18 import wk_syn as KS

guard = H.guard
CAUGHT = H.CAUGHT + (ValueError, np.linalg.LinAlgError, IndexError, KeyError)
SHARED = "models_v2/s18/whr_graph.py"
_CL = lambda: {SHARED: "f" * 64, "models_v2/s18/wf_data.py": "c" * 64, "data/regen/rck.parquet": "s" * 64}  # noqa: E731


class Env:
    def __init__(self, C, mp, tmp):
        self.C, self.tmp = C, tmp
        self.files = {f: "f" * 64 for f in C.FILES_FIX}
        self.clos = _CL()
        self.snap, self.calls = {"reg": "1", "rck": "2"}, []
        self.out, self.lock, self.frz = tmp / "ADMIT.json", tmp / "ADMIT.lock", tmp / "FREEZE.json"
        mp.setattr(C, "_shas", lambda: {"files": dict(self.files), "closure": dict(self.clos)})
        mp.setattr(C, "ADMIT", self.out)
        mp.setattr(C, "LOCK", self.lock)
        mp.setattr(C, "FREEZE", self.frz)
        mp.setattr(C.P, "snapshot", lambda outd=None, skip=(): dict(self.snap))
        mp.setattr(C.P, "connected", lambda: True)
        mp.setattr(C.P, "run_pre", lambda names=None: self.calls.append(self.lock.exists()) or {})
        mp.setattr(C, "syn", lambda cfg: ([], {"null_hr1": {}, "eff_hr1": {}}))
        self.cfg = C.CFG["admit"]

    def pre(self, ret=None):
        return lambda: self.calls.append(self.lock.exists()) or ({} if ret is None else ret)

    def admit(self, pre="default"):
        return self.C.admit(self.cfg, self.out, self.lock, pre=self.pre() if pre == "default" else pre)


def a_no_freeze(C, mp, tmp):
    e = Env(C, mp, tmp)
    H.expect_refuse(lambda: e.admit(), "допуск без FREEZE")
    assert not e.lock.exists() and e.calls == [], "замок / расчёт при отказе (нет эталона)"


def a_tamper(C, mp, tmp):
    e = Env(C, mp, tmp)
    C.freeze(e.frz)
    for what, fn in (("файл", lambda: e.files.__setitem__(C.FILES_FIX[1], "x" * 64)), ("общий ключ файлов и замыкания", lambda: e.files.__setitem__(SHARED, "x" * 64)),
                     ("замыкание", lambda: e.clos.__setitem__("models_v2/s18/wf_data.py", "x" * 64)), ("вход", lambda: e.clos.__setitem__("data/regen/rck.parquet", "x" * 64))):
        fn()
        H.expect_refuse(lambda: e.admit(), "допуск при подмене: " + what)
        assert not e.lock.exists() and e.calls == [], "замок при подмене: " + what
        e.files, e.clos = {f: "f" * 64 for f in C.FILES_FIX}, _CL()
    rec = json.loads(e.frz.read_text(encoding="utf-8"))
    rec["sha256"]["files"][SHARED] = "0" * 64       # подмена в самом FREEZE по ключу, общему с замыканием (№ 192)
    e.frz.write_text(json.dumps(rec), encoding="utf-8")
    assert C.freeze_diff(e.frz), "подмена sha в FREEZE (ключ общий с замыканием) не замечена (№ 192)"
    H.expect_refuse(lambda: e.admit(), "допуск при подмене sha в FREEZE (общий ключ)")
    assert not e.lock.exists() and e.calls == [], "замок при подмене в FREEZE"


def a_freeze_format(C, mp, tmp):
    e = Env(C, mp, tmp)
    assert C.freeze_diff(e.frz)[0].startswith("нет "), "без эталона — не расхождение"
    C.freeze(e.frz)
    assert C.freeze_diff(e.frz) == [], "честный эталон расходится"
    rec = json.loads(e.frz.read_text(encoding="utf-8"))
    assert rec["v"] == "whr-freeze-1" and set(rec["sha256"]) == {"files", "closure"} and list(rec["sha256"]["files"]) == C.FILES_FIX, "формат FREEZE"
    e.clos["models_v2/s18/new_module.py"] = "n" * 64
    assert any("нет в эталоне" in b for b in C.freeze_diff(e.frz)), "новый модуль замыкания не замечен"


def a_order(C, mp, tmp):
    e = Env(C, mp, tmp)
    C.freeze(e.frz)
    assert e.admit() == 0 and e.calls == [True], "замок не существовал к началу расчёта: %s" % e.calls
    lk, r = json.loads(e.lock.read_text(encoding="utf-8")), json.loads(e.out.read_text(encoding="utf-8"))
    assert lk["v"] == "whr-lock-1" and r["v"] == "whr-admit-1" and r["admitted"] is True and r["read_only"] is True and r["fail"] == {}, "содержимое замка / результата"


def a_repeat(C, mp, tmp):
    e = Env(C, mp, tmp)
    C.freeze(e.frz)
    e.admit()
    n = len(e.calls)
    H.expect_refuse(lambda: e.admit(), "повтор при замке и результате")
    e.out.unlink()
    H.expect_refuse(lambda: e.admit(), "повтор при одном замке")
    assert len(e.calls) == n, "расчёт при повторе"


def a_exception(C, mp, tmp):
    e = Env(C, mp, tmp)
    C.freeze(e.frz)

    def boom():
        raise RuntimeError("подложено")
    with pytest.raises(RuntimeError):
        e.admit(pre=boom)
    assert e.lock.exists() and not e.out.exists(), "исключение: замок снят или записан результат"
    H.expect_refuse(lambda: e.admit(), "повтор после исключения")


def a_not_connected(C, mp, tmp):
    e = Env(C, mp, tmp)
    C.freeze(e.frz)
    mp.setattr(C.P, "connected", lambda: False)
    H.expect_refuse(lambda: e.admit(pre=None), "допуск без W15/HR в таблице волн")
    assert not e.lock.exists() and e.calls == [], "замок / расчёт без таблицы волн"


def a_readonly_flag(C, mp, tmp):
    e = Env(C, mp, tmp)
    C.freeze(e.frz)
    rc = e.admit(pre=lambda: e.snap.__setitem__("reg", "изменён") or {})
    r = json.loads(e.out.read_text(encoding="utf-8"))
    assert rc == 1 and r["read_only"] is False and r["admitted"] is False and "reg" in r["changed_files"], "запись в охраняемые файлы не снимает read_only / допуск"


def a_new_file_flag(C, mp, tmp):
    e = Env(C, mp, tmp)
    C.freeze(e.frz)
    rc = e.admit(pre=lambda: e.snap.__setitem__("новый файл", "1") or {})
    r = json.loads(e.out.read_text(encoding="utf-8"))
    assert rc == 1 and r["read_only"] is False and "новый файл" in r["changed_files"], "новый файл в охраняемой области не снимает read_only (объединение ключей, № 204 б)"


def a_fail_flag(C, mp, tmp):
    e = Env(C, mp, tmp)
    C.freeze(e.frz)
    rc = e.admit(pre=lambda: {"pit": ["подложено"]})
    r = json.loads(e.out.read_text(encoding="utf-8"))
    assert rc == 1 and r["admitted"] is False and "pit" in r["fail"], "красная проверка не снимает допуск"


def a_syn_fail(C, mp, tmp):
    e = Env(C, mp, tmp)
    C.freeze(e.frz)
    mp.setattr(C, "syn", lambda cfg: (["A-B8 подложено"], {}))
    rc = e.admit()
    r = json.loads(e.out.read_text(encoding="utf-8"))
    assert rc == 1 and r["admitted"] is False and r["fail"].get("syn"), "красное условие допуска не снимает допуск"


def a_freeze_once(C, mp, tmp):
    e = Env(C, mp, tmp)
    C.freeze(e.frz)
    H.expect_refuse(lambda: C.freeze(e.frz), "повторная заморозка")
    e.frz.unlink()
    e.lock.write_text("{}")
    H.expect_refuse(lambda: C.freeze(e.frz), "заморозка при существующем замке")
    assert not e.frz.exists(), "FREEZE записан при отказе"
    e.lock.unlink()
    e.files[C.FILES_FIX[0]] = "нет"
    H.expect_refuse(lambda: C.freeze(e.frz), "заморозка при отсутствующем файле фиксации")
    assert not e.frz.exists(), "FREEZE записан при отсутствующем файле"


def a_seeds_refused(C, mp, tmp):
    e = Env(C, mp, tmp)
    C.freeze(e.frz)
    for cfg in (C.CFG["smoke"], C.CFG["lock"]):
        e.cfg = cfg
        H.expect_refuse(lambda: e.admit(), "допуск на seeds разработки")
        assert not e.lock.exists() and e.calls == [], "замок при чужих seeds"


def _main_env(C, mp, tmp, touch):
    e = Env(C, mp, tmp)
    mp.setattr(C.P, "run_pre", lambda names=None: (e.snap.__setitem__("reg", "изменён") if touch else None) or {"a": []})
    return C.main(["--pre"])


def a_main_readonly(C, mp, tmp):
    assert _main_env(C, mp, tmp, True) == 1, "--pre, изменивший охраняемые файлы, вернул rc 0 (№ 123)"


def a_main_clean(C, mp, tmp):
    assert _main_env(C, mp, tmp, False) == 0, "честный --pre без записи вернул не 0"


def a_check(C, mp, tmp):
    e = Env(C, mp, tmp)
    mp.setattr(C.freeze_diff, "__defaults__", (e.frz,))      # умолчание `path=FREEZE` связано при определении функции (№ 204 в): подменяем явно
    assert C.check() == 1, "--check без FREEZE вернул 0"
    C.freeze(e.frz)
    assert C.check() == 0, "--check честной фиксации вернул не 0"
    e.files[C.FILES_FIX[2]] = "x" * 64
    assert C.check() == 1, "--check при подмене файла вернул 0"
    assert sorted(p.name for p in tmp.iterdir()) == ["FREEZE.json"], "--check записал файл (№ 123)"


def a_seeds(C, mp, tmp):
    r = lambda t: (t[0], t[-1], len(t))  # noqa: E731
    A, S, L = C.CFG["admit"], C.CFG["smoke"], C.CFG["lock"]
    assert [r(A[k]) for k in ("null", "eff")] == [(95500, 95549, 50), (95550, 95569, 20)], "допуск: диапазоны SEEDS.md"
    assert [r(S[k]) for k in ("null", "eff")] == [(84510, 84559, 50), (84560, 84579, 20)], "smoke: диапазоны"
    assert [r(L[k]) for k in ("null", "eff")] == [(84580, 84584, 5), (84585, 84586, 2)], "lock: диапазоны"
    sets = [set(c[k]) for c in (A, S, L) for k in c]
    assert sum(map(len, sets)) == len(set().union(*sets)), "seeds допуска / smoke / lock пересекаются"
    adm = set().union(*[set(A[k]) for k in A])
    assert not adm & set(range(84500, 84600)) and not adm & set(range(85500, 85600)) and adm <= set(range(95500, 95600)), "допуск пересекает разработку / тесты"
    assert C._seeds_ok(A) and not C._seeds_ok(S) and not C._seeds_ok(L), "проверка seeds допуска"
    assert (C.SY.PRE_NULL, C.SY.PRE_EFF, C.SY.PRE_PIT) == (84500, 84501, 84502), "seeds проверок --pre"


def a_files_fix(C, mp, tmp):
    need = {"models_v2/s18/whr_%s.py" % m for m in ("graph", "walk", "syn", "pre", "chk")} | {"docs/otchety/harj_struct/W15/HR/%s" % f for f in ("CARD.md", "DIFF.md", "REG.json", "SEEDS.md", "RISKS.md", "GATES.md")}
    assert need <= set(C.FILES_FIX), "заморозка не охватывает модули / документы: %s" % sorted(need - set(C.FILES_FIX))
    assert C.P.ROLES == {"W15-HR1": "main", "W15-HRk": "abl"}, "роли (HRk — abl, контроль)"
    assert (C.B8_MAX, C.NZ_MIN, C.SH_MIN, C.SD_MIN, C.DEN_MIN, C.N_B8) == (0.50, 0.40, 0.50, 0.25, 0.002, 5), "пороги условий допуска"
    assert C.MAIN == "hr1"


# ---- условия допуска на управляемой синтетике (малый мир, расчёт стенда без реального склада)
def _F_for_cost(pct, rv=2.0):
    """F при F⁰ = 1 такое, что 100·(QLIKE(rv, F)/QLIKE(rv, 1) − 1) = pct (F < 1: QLIKE убывает)."""
    q = lambda s: rv / s + np.log(s) - np.log(rv) - 1.0  # noqa: E731
    lo, hi, tgt = 0.05, 1.0, q(1.0) * (1 + pct / 100)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if q(mid) > tgt else (lo, mid)
    return 0.5 * (lo + hi)


def _null_run(C, mp, costs, n_seeds=10):
    """costs(i, v) -> pct; i — номер реализации нуля."""
    n = 12
    st = {"i": -1, "rv": 2.0}
    mp.setattr(C.P, "frame", lambda: {"F0": np.ones(n)})

    def nul(D, sd):
        st["i"] = list(range(n_seeds)).index(sd)
        return np.full(n, st["rv"])
    mp.setattr(C.SY, "null", nul)
    mp.setattr(C.WW, "walk", lambda Ds, v, pool=None: v)
    mp.setattr(C.WW, "assemble", lambda Ds, v, parts: pd.DataFrame({"F": np.full(n, _F_for_cost(costs(st["i"], v))), "active": np.ones(n, bool), "masked": np.zeros(n, bool)}))
    res = {}
    return C._null({"null": tuple(range(n_seeds))}, res), res


def a_null_b8(C, mp, tmp):
    bad, res = _null_run(C, mp, lambda i, v: (0.9 if i < 5 else 0.0) if v == "hr1" else 0.0)
    assert any("A-B8 " in b for b in bad) and abs(res["null_hr1"]["b8"] - 0.9) < 1e-6, "A-B8: первые 5 > 0,50 не отказаны"


def a_null_b8w(C, mp, tmp):
    bad, res = _null_run(C, mp, lambda i, v: (0.0 if i < 5 else 1.2) if v == "hr1" else 0.0)
    assert any("A-B8w" in b for b in bad) and not any("A-B8 " in b for b in bad), "A-B8w: среднее по 10 > 0,50 не отказано"


def a_null_ref_only(C, mp, tmp):
    assert _null_run(C, mp, lambda i, v: 5.0 if v != "hr1" else 0.0)[0] == [], "справочный ряд HRk влияет на допуск"
    assert _null_run(C, mp, lambda i, v: 0.1)[0] == [], "честный нуль отказан"


def a_world(C, mp, tmp):
    n = 400
    rng = np.random.default_rng(H.SEED_EFF + 3)
    F0 = np.exp(rng.normal(0, 0.2, n))
    g = 0.12 * rng.normal(0, 1, n)
    g[:30] = 0.0
    mask = np.zeros(n, bool)
    mask[:30] = True
    D = {"F0": F0, "mask_hr": mask, "delta": rng.normal(0, 1, n), "k1": rng.normal(0, 1, n)}
    noise = {sd: np.exp(rng.normal(0, 0.5, n)) for sd in (85502, 85503, 85504)}
    sc = {"hr1": 0.1, "hrk": 1.0}
    mp.setattr(C.P, "frame", lambda: D)
    mp.setattr(C.SY, "g_eff", lambda D_: g)
    mp.setattr(C.SY, "oracle", lambda D_: F0 * np.exp(g))
    mp.setattr(C.SY, "AMP", 0.10)
    mp.setattr(C.SY, "eff", lambda D_, sd: F0 * np.exp(g) * noise[sd])
    mp.setattr(C.WW, "walk", lambda Ds, v, pool=None: v)
    mp.setattr(C.WW, "assemble", lambda Ds, v, parts: pd.DataFrame({"F": F0 * np.exp(sc[v] * g), "lnA": sc[v] * g, "active": np.ones(n, bool), "masked": mask}))
    cfg, res = {"eff": (85502, 85503, 85504)}, {}
    bad = C._eff(cfg, res)
    a = ~mask
    qs = lambda f: np.mean([KS.qlike((F0 * np.exp(g) * noise[s])[a], f[a]) for s in cfg["eff"]])  # noqa: E731
    q0, qo, qv = qs(F0), qs(F0 * np.exp(g)), qs(F0 * np.exp(0.1 * g))
    assert abs(res["eff_hr1"]["share"] - (q0 - qv) / (q0 - qo)) < 1e-9, "доля ≠ (q_W9 − q)/(q_W9 − q_orc)"
    assert 0.0 < res["eff_hr1"]["share"] < 0.4, "стенд: доля слабого эффекта должна быть < 0,4"
    assert any("A-NZ" in b for b in bad) and any("A-SH" in b for b in bad), "A-NZ / A-SH не отказаны при слабом эффекте HR1 (при сильном контроле)"
    sc["hr1"] = 0.28
    assert any("A-SH" in b for b in C._eff(cfg, {})), "A-SH: R²_shape < 0,50 не отказан"
    sc["hr1"] = 1.0
    assert C._eff(cfg, {}) == [], "полный оракул отказан"
    mp.setattr(C.SY, "g_eff", lambda D_: 0.002 * g)
    mp.setattr(C.SY, "oracle", lambda D_: F0 * np.exp(0.002 * g))
    assert any("знаменатель" in b for b in C._eff(cfg, {})), "A-NZ: знаменатель < 0,002 не отказан"


def a_finite(C, mp, tmp):
    _null_run(C, mp, lambda i, v: 0.1)
    n = 12
    mp.setattr(C.WW, "assemble", lambda Ds, v, parts: pd.DataFrame({"F": np.r_[np.nan, np.ones(n - 1)], "active": np.ones(n, bool), "masked": np.zeros(n, bool)}))
    assert any("A-F" in b for b in C._null({"null": (0, 1)}, {})), "A-F: F с NaN не отказан"


def a_lock_test(C, mp, tmp):
    (tmp / "e").mkdir()
    e = Env(C, mp, tmp / "e")
    assert e.calls == []
    mp.setattr(C, "SCR", tmp / "scr")
    mp.setattr(C, "_shas", lambda: {"files": {"models_v2/s18/whr_walk.py": "1"}, "closure": {"models_v2/s18/whr_walk.py": "1"}})
    assert C.lock_test() == [], "честный --lock-test красный"


HONEST = [a_no_freeze, a_tamper, a_freeze_format, a_order, a_repeat, a_exception, a_not_connected, a_readonly_flag, a_new_file_flag, a_fail_flag, a_syn_fail, a_freeze_once,
          a_seeds_refused, a_main_readonly, a_main_clean, a_check, a_seeds, a_files_fix, a_null_b8, a_null_b8w, a_null_ref_only, a_world, a_finite]
_FD = '    cur, bad = _shas(), []\n'
_MAIN_NULL = 'main = v == MAIN\n        print("%s %s: B8'
MUT = {
    "TC-m01_dopusk_bez_FREEZE": ([("        moved = freeze_diff(FREEZE)\n        if moved:", "        moved = []\n        if moved:")], a_no_freeze),
    "TC-m02_sverka_ne_vklyuchaet_files": ([('for part in ("files", "closure")', 'for part in ("closure",)')], a_tamper),
    "TC-m03_sverka_obedinyonnym_slovarem_192": ([(_FD, _FD + '    fr["sha256"] = {"files": {**fr["sha256"]["files"], **fr["sha256"]["closure"]}, "closure": {}}\n    cur = {"files": {**cur["files"], **cur["closure"]}, "closure": {}}\n')], a_tamper),
    "TC-m04_net_ehtalona_ne_raskhozhdenie": ([('return ["нет %s (эталон пишет `--freeze` при фиксации)" % path.name]', "return []")], a_freeze_format),
    "TC-m05_zamok_posle_rascheta": ([('    lock.write_text(json.dumps({"v": "whr-lock-1"', '    (lambda *a, **k: 0)(json.dumps({"v": "whr-lock-1"'), ("    bad = (pre or P.run_pre)()\n", '    bad = (pre or P.run_pre)()\n    lock.write_text("{}")\n')], a_order),
    "TC-m06_povtor_dopuska_razreshyon": ([('    if out.exists() or lock.exists():\n        raise SystemExit("%s или %s уже есть', '    if False:\n        raise SystemExit("%s или %s уже есть')], a_repeat),
    "TC-m07_isklyuchenie_snimaet_zamok": ([("    bad = (pre or P.run_pre)()\n", "    try:\n        bad = (pre or P.run_pre)()\n    except BaseException:\n        lock.unlink()\n        raise\n")], a_exception),
    "TC-m08_bez_tablitsy_voln": ([("    if pre is None and not P.connected():", "    if False:")], a_not_connected),
    "TC-m09_read_only_vsegda": ([("    changed = sorted(f for f in set(before) | set(after) if before.get(f) != after.get(f))", "    changed = []")], a_readonly_flag),
    "TC-m10_snimok_tolko_po_klyucham_do": ([("    changed = sorted(f for f in set(before) | set(after) if before.get(f) != after.get(f))", "    changed = sorted(f for f in before if before.get(f) != after.get(f))")], a_new_file_flag),
    "TC-m11_krasnoe_ne_snimaet_dopusk": ([("    ok = not changed and not any(bad.values())", "    ok = not changed")], a_fail_flag),
    "TC-m12_syn_ne_uchityvaetsya": ([('    bad["syn"] = b\n', '    bad["syn"] = []\n')], a_syn_fail),
    "TC-m13_zamorozka_perezapisyvaetsya": ([("    if path.exists() or ADMIT.exists() or LOCK.exists():", "    if False:")], a_freeze_once),
    "TC-m14_seeds_dopuska_ne_proveryayutsya": ([("        if not _seeds_ok(cfg):", "        if False:")], a_seeds_refused),
    "TC-m15_main_ro_vsegda": ([("    ro = P.snapshot() == before", "    ro = True")], a_main_readonly),
    "TC-m16_check_vsegda_0": ([('    return 1 if bad else 0\n\n\ndef main', "    return 0\n\n\ndef main")], a_check),
    "TC-m17_seeds_dopuska_v_razrabotke": ([('admit": dict(null=_R(95500, 95550)', 'admit": dict(null=_R(84500, 84550)')], a_seeds),
    "TC-m18_seeds_dopuska_v_testah": ([("eff=_R(95550, 95570)", "eff=_R(85550, 85570)")], a_seeds),
    "TC-m19_zamorozka_bez_walk": ([('"models_v2/s18/whr_%s.py" % m for m in ("graph", "walk", "syn", "pre", "chk")', '"models_v2/s18/whr_%s.py" % m for m in ("graph", "syn", "pre", "chk")')], a_files_fix),
    "TC-m20_porog_B8_1_5": ([("B8_MAX, NZ_MIN, SH_MIN, SD_MIN, DEN_MIN, N_B8 = 0.50,", "B8_MAX, NZ_MIN, SH_MIN, SD_MIN, DEN_MIN, N_B8 = 1.50,")], a_null_b8),
    "TC-m21_B8_po_vsem": ([("b8=float(c[:nb].mean())", "b8=float(c.mean())")], a_null_b8),
    "TC-m22_B8w_snyat": ([('bad += [] if r["mean_all"] <= B8_MAX else', 'bad += [] if True else')], a_null_b8w),
    "TC-m23_uslovie_na_kontrole": ([(_MAIN_NULL, 'main = v == "hrk"\n        print("%s %s: B8')], a_null_ref_only),
    "TC-m24_porog_NZ_005": ([("B8_MAX, NZ_MIN, SH_MIN, SD_MIN, DEN_MIN, N_B8 = 0.50, 0.40,", "B8_MAX, NZ_MIN, SH_MIN, SD_MIN, DEN_MIN, N_B8 = 0.50, 0.05,")], a_world),
    "TC-m25_porog_SH_minus": ([("0.40, 0.50, 0.25, 0.002", "0.40, -1.0, 0.25, 0.002")], a_world),
    "TC-m26_dolya_bez_znamenatelya_orakula": ([("share=(m0 - mv) / den", "share=(m0 - mv) / m0")], a_world),
    "TC-m27_uslovie_eff_na_drugom_ryade": ([('main = v == MAIN\n        print("%s %s: доля', 'main = v == "hrk"\n        print("%s %s: доля')], a_world),
    "TC-m28_znamenatel_ne_proveryaetsya": ([('bad += [] if den >= DEN_MIN else', 'bad += [] if True else')], a_world),
    "TC-m29_A_F_snyat_v_nule": ([('bad += [] if np.isfinite(Fv).all() and (Fv > 0).all() else ["A-F %s: F не конечен или ≤ 0 (нуль', 'bad += [] if True else ["A-F %s: F не конечен или ≤ 0 (нуль')], a_finite),
    "TC-m30_lock_test_zamok_posle_rascheta": ([('    lock.write_text(json.dumps({"v": "whr-lock-1"', '    (lambda *a, **k: 0)(json.dumps({"v": "whr-lock-1"'), ("    bad = (pre or P.run_pre)()\n", '    bad = (pre or P.run_pre)()\n    lock.write_text("{}")\n')], a_lock_test),
    "TC-m31_lock_test_isklyuchenie_snimaet_zamok": ([("    bad = (pre or P.run_pre)()\n", "    try:\n        bad = (pre or P.run_pre)()\n    except BaseException:\n        lock.unlink()\n        raise\n")], a_lock_test),
}


@pytest.mark.parametrize("c", HONEST + [a_lock_test], ids=lambda f: f.__name__)
def test_honest_chk(tmp_path, monkeypatch, c):
    c(C0, monkeypatch, tmp_path)


def test_control_copy_clean(tmp_path, monkeypatch):
    C = H.mutant(tmp_path, "whr_chk", [], "ctl")
    for c in HONEST + [a_lock_test]:
        (tmp_path / c.__name__).mkdir(parents=True)
        with monkeypatch.context() as mp:
            c(C, mp, tmp_path / c.__name__)


@pytest.mark.parametrize("k", list(MUT), ids=list(MUT))
def test_chk_mutant_caught(tmp_path, monkeypatch, k):
    pairs, check = MUT[k]
    C = H.mutant(tmp_path, "whr_chk", pairs)
    with pytest.raises(CAUGHT):
        check(C, monkeypatch, tmp_path)


# ---------------------------------------------------------------- whr_pre: честные проверки и их сила
def test_pre_checks_honest_on_real_path():
    """Все проверки `--pre` на рабочем пути (синтетика над W9, rv = NaN; seeds разработки 84500…84502 внутри `--pre`): пусты."""
    out = P0.run_pre()
    assert all(not v for v in out.values()) and set(out) == set(P0.CHECKS), {k: v for k, v in out.items() if v}


def _pre_with(tmp_path, walk=(), graph=()):
    P = H.mutant(tmp_path, "whr_pre", [])
    if walk:
        P.WW = H.mutant(tmp_path, "whr_walk", walk, "w")
    if graph:
        P.GR = H.graph_mutant(tmp_path, graph, "g")
    P._C.clear()
    return P


_PL = 'pool = pool or (lambda a: RL.pool_of("CK", None, x, a))'
_GD = '        if len(P) and D["tp"][P].max() > D["d"][a]:\n            raise SystemExit("пул содержит пару с t⁺ > D — отказ")\n'
_STD = '    XT, XR = M.std(u[T][:, None], u[R[okR]][:, None])\n'
_FIN = "    lnA[okR], m, nclip = SM.final(hT, hR)\n"


@pytest.mark.parametrize("name,kw,check", [
    ("standartizaciya_T_i_R", dict(walk=[(_STD, "    _Z = np.r_[u[T], u[R[okR]]]\n    XT, XR = M.std(_Z[:, None], _Z[:, None])\n    XT, XR = XT[:len(T)], XR[len(T):]\n")]), "k_pit"),
    ("storozh_pula_snyat", dict(walk=[(_GD, "")]), "k_pit"),
    ("pul_sleduyushchego_mesyaca", dict(walk=[(_PL, 'pool = pool or (lambda a: RL.pool_of("CK", None, x, min(a + 25, len(x) - 1)))'), (_GD, "")]), "k_pit"),
    ("pul_W1A_zakryto_plus_1", dict(graph=[('    return RL.pool_of("CK", ctx.D, ctx.x, a)', '    return RL.pool_of("CK", ctx.D, ctx.x, min(a + 25, len(ctx.x) - 1))')]), "k_pit"),
    ("kT_primenyon", dict(walk=[(_FIN, _FIN + "    lnA[okR] += 0.05\n")]), "k_level"),
    ("mutant_a_clip_h_minus_mean", dict(walk=[(_FIN, "    lnA[okR], m, nclip = np.clip(hR - hT.mean(), (hT - hT.mean()).min(), (hT - hT.mean()).max()), float(hT.mean()), 0\n")]), "k_level"),
    ("neytralnaya_tochka", dict(walk=[("F = np.where(done, F0 * np.exp(lnA), F0)", "F = np.where(done, F0 * np.exp(lnA), F0 * (1 + 1e-12))")]), "k_nest"),
    ("maska_ne_W9", dict(walk=[('mask_hr=D["masks"]["main"].copy()', 'mask_hr=np.zeros_like(D["masks"]["main"])')]), "k_inputs"),
    pytest.param("z1_RV_tplus_v_kopii", dict(graph=[('        return A["rvd"], A["D9"]["Z"]["har"][:, 0]', '        return A["rvd"], np.r_[A["D9"]["Z"]["har"][1:, 0], A["D9"]["Z"]["har"][-1, 0]]')]), "k_pit",
                 marks=pytest.mark.xfail(strict=True, reason="слепое место `--pre` (D-2): `_over` подменяет z1 явно через `over`, сдвиг z1′ в `anchor` PIT-проверкой копии не виден; ловится известным ответом test_s18_whr_graph::GM19")),
], ids=lambda v: v if isinstance(v, str) else "")
def test_pre_power(tmp_path, name, kw, check):
    """`--pre` обязан краснеть на мутантах прохода и копии (мутант z1′ с RV t⁺ — известное слепое место PIT-проверки копии, xfail strict)."""
    P = _pre_with(tmp_path, **kw)
    assert getattr(P, check)(), "whr_pre.%s не заметил мутанта «%s»" % (check, name)


def test_pre_reg_roles_and_card_sha(tmp_path):
    p = H.mutant(tmp_path, "whr_pre", [('ROLES = {"W15-HR1": "main", "W15-HRk": "abl"}', 'ROLES = {"W15-HR1": "main", "W15-HRk": "ctrl"}')])
    assert p.k_reg() != [], "k_reg не заметил, что ROLES ≠ REG.json (HRk должен быть abl)"
    assert P0.k_reg() == [], "честный REG.json отказан"
    r = json.loads((H.HRD / "REG.json").read_text(encoding="utf-8"))
    assert {x["id"]: (x.get("role", "main"), x.get("kind")) for x in r["rows"]}["W15-HRk"] == ("abl", "retrain")
    (tmp_path / "REG.json").write_text(json.dumps(dict(r, card_sha256="0" * 64)), encoding="utf-8")
    (tmp_path / "CARD.md").write_bytes((H.HRD / "CARD.md").read_bytes())
    q = H.mutant(tmp_path, "whr_pre", [], "q")
    q.OUTD = tmp_path
    assert q.k_reg() != [], "card_sha256 ≠ sha CARD.md не замечен"


def test_pre_reg_rows_roles_counts_both_rows():
    r = json.loads((H.HRD / "REG.json").read_text(encoding="utf-8"))
    assert [x["id"] for x in r["rows"]] == ["W15-HR1", "W15-HRk"] and r["team"] == "HR"


def test_pre_snapshot_sees_changes(tmp_path):
    """`snapshot` видит новый файл в каталоге команды и подмену документа, но пропускает ADMIT.* / FREEZE.json (законные записи координатора)."""
    (tmp_path / "CARD.md").write_text("a")
    s0 = P0.snapshot(tmp_path)
    (tmp_path / "ADMIT.json").write_text("x")
    (tmp_path / "FREEZE.json").write_text("x")
    assert P0.snapshot(tmp_path) == s0, "законные записи координатора краснят снимок"
    (tmp_path / "NEW.md").write_text("b")
    assert P0.snapshot(tmp_path) != s0, "новый файл не виден снимку"
    (tmp_path / "NEW.md").unlink()
    (tmp_path / "CARD.md").write_text("c")
    assert P0.snapshot(tmp_path) != s0, "подмена документа не видна снимку"


def test_pre_closure_covers_whr_modules_and_inputs():
    from models_v2.s18 import whr_graph, whr_walk, whr_syn  # noqa: F401
    cl = P0.closure()
    for m in ("graph", "walk", "syn", "pre"):
        assert "models_v2/s18/whr_%s.py" % m in cl, "замыкание без whr_%s" % m
    assert set(P0.INPUTS) <= set(cl) and len(P0.INPUTS) == 16, "замыкание без входов (16)"


def test_guard_snapshot_detects_boevye_files(tmp_path):
    """Сторож (№ 204 в, г): создание и изменение боевого артефакта меняет снимок; без изменений снимок равен."""
    f = tmp_path / "FREEZE.json"
    s0 = H.guard_snapshot([f])
    assert H.guard_snapshot([f]) == s0
    f.write_text("{}")
    s1 = H.guard_snapshot([f])
    assert s1 != s0
    f.write_text("{ }")
    assert H.guard_snapshot([f]) != s1


# ---------------------------------------------------------------- CLI: точка входа (№ 187)
def _run(args, env=None):
    e = dict(os.environ, OMP_NUM_THREADS="1", PYTHONPATH=str(H.ROOT))
    return subprocess.run([sys.executable, "-W", "ignore"] + args, cwd=H.ROOT, env=e, capture_output=True, text=True, timeout=600)


@pytest.mark.parametrize("mod,rc_ok", [("whr_walk", {2}), ("whr_syn", {2}), ("whr_pre", {2}), ("whr_chk", {2}), ("whr_graph", {1})])
def test_cli_honest_refuses_without_args(mod, rc_ok):
    r = _run(["-m", "models_v2.s18." + mod])
    assert r.returncode in rc_ok, (mod, r.returncode, r.stderr[-300:])


@pytest.mark.parametrize("mod", ["whr_walk", "whr_syn", "whr_pre", "whr_chk", "whr_graph"])
def test_cli_mutant_without_main_guard_is_caught(tmp_path, mod):
    G = H.mutant(tmp_path, mod, [('if __name__ == "__main__":', "if False:")], "cli")
    r = _run([str(G.__file_copy__)])
    assert r.returncode == 0 and not r.stdout.strip(), "стенд: мутант без охранника точки входа молчит с rc 0"
    with pytest.raises(AssertionError):
        assert r.returncode != 0, "CLI без `__main__`: молчаливый rc 0 (№ 187)"
