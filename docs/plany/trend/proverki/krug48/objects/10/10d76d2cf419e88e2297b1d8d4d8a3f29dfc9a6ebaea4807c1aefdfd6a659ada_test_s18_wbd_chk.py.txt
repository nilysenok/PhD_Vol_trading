"""W15-BD, тестировщик: `wbd_chk` (заморозка, замок, единственность допуска, «только чтение», условия допуска, seeds), `wbd_pre` (проверки до фиксации, их сила и слепые места), CLI.
`_shas`, `P.snapshot`, `P.connected`, `syn` подменены управляемыми заглушками; пути FREEZE / ADMIT / LOCK — tmp_path (глобалы модуля), расчёт допуска не вызывается; seeds допуска 95200…95299 только читаются как константы.
Seeds тестов 85200…85299: мир эффекта 85202 (проверки силы `--pre`)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import s18_wbd_helpers as H
from models_v2.s18 import wbd_chk as C0
from models_v2.s18 import wbd_pre as P0
from models_v2.s18 import wk_syn as KS

guard = H.guard
CAUGHT = H.CAUGHT + (ValueError, np.linalg.LinAlgError, IndexError)
SHARED = "models_v2/s18/wbd_data.py"


class Env:
    def __init__(self, C, mp, tmp):
        self.C, self.tmp = C, tmp
        self.files = {f: "f" * 64 for f in C.FILES_FIX}
        self.clos = {SHARED: "f" * 64, "models_v2/s18/wf_data.py": "c" * 64, "data/regen/rck.parquet": "s" * 64}
        self.snap, self.calls = {"reg": "1", "rck": "2"}, []
        self.out, self.lock, self.frz = tmp / "ADMIT.json", tmp / "ADMIT.lock", tmp / "FREEZE.json"
        mp.setattr(C, "_shas", lambda: {"files": dict(self.files), "closure": dict(self.clos)})
        mp.setattr(C, "ADMIT", self.out)
        mp.setattr(C, "LOCK", self.lock)
        mp.setattr(C, "FREEZE", self.frz)
        mp.setattr(C.P, "snapshot", lambda outd=None, skip=(): dict(self.snap))
        mp.setattr(C.P, "connected", lambda: True)
        mp.setattr(C.P, "run_pre", lambda names=None: self.calls.append(self.lock.exists()) or {})
        mp.setattr(C, "syn", lambda cfg: ([], {"null_bd1": {}, "eff_bd1": {}}))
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
        e.files, e.clos = {f: "f" * 64 for f in C.FILES_FIX}, {SHARED: "f" * 64, "models_v2/s18/wf_data.py": "c" * 64, "data/regen/rck.parquet": "s" * 64}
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
    assert rec["v"] == "wbd-freeze-1" and set(rec["sha256"]) == {"files", "closure"} and list(rec["sha256"]["files"]) == C.FILES_FIX, "формат FREEZE"
    e.clos["models_v2/s18/new_module.py"] = "n" * 64
    assert any("нет в эталоне" in b for b in C.freeze_diff(e.frz)), "новый модуль замыкания не замечен"


def a_order(C, mp, tmp):
    e = Env(C, mp, tmp)
    C.freeze(e.frz)
    assert e.admit() == 0 and e.calls == [True], "замок не существовал к началу расчёта: %s" % e.calls
    lk, r = json.loads(e.lock.read_text(encoding="utf-8")), json.loads(e.out.read_text(encoding="utf-8"))
    assert lk["v"] == "wbd-lock-1" and r["v"] == "wbd-admit-1" and r["admitted"] is True and r["read_only"] is True and r["fail"] == {}, "содержимое замка / результата"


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
    H.expect_refuse(lambda: e.admit(pre=None), "допуск без W15/BD в таблице волн")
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
    assert [r(A[k]) for k in ("null", "eff")] == [(95200, 95249, 50), (95250, 95269, 20)], "допуск: диапазоны SEEDS.md"
    assert [r(S[k]) for k in ("null", "eff")] == [(84210, 84259, 50), (84260, 84279, 20)], "smoke: диапазоны"
    assert [r(L[k]) for k in ("null", "eff")] == [(84280, 84284, 5), (84285, 84286, 2)], "lock: диапазоны"
    sets = [set(c[k]) for c in (A, S, L) for k in c]
    assert sum(map(len, sets)) == len(set().union(*sets)), "seeds допуска / smoke / lock пересекаются"
    adm = set().union(*[set(A[k]) for k in A])
    assert not adm & set(range(84200, 84300)) and not adm & set(range(85200, 85300)) and adm <= set(range(95200, 95300)), "допуск пересекает разработку / тесты"
    assert C._seeds_ok(A) and not C._seeds_ok(S) and not C._seeds_ok(L), "проверка seeds допуска"
    assert (C.SY.PRE_NULL, C.SY.PRE_EFF, C.SY.PRE_PIT) == (84200, 84201, 84202), "seeds проверок --pre"


def a_files_fix(C, mp, tmp):
    need = {"models_v2/s18/wbd_%s.py" % m for m in ("data", "walk", "syn", "pre", "chk")} | {"docs/otchety/harj_struct/W15/BD/%s" % f for f in ("CARD.md", "DIFF.md", "REG.json", "SEEDS.md", "RISKS.md", "GATES.md")}
    assert need <= set(C.FILES_FIX), "заморозка не охватывает модули / документы: %s" % sorted(need - set(C.FILES_FIX))
    assert C.P.ROLES == {"W15-BD1": "main", "W15-BDl": "ctrl", "W15-BDa": "ctrl", "W15-BDx": "abl"}, "роли (BDx — abl, план статистика)"
    assert (C.B8_MAX, C.NZ_MIN, C.SH_MIN, C.SD_MIN, C.DEN_MIN, C.N_B8) == (0.50, 0.40, 0.50, 0.25, 0.002, 5), "пороги условий допуска"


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
    bad, res = _null_run(C, mp, lambda i, v: (0.9 if i < 5 else 0.0) if v == "bd1" else 0.0)
    assert any("A-B8 " in b for b in bad) and abs(res["null_bd1"]["b8"] - 0.9) < 1e-6, "A-B8: первые 5 > 0,50 не отказаны"


def a_null_b8w(C, mp, tmp):
    bad, res = _null_run(C, mp, lambda i, v: (0.0 if i < 5 else 1.2) if v == "bd1" else 0.0)
    assert any("A-B8w" in b for b in bad) and not any("A-B8 " in b for b in bad), "A-B8w: среднее по 10 > 0,50 не отказано"


def a_null_ref_only(C, mp, tmp):
    assert _null_run(C, mp, lambda i, v: 5.0 if v != "bd1" else 0.0)[0] == [], "справочные ряды BDl / BDa / BDx влияют на допуск"
    assert _null_run(C, mp, lambda i, v: 0.1)[0] == [], "честный нуль отказан"


def a_world(C, mp, tmp):
    n = 400
    rng = np.random.default_rng(H.SEED_EFF + 3)
    F0 = np.exp(rng.normal(0, 0.2, n))
    g = 0.12 * rng.normal(0, 1, n)
    g[:30] = 0.0
    mask = np.zeros(n, bool)
    mask[:30] = True
    D = {"F0": F0, "mask_bd": mask}
    noise = {sd: np.exp(rng.normal(0, 0.5, n)) for sd in (85202, 85203, 85204)}
    sc = {"bd1": 0.1, "bdl": 1.0, "bda": 1.0, "bdx": 1.0}
    state = {"sd": 85202}
    mp.setattr(C.P, "frame", lambda: D)
    mp.setattr(C.SY, "g_eff", lambda D_: g)
    mp.setattr(C.SY, "oracle", lambda D_: F0 * np.exp(g))
    mp.setattr(C.SY, "AMP", 0.10)

    def eff(D_, sd):
        state["sd"] = sd
        return F0 * np.exp(g) * noise[sd]
    mp.setattr(C.SY, "eff", eff)
    mp.setattr(C.WW, "walk", lambda Ds, v, pool=None: v)
    mp.setattr(C.WW, "assemble", lambda Ds, v, parts: pd.DataFrame({"F": F0 * np.exp(sc[v] * g), "lnA": sc[v] * g, "active": np.ones(n, bool), "masked": mask}))
    cfg, res = {"eff": (85202, 85203, 85204)}, {}
    bad = C._eff(cfg, res)
    a = ~mask
    qs = lambda f: np.mean([KS.qlike((F0 * np.exp(g) * noise[s])[a], f[a]) for s in cfg["eff"]])  # noqa: E731
    q0, qo, qv = qs(F0), qs(F0 * np.exp(g)), qs(F0 * np.exp(0.1 * g))
    assert abs(res["eff_bd1"]["share"] - (q0 - qv) / (q0 - qo)) < 1e-9, "доля ≠ (q_W9 − q)/(q_W9 − q_orc)"
    assert 0.0 < res["eff_bd1"]["share"] < 0.4, "стенд: доля слабого эффекта должна быть < 0,4"
    assert any("A-NZ" in b for b in bad) and any("A-SH" in b for b in bad), "A-NZ / A-SH не отказаны при слабом эффекте BD1 (при сильных контролях)"
    sc["bd1"] = 0.28
    assert any("A-SH" in b for b in C._eff(cfg, {})), "A-SH: R²_shape < 0,50 не отказан"
    sc["bd1"] = 1.0
    assert C._eff(cfg, {}) == [], "полный оракул отказан"
    mp.setattr(C.SY, "g_eff", lambda D_: 0.002 * g)
    mp.setattr(C.SY, "oracle", lambda D_: F0 * np.exp(0.002 * g))
    assert any("знаменатель" in b for b in C._eff(cfg, {})), "A-NZ: знаменатель < 0,002 не отказан"


def a_finite(C, mp, tmp):
    bad, _ = _null_run(C, mp, lambda i, v: 0.1)
    n = 12
    mp.setattr(C.WW, "assemble", lambda Ds, v, parts: pd.DataFrame({"F": np.r_[np.nan, np.ones(n - 1)], "active": np.ones(n, bool), "masked": np.zeros(n, bool)}))
    assert any("A-F" in b for b in C._null({"null": (0, 1)}, {})), "A-F: F с NaN не отказан"


HONEST = [a_no_freeze, a_tamper, a_freeze_format, a_order, a_repeat, a_exception, a_not_connected, a_readonly_flag, a_new_file_flag, a_fail_flag, a_syn_fail, a_freeze_once,
          a_seeds_refused, a_main_readonly, a_main_clean, a_check, a_seeds, a_files_fix, a_null_b8, a_null_b8w, a_null_ref_only, a_world, a_finite]
_FD = '    cur, bad = _shas(), []\n'
MUT = {
    "TC-m01_dopusk_bez_FREEZE": ([("        moved = freeze_diff(FREEZE)\n        if moved:", "        moved = []\n        if moved:")], a_no_freeze),
    "TC-m02_sverka_ne_vklyuchaet_files": ([('for part in ("files", "closure")', 'for part in ("closure",)')], a_tamper),
    "TC-m03_sverka_obedinyonnym_slovarem_192": ([(_FD, _FD + '    fr["sha256"] = {"files": {**fr["sha256"]["files"], **fr["sha256"]["closure"]}, "closure": {}}\n    cur = {"files": {**cur["files"], **cur["closure"]}, "closure": {}}\n')], a_tamper),
    "TC-m04_net_ehtalona_ne_raskhozhdenie": ([('return ["нет %s (эталон пишет `--freeze` при фиксации)" % path.name]', "return []")], a_freeze_format),
    "TC-m05_zamok_posle_rascheta": ([('    lock.write_text(json.dumps({"v": "wbd-lock-1"', '    (lambda *a, **k: 0)(json.dumps({"v": "wbd-lock-1"'), ("    bad = (pre or P.run_pre)()\n", '    bad = (pre or P.run_pre)()\n    lock.write_text("{}")\n')], a_order),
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
    "TC-m17_seeds_dopuska_v_razrabotke": ([("admit\": dict(null=_R(95200, 95250)", "admit\": dict(null=_R(84200, 84250)")], a_seeds),
    "TC-m18_seeds_dopuska_v_testah": ([("eff=_R(95250, 95270)", "eff=_R(85250, 85270)")], a_seeds),
    "TC-m19_zamorozka_bez_walk": ([('"models_v2/s18/wbd_%s.py" % m for m in ("data", "walk", "syn", "pre", "chk")', '"models_v2/s18/wbd_%s.py" % m for m in ("data", "syn", "pre", "chk")')], a_files_fix),
    "TC-m20_porog_B8_1_5": ([("B8_MAX, NZ_MIN, SH_MIN, SD_MIN, DEN_MIN, N_B8 = 0.50,", "B8_MAX, NZ_MIN, SH_MIN, SD_MIN, DEN_MIN, N_B8 = 1.50,")], a_null_b8),
    "TC-m21_B8_po_vsem": ([("b8=float(c[:nb].mean())", "b8=float(c.mean())")], a_null_b8),
    "TC-m22_B8w_snyat": ([('bad += [] if r["mean_all"] <= B8_MAX else', 'bad += [] if True else')], a_null_b8w),
    "TC-m23_uslovie_na_kontrole": ([('main = v == "bd1"\n        print("%s %s: B8', 'main = v == "bdx"\n        print("%s %s: B8')], a_null_ref_only),
    "TC-m24_porog_NZ_005": ([("B8_MAX, NZ_MIN, SH_MIN, SD_MIN, DEN_MIN, N_B8 = 0.50, 0.40,", "B8_MAX, NZ_MIN, SH_MIN, SD_MIN, DEN_MIN, N_B8 = 0.50, 0.05,")], a_world),
    "TC-m25_porog_SH_minus": ([("0.40, 0.50, 0.25, 0.002", "0.40, -1.0, 0.25, 0.002")], a_world),
    "TC-m26_dolya_bez_znamenatelya_orakula": ([("share=(m0 - mv) / den", "share=(m0 - mv) / m0")], a_world),
    "TC-m27_uslovie_eff_na_drugom_ryade": ([('main = v == "bd1"\n        print("%s %s: доля', 'main = v == "bdx"\n        print("%s %s: доля')], a_world),
    "TC-m28_znamenatel_ne_proveryaetsya": ([('bad += [] if den >= DEN_MIN else', 'bad += [] if True else')], a_world),
    "TC-m29_A_F_snyat_v_nule": ([('bad += [] if np.isfinite(Fv).all() and (Fv > 0).all() else ["A-F %s: F не конечен или ≤ 0 (нуль', 'bad += [] if True else ["A-F %s: F не конечен или ≤ 0 (нуль')], a_finite),
}


@pytest.mark.parametrize("c", HONEST, ids=lambda f: f.__name__)
def test_honest_chk(tmp_path, monkeypatch, c):
    c(C0, monkeypatch, tmp_path)


def test_control_copy_clean(tmp_path, monkeypatch):
    C = H.mutant(tmp_path, "wbd_chk", [], "ctl")
    for c in HONEST:
        (tmp_path / c.__name__).mkdir()
        with monkeypatch.context() as mp:
            c(C, mp, tmp_path / c.__name__)


@pytest.mark.parametrize("k", list(MUT), ids=list(MUT))
def test_chk_mutant_caught(tmp_path, monkeypatch, k):
    pairs, check = MUT[k]
    C = H.mutant(tmp_path, "wbd_chk", pairs)
    with pytest.raises(CAUGHT):
        check(C, monkeypatch, tmp_path)


# ---------------------------------------------------------------- wbd_pre: честные проверки и их сила
def test_pre_checks_honest_on_real_path():
    """Все проверки `--pre` на рабочем пути (синтетика над W9, rv = NaN): пусты."""
    out = P0.run_pre()
    assert all(not v for v in out.values()), {k: v for k, v in out.items() if v}


def _pre_with(tmp_path, pairs):
    P = H.mutant(tmp_path, "wbd_pre", [])
    P.WW = H.mutant(tmp_path, "wbd_walk", pairs, "w")
    P._C.clear()
    return P


@pytest.mark.parametrize("name,pairs", [
    ("ehat_po_stokam_za_mesyac", [('rows = np.flatnonzero(~D["mask_bd"][:a])', 'rows = np.flatnonzero(~D["mask_bd"][:a + 40])')]),
    ("storozh_pula_snyat", [('if len(P) and D["tp"][P].max() > D["d"][a]:', "if False:")]),
])
def test_pre_power_pit(tmp_path, name, pairs):
    """`--pre` (PIT) обязан краснеть на мутантах прохода: утечка Ê будущим, снятый сторож пула."""
    P = _pre_with(tmp_path, pairs)
    assert P.k_pit(), "wbd_pre не заметил мутанта «%s»" % name


@pytest.mark.parametrize("pairs", [
    [("lnA[okR], m, nclip = SM.final(hT, hR)", "hc = hT.mean()\n    lnA[okR], m, nclip = np.clip(hR - hc, (hT - hc).min(), (hT - hc).max()), hc, 0")],
    [("lnA[okR], m, nclip = SM.final(hT, hR)", "lnA[okR], m, nclip = M.calibrate(hT, U[T], hR)")],
], ids=["a_clip_h_minus_mean", "kT_primenen"])
def test_property_gate_blind_to_applied_multiplier(tmp_path, pairs):
    W = H.mutant(tmp_path, "wbd_walk", pairs)
    D = H.world("eff", H.SEED_EFF)
    bad = W.SW._prop_bad(D, W.walk(D, "bd1"))
    assert bad, "ворота mean_T A = 1 не видят мутанта применённого множителя"


def test_pre_reg_and_roles_power(tmp_path, monkeypatch):
    p = H.mutant(tmp_path, "wbd_pre", [('ROLES = {"W15-BD1": "main", "W15-BDl": "ctrl", "W15-BDa": "ctrl", "W15-BDx": "abl"}', 'ROLES = {"W15-BD1": "main", "W15-BDl": "ctrl", "W15-BDa": "ctrl", "W15-BDx": "ctrl"}')])
    assert p.k_reg() != [], "k_reg не заметил, что ROLES ≠ REG.json (BDx должен быть abl)"
    assert P0.k_reg() == [], "честный REG.json отказан"
    r = json.loads((H.BDD / "REG.json").read_text(encoding="utf-8"))
    assert {x["id"]: (x.get("role", "main"), x.get("kind")) for x in r["rows"]}["W15-BDx"] == ("abl", "retrain"), "REG.json: BDx — abl, kind retrain"
