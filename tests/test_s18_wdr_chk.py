"""W15-DR, тестировщик: `wdr_chk` — заморозка, замок, единственность допуска (№ 174, 192), «только чтение» (№ 123), условия допуска (A-B8, A-B8w, A-NZ, A-SH), seeds, CLI (№ 187), сторож (№ 204).
`_shas` и `snapshot` подменены управляемыми словарями (общие ключи files/closure — как у настоящей заморозки); пути FREEZE/ADMIT/LOCK — tmp_path; расчёт допуска (`syn`, `_pre`) заменён заглушками.
Seeds 85140, 85141 (мир эффекта). Допуск 95100…95199 не вызывается (константы только читаются)."""
from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

import s18_wdr_helpers as H
from models_v2.s18 import wdr_chk as C0
from models_v2.s18 import wdr_walk as DW
from models_v2.s18 import wk_syn as KS

guard = H.guard
CAUGHT = H.CAUGHT
SHARED = "models_v2/s18/wdr_data.py"


class Env:
    def __init__(self, C, mp, tmp):
        self.C, self.tmp = C, tmp
        self.files = {f: "f" * 64 for f in C0.FILES_FIX}
        self.clos = {SHARED: "f" * 64, "models_v2/s18/wf_data.py": "c" * 64, "store_sha256": "s" * 64}
        self.snap = {"reg": "1", "rck": "2"}
        self.calls = []
        mp.setattr(C, "_shas", lambda: {"files": dict(self.files), "closure": dict(self.clos)})
        mp.setattr(C, "snapshot", lambda outd=None, skip=(): dict(self.snap))
        mp.setattr(C, "connected", lambda: True)
        mp.setattr(C, "syn", lambda cfg: ([], {"null_wdr1": {}, "eff_wdr1": {}}))
        self.out, self.lock, self.frz = tmp / "ADMIT.json", tmp / "ADMIT.lock", tmp / "FREEZE.json"
        self.cfg = {"null": (1, 2), "eff": (3,), "effe": (4,)}

    def pre(self, ret=None):
        return lambda: self.calls.append(self.lock.exists()) or ({} if ret is None else ret)

    def admit(self, pre=None):
        return self.C.admit(self.cfg, self.out, self.lock, self.frz, pre=pre or self.pre())


def a_no_freeze(C, mp, tmp):
    e = Env(C, mp, tmp)
    H.expect_refuse(lambda: e.admit(), "допуск без FREEZE")
    assert not e.lock.exists() and e.calls == [], "замок / расчёт при отказе заморозки"


def a_tamper(C, mp, tmp):
    e = Env(C, mp, tmp)
    C.freeze(e.frz, e.out, e.lock)
    for what, fn in (("файл", lambda: e.files.__setitem__(C0.FILES_FIX[1], "x" * 64)), ("общий ключ файлов и замыкания", lambda: e.files.__setitem__(SHARED, "x" * 64)),
                     ("замыкание", lambda: e.clos.__setitem__("models_v2/s18/wf_data.py", "x" * 64)), ("склад", lambda: e.clos.__setitem__("store_sha256", "x" * 64))):
        fn()
        H.expect_refuse(lambda: e.admit(), "допуск при подмене: " + what)
        assert not e.lock.exists() and e.calls == [], "замок при подмене: " + what
        e.files, e.clos = {f: "f" * 64 for f in C0.FILES_FIX}, {SHARED: "f" * 64, "models_v2/s18/wf_data.py": "c" * 64, "store_sha256": "s" * 64}
    rec = json.loads(e.frz.read_text(encoding="utf-8"))
    rec["sha256"]["files"][SHARED] = "0" * 64       # подмена в самом FREEZE по ключу, общему с замыканием (№ 192)
    e.frz.write_text(json.dumps(rec), encoding="utf-8")
    H.expect_refuse(lambda: e.admit(), "допуск при подмене sha в FREEZE (общий ключ)")
    assert not e.lock.exists() and e.calls == [], "замок при подмене в FREEZE"


def a_order(C, mp, tmp):
    e = Env(C, mp, tmp)
    C.freeze(e.frz, e.out, e.lock)
    assert e.admit() == 0 and e.calls == [True], "замок не существовал к началу расчёта: %s" % e.calls
    lk, r = json.loads(e.lock.read_text(encoding="utf-8")), json.loads(e.out.read_text(encoding="utf-8"))
    assert lk["v"] == "wdr-lock-1" and r["v"] == "wdr-admit-1" and r["admitted"] is True and r["read_only"] is True and r["fail"] == {}, "содержимое замка / результата"


def a_repeat(C, mp, tmp):
    e = Env(C, mp, tmp)
    C.freeze(e.frz, e.out, e.lock)
    e.admit()
    n = len(e.calls)
    H.expect_refuse(lambda: e.admit(), "повтор при замке и результате")
    e.out.unlink()
    H.expect_refuse(lambda: e.admit(), "повтор при одном замке")
    assert len(e.calls) == n, "расчёт при повторе"


def a_exception(C, mp, tmp):
    e = Env(C, mp, tmp)
    C.freeze(e.frz, e.out, e.lock)

    def boom():
        raise RuntimeError("подложено")
    with pytest.raises(RuntimeError):
        e.admit(pre=boom)
    assert e.lock.exists() and not e.out.exists(), "исключение: замок снят или записан результат"
    H.expect_refuse(lambda: e.admit(), "повтор после исключения")


def a_not_connected(C, mp, tmp):
    e = Env(C, mp, tmp)
    C.freeze(e.frz, e.out, e.lock)
    mp.setattr(C, "connected", lambda: False)
    H.expect_refuse(lambda: e.admit(), "допуск без строки в таблице волн")
    assert not e.lock.exists() and e.calls == [], "замок без таблицы волн"


def a_readonly_flag(C, mp, tmp):
    e = Env(C, mp, tmp)
    C.freeze(e.frz, e.out, e.lock)
    rc = e.admit(pre=lambda: e.snap.__setitem__("reg", "изменён") or {})
    r = json.loads(e.out.read_text(encoding="utf-8"))
    assert rc == 1 and r["read_only"] is False and r["admitted"] is False, "запись в охраняемые файлы не снимает read_only / допуск"


def a_fail_flag(C, mp, tmp):
    e = Env(C, mp, tmp)
    C.freeze(e.frz, e.out, e.lock)
    rc = e.admit(pre=lambda: {"pit": ["подложено"]})
    r = json.loads(e.out.read_text(encoding="utf-8"))
    assert rc == 1 and r["admitted"] is False and "pit" in r["fail"], "красная проверка не снимает допуск"


def a_syn_fail(C, mp, tmp):
    e = Env(C, mp, tmp)
    C.freeze(e.frz, e.out, e.lock)
    mp.setattr(C, "syn", lambda cfg: (["A-B8 подложено"], {}))
    rc = e.admit()
    r = json.loads(e.out.read_text(encoding="utf-8"))
    assert rc == 1 and r["admitted"] is False and r["fail"].get("syn"), "красное условие допуска не снимает допуск"


def a_freeze_once(C, mp, tmp):
    e = Env(C, mp, tmp)
    C.freeze(e.frz, e.out, e.lock)
    first = e.frz.read_bytes()
    H.expect_refuse(lambda: C.freeze(e.frz, e.out, e.lock), "повторная заморозка")
    e.frz.unlink()
    e.lock.write_text("{}")
    H.expect_refuse(lambda: C.freeze(e.frz, e.out, e.lock), "заморозка при существующем замке")
    assert not e.frz.exists(), "FREEZE записан при отказе"
    assert json.loads(first)["v"] == "wdr-freeze-1" and set(json.loads(first)["sha256"]) == {"files", "closure"}, "формат"


def _main_env(C, mp, tmp, touch):
    e = Env(C, mp, tmp)
    mp.setattr(C, "_pre", lambda: (e.snap.__setitem__("reg", "изменён") if touch else None) or {"a": []})
    return C.main(["--pre"])


def a_main_readonly(C, mp, tmp):
    assert _main_env(C, mp, tmp, True) == 1, "--pre, изменивший охраняемые файлы, вернул rc 0 (№ 123)"


def a_main_clean(C, mp, tmp):
    assert _main_env(C, mp, tmp, False) == 0, "честный --pre без записи вернул не 0"


def a_seeds(C, mp, tmp):
    r = lambda t: (t[0], t[-1], len(t))  # noqa: E731
    A, S, L = C.CFG["admit"], C.CFG["smoke"], C.CFG["lock"]
    assert [r(A[k]) for k in ("null", "eff", "effe")] == [(95100, 95149, 50), (95150, 95169, 20), (95170, 95179, 10)], "допуск: диапазоны SEEDS.md"
    assert [r(S[k]) for k in ("null", "eff", "effe")] == [(84110, 84159, 50), (84160, 84179, 20), (84180, 84184, 5)], "smoke: диапазоны"
    sets = [set(c[k]) for c in (A, S, L) for k in c]
    assert sum(map(len, sets)) == len(set().union(*sets)), "seeds допуска / smoke / lock пересекаются"
    assert not set().union(*[set(A[k]) for k in A]) & set(range(84100, 84200)) and not set().union(*[set(A[k]) for k in A]) & set(range(85100, 85200)), "допуск пересекает разработку / тесты"
    assert (C.PRE_NULL, C.PRE_EFF, C.PRE_PIT, C.PRE_EFFE) == (84100, 84101, 84102, 84103), "seeds проверок --pre"


def a_files_fix(C, mp, tmp):
    need = {"models_v2/s18/wdr_data.py", "models_v2/s18/wdr_walk.py", "models_v2/s18/wdr_chk.py"} | {"docs/otchety/harj_struct/W15/DR/%s" % f for f in ("CARD.md", "DIFF.md", "REG.json", "SEEDS.md", "RISKS.md")}
    assert need <= set(C.FILES_FIX), "заморозка не охватывает модули / документы: %s" % sorted(need - set(C.FILES_FIX))
    assert C.ROLES == {"W15-DR1": "main", "W15-DRr": "abl", "W15-DRe": "ctrl"}, "роли"
    assert (C.B8_MAX, C.NZ_MIN, C.SH_MIN, C.SD_MIN, C.N_B8) == (0.50, 0.40, 0.50, 0.25, 5), "пороги условий допуска"


# ---- условия допуска
def a_cost(C, mp, tmp):
    rng = np.random.default_rng(85140)
    n = 30
    Ds = dict(rv=np.exp(rng.normal(0, .5, n)), F0=np.exp(rng.normal(0, .2, n)))
    F = Ds["F0"] * np.exp(rng.normal(0, .05, n))
    act, mk = np.ones(n, bool), np.zeros(n, bool)
    act[:5], mk[10] = False, True
    F[10] = 1e6
    import pandas as pd
    pct, fin, a = C._cost(Ds, pd.DataFrame({"F": F, "active": act, "masked": mk}))
    exp = 100 * (KS.qlike(Ds["rv"][act & ~mk], F[act & ~mk]) / KS.qlike(Ds["rv"][act & ~mk], Ds["F0"][act & ~mk]) - 1)
    assert abs(pct - exp) < 1e-12 and fin and not a[10] and not a[:5].any(), "цена против W9: активные вне маски"
    F[3] = np.nan
    assert not C._cost(Ds, pd.DataFrame({"F": F, "active": act, "masked": mk}))[1], "F с NaN признан конечным"


def _null_run(C, mp, table):
    mp.setattr(C, "_D", lambda: {"F0": np.ones(8)})
    mp.setattr(C, "_run", lambda Ds, v: None)
    it = iter(table)
    mp.setattr(C, "_cost", lambda Ds, df: (next(it)[0], True, None))
    res = {}
    return C._null({"null": tuple(range(10))}, res), res


def _tab(c1, c2=0.0, c3=0.0, n=10, first=5):
    return [(c1 if i < first else c2, 0) if v == 0 else (c3, 0) for i in range(n) for v in range(3)]


def a_null_b8(C, mp, tmp):
    bad, res = _null_run(C, mp, _tab(0.9, 0.0))
    assert any("A-B8 " in b for b in bad) and abs(res["null_wdr1"]["b8"] - 0.9) < 1e-12, "A-B8: первые 5 > 0,50 не отказаны"


def a_null_b8w(C, mp, tmp):
    bad, res = _null_run(C, mp, _tab(0.0, 1.2))
    assert any("A-B8w" in b for b in bad) and not any("A-B8 " in b for b in bad), "A-B8w: среднее по 10 > 0,50 не отказано"


def a_null_ref_only(C, mp, tmp):
    assert _null_run(C, mp, _tab(0.0, 0.0, 5.0))[0] == [], "справочный ряд DRe влияет на допуск"
    assert _null_run(C, mp, _tab(0.1, 0.1, 0.1))[0] == [], "честный нуль отказан"


def a_world(C, mp, tmp):
    D = H.world(DW)
    go = np.log(DW.oracle(D, "u") / D["F0"])
    mp.setattr(C, "_D", lambda: D)
    sc = {"wdr1": 0.1, "wdrr": 1.0, "wdre": 1.0}
    import pandas as pd

    def run(Ds, v):
        return pd.DataFrame({"F": Ds["F0"] * np.exp(sc[v] * go), "lnA": sc[v] * go, "active": np.ones(len(go), bool), "masked": D["mask"]})
    mp.setattr(C, "_run", run)
    cfg, res = {"eff": (85140, 85141)}, {}
    bad = C._world(cfg, "eff", "u", res)
    a = ~D["mask"]
    q0 = np.mean([KS.qlike(Ds["rv"][a], Ds["F0"][a]) for Ds in (KS.with_rv(D, DW.eff(D, s, "u")) for s in cfg["eff"])])
    qo = np.mean([KS.qlike(Ds["rv"][a], (D["F0"] * np.exp(go))[a]) for Ds in (KS.with_rv(D, DW.eff(D, s, "u")) for s in cfg["eff"])])
    qv = np.mean([KS.qlike(Ds["rv"][a], (D["F0"] * np.exp(0.1 * go))[a]) for Ds in (KS.with_rv(D, DW.eff(D, s, "u")) for s in cfg["eff"])])
    assert abs(res["eff_wdr1"]["share_oracle"] - (q0 - qv) / (q0 - qo)) < 1e-9, "доля оракула ≠ (q_W9 − q)/(q_W9 − q_orc)"
    assert 0.1 < res["eff_wdr1"]["share_oracle"] < 0.4, "стенд: доля должна быть между 0,1 и 0,4"
    assert any("A-NZ" in b for b in bad) and any("A-SH" in b for b in bad), "A-NZ / A-SH не отказаны при слабом эффекте"
    sc["wdr1"] = 0.28      # sd-доля 0,28 ≥ 0,25, R²_shape = 1 − 0,72² = 0,48 < 0,50: отказ только по R²
    assert any("A-SH" in b for b in C._world(cfg, "eff", "u", {})), "A-SH: R²_shape < 0,50 не отказан"
    sc["wdr1"] = 1.0
    assert C._world(cfg, "eff", "u", {}) == [], "полный оракул отказан"


# ---- реальные (только чтение)
def a_real_shas(C, mp, tmp):
    s = C._shas()
    assert set(s["files"]) == set(C.FILES_FIX) and all(s["files"][f] == C._sha(H.ROOT / f) and s["files"][f] != "нет" for f in C.FILES_FIX), "files: sha ≠ файлам"
    assert s["closure"]["store_sha256"] == DW.STORE_SHA and SHARED in s["closure"], "closure: склад / модуль DR"
    assert any(k.endswith("wdr_walk.py") for k in s["closure"]) and "data/regen/harj_struct/W9/X/W9-U1n.parquet" in s["closure"], "closure без wdr_walk / W9-U1n"


def a_real_reg(C, mp, tmp):
    assert C.k_reg() == [], "REG.json не проходит разбор / роли / card_sha256"


HONEST = [a_no_freeze, a_tamper, a_order, a_repeat, a_exception, a_not_connected, a_readonly_flag, a_fail_flag, a_syn_fail, a_freeze_once, a_main_readonly, a_main_clean,
          a_seeds, a_files_fix, a_cost, a_null_b8, a_null_b8w, a_null_ref_only, a_world, a_real_shas, a_real_reg]
MUT = {
    "TC-m01_dopusk_bez_FREEZE": ([("    fb = frozen_bad(frz)\n    if fb:", "    fb = []\n    if fb:")], a_no_freeze),
    "TC-m02_sverka_ne_vklyuchaet_files": ([('for g in ("files", "closure")', 'for g in ("closure",)')], a_tamper),
    "TC-m03_sverka_obedinyonnym_slovarem_192": ([('    fr, now = json.loads(path.read_text(encoding="utf-8"))["sha256"], _shas()\n',
                                                  '    fr, now = json.loads(path.read_text(encoding="utf-8"))["sha256"], _shas()\n    fr, now = {"files": {**fr["files"], **fr["closure"]}, "closure": {}}, {"files": {**now["files"], **now["closure"]}, "closure": {}}\n')], a_tamper),
    "TC-m04_zamok_posle_rascheta": ([('    lock.write_text(json.dumps({"v": "wdr-lock-1"', '    (lambda *a, **k: 0)(json.dumps({"v": "wdr-lock-1"'),
                                     ("    bad = (pre or _pre)()\n", '    bad = (pre or _pre)()\n    lock.write_text("{}")\n')], a_order),
    "TC-m05_povtor_dopuska_razreshen": ([("    if out.exists() or lock.exists():\n        raise SystemExit(\"%s или", "    if False:\n        raise SystemExit(\"%s или")], a_repeat),
    "TC-m06_isklyuchenie_snimaet_zamok": ([("    bad = (pre or _pre)()\n", "    try:\n        bad = (pre or _pre)()\n    except BaseException:\n        lock.unlink()\n        raise\n")], a_exception),
    "TC-m07_bez_tablitsy_voln": ([("    if not connected():\n        raise SystemExit(\"W15/DR", "    if False:\n        raise SystemExit(\"W15/DR")], a_not_connected),
    "TC-m08_read_only_vsegda": ([("    ro = snapshot(out.parent, (out.name, lock.name, frz.name)) == before", "    ro = True")], a_readonly_flag),
    "TC-m09_krasnoe_ne_snimaet_dopusk": ([("    ok = ro and not any(bad.values())\n    rec", "    ok = ro\n    rec")], a_fail_flag),
    "TC-m10_syn_ne_uchityvaetsya": ([('    bad["syn"] = b\n', '    bad["syn"] = []\n')], a_syn_fail),
    "TC-m11_zamorozka_perezapisyvaetsya": ([("    if path.exists() or out.exists() or lock.exists():", "    if False:")], a_freeze_once),
    "TC-m12_main_ro_vsegda": ([("    ro = snapshot() == before", "    ro = True")], a_main_readonly),
    "TC-m13_seeds_dopuska_v_razrabotke": ([("null=tuple(range(95100, 95150))", "null=tuple(range(84110, 84160))")], a_seeds),
    "TC-m14_seeds_dopuska_v_testah": ([("eff=tuple(range(95150, 95170))", "eff=tuple(range(85150, 85170))")], a_seeds),
    "TC-m15_zamorozka_bez_walk": ([('"models_v2/s18/wdr_walk.py", ', "")], a_files_fix),
    "TC-m16_porog_B8_1_5": ([("B8_MAX, NZ_MIN, SH_MIN, SD_MIN = 0.50,", "B8_MAX, NZ_MIN, SH_MIN, SD_MIN = 1.50,")], a_null_b8),
    "TC-m17_B8_po_vsem": ([("b8=float(c[:nb].mean())", "b8=float(c.mean())")], a_null_b8),
    "TC-m18_B8w_snyat": ([('            bad += [] if r["mean_all"] <= B8_MAX else', '            bad += [] if True else')], a_null_b8w),
    "TC-m19_uslovie_na_ctrl": ([('cond = v == "wdr1"\n        print', 'cond = v == "wdre"\n        print')], a_null_ref_only),
    "TC-m20_porog_NZ_005": ([("B8_MAX, NZ_MIN, SH_MIN, SD_MIN = 0.50, 0.40,", "B8_MAX, NZ_MIN, SH_MIN, SD_MIN = 0.50, 0.05,")], a_world),
    "TC-m21_porog_SH_minus": ([("0.40, 0.50, 0.25", "0.40, -1.0, 0.25")], a_world),
    "TC-m22_dolya_bez_znamenatelya_orakula": ([("share_oracle=(m0 - mv) / (m0 - mo)", "share_oracle=(m0 - mv) / m0")], a_world),
    "TC-m23_uslovie_na_drugom_ryade": ([('cond = wn == "eff" and v == "wdr1"', 'cond = wn == "eff" and v == "wdrr"')], a_world),
    "TC-m24_cena_s_maskoj": ([('    a, F = (df["active"] & ~df["masked"]).to_numpy(), df["F"].to_numpy()', '    a, F = df["active"].to_numpy(), df["F"].to_numpy()')], a_cost),
}


@pytest.mark.parametrize("c", HONEST, ids=lambda f: f.__name__)
def test_honest_chk(tmp_path, monkeypatch, c):
    c(C0, monkeypatch, tmp_path)


def test_control_copy_clean(tmp_path, monkeypatch):
    C = H.mutant(tmp_path, "wdr_chk", [], "ctl")
    for c in HONEST[:-2]:
        (tmp_path / c.__name__).mkdir()
        with monkeypatch.context() as mp:
            c(C, mp, tmp_path / c.__name__)


@pytest.mark.parametrize("k", list(MUT), ids=list(MUT))
def test_chk_mutant_caught(tmp_path, monkeypatch, k):
    pairs, check = MUT[k]
    C = H.mutant(tmp_path, "wdr_chk", pairs)
    with pytest.raises(CAUGHT):
        check(C, monkeypatch, tmp_path)


def _cli(path, *args):
    import os
    return subprocess.run([sys.executable, "-W", "ignore", str(path)] + list(args), capture_output=True, text=True, cwd=H.ROOT, env=dict(os.environ, PYTHONPATH=str(H.ROOT)), timeout=300)


def test_cli_main_guard_honest_and_mutants(tmp_path):
    r = _cli(H.S18 / "wdr_chk.py", "--bogus")
    assert r.returncode == 2 and "W15-DR" in r.stdout, "chk: честный CLI"
    r = _cli(H.S18 / "wdr_data.py", "--bogus")
    assert r.returncode != 0 and "укажите" in r.stderr, "data: честный CLI"
    for mod in ("wdr_chk", "wdr_data"):
        W = H.mutant(tmp_path, mod, [('if __name__ == "__main__":', "if False:")])
        assert _cli(W.__file_copy__, "--bogus").returncode == 0, "мутант без __main__ должен молча выходить с rc 0 (стенд)"


def test_guard_detects_change(tmp_path):
    f = tmp_path / "x.json"
    f.write_text("1")
    a = H.guard_snapshot([f, tmp_path / "нет"])
    f.write_text("2")
    assert a != H.guard_snapshot([f, tmp_path / "нет"]), "сторож слеп к изменению файла"
    (tmp_path / "нет").mkdir()
    assert H.guard_snapshot([f, tmp_path / "нет"]) != a, "сторож слеп к появлению каталога"
