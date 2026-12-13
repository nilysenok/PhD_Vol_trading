"""W15-BR, тестировщик: `wbr_chk` и `wbr_syn` — заморозка, замок, единственность допуска (№ 174, 192), «только чтение» (№ 123), условия допуска (A-B8, A-B8w, A-NZ, A-SH, A-F), знаменатель по сценарию (№ 187, 198),
seeds, CLI (№ 187), сторож (№ 204), D1 в `--pre` level (№ 205), состав замыкания, роли и card_sha256 REG.json.
`_shas`, `snapshot`, `_D`, `BS.syn` подменены управляемыми заглушками (общие ключи files/closure — как у настоящей заморозки); пути FREEZE/ADMIT/LOCK — tmp_path; расчёт допуска не вызывается.
Seeds 85840, 85841 (мир эффекта). Допуск 95800…95899 не вызывается (константы только читаются); боевой `main(["--admit"|"--freeze"])` не вызывается без подмены путей и `admit`/`freeze`."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import s18_wbr_helpers as H
from models_v2.s18 import w1_guard as GU
from models_v2.s18 import wbr_chk as C0
from models_v2.s18 import wbr_syn as S0
from models_v2.s18 import wbr_walk as BW
from models_v2.s18 import wk_syn as KS

guard = H.guard
CAUGHT = H.CAUGHT
SHARED = "models_v2/s18/wbr_data.py"
_C: dict = {}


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
        mp.setattr(C, "_D", lambda: {})
        mp.setattr(C.BS, "syn", lambda cfg, D: ([], {"null_wbr1": {}, "eff_wbr1": {}}))
        self.out, self.lock, self.frz = tmp / "ADMIT.json", tmp / "ADMIT.lock", tmp / "FREEZE.json"
        self.cfg = {"null": (1, 2), "eff": (3,), "effw": (4,)}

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
    assert lk["v"] == "wbr-lock-1" and r["v"] == "wbr-admit-1" and r["admitted"] is True and r["read_only"] is True and r["fail"] == {}, "содержимое замка / результата"
    assert lk["seeds"] == {"null": [1, 2], "eff": [3, 3], "effw": [4, 4]} and set(lk["sha256"]) == {"files", "closure"}, "замок: seeds / sha"
    assert set(r["result"]) == {"null_wbr1", "eff_wbr1"} and set(r["sha256"]) == {"files", "closure"}, "результат: result / sha"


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
    mp.setattr(C.BS, "syn", lambda cfg, D: (["A-B8 подложено"], {}))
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
    assert json.loads(first)["v"] == "wbr-freeze-1" and set(json.loads(first)["sha256"]) == {"files", "closure"}, "формат"


def _main_env(C, mp, tmp, touch):
    e = Env(C, mp, tmp)
    mp.setattr(C, "_pre", lambda: (e.snap.__setitem__("reg", "изменён") if touch else None) or {"a": []})
    return C.main(["--pre"])


def a_main_readonly(C, mp, tmp):
    assert _main_env(C, mp, tmp, True) == 1, "--pre, изменивший охраняемые файлы, вернул rc 0 (№ 123)"


def a_main_clean(C, mp, tmp):
    assert _main_env(C, mp, tmp, False) == 0, "честный --pre без записи вернул не 0"


def a_main_routes(C, mp, tmp):
    """`--admit` / `--freeze` идут в `admit` / `freeze` с боевыми (здесь подменёнными на tmp) путями и допускными seeds; подмена `admit` / `freeze` — боевой допуск не запускается."""
    for nm in ("ADMIT", "LOCK", "FREEZE"):
        mp.setattr(C, nm, tmp / ("x_" + nm))
    got = []
    mp.setattr(C, "admit", lambda cfg, out, lock, frz, pre=None: got.append(("admit", cfg, out, lock, frz)) or 7)
    mp.setattr(C, "freeze", lambda path, out, lock: got.append(("freeze", path, out, lock)))
    assert C.main(["--admit"]) == 7 and got[0][1] is C.CFG["admit"] and got[0][2:] == (C.ADMIT, C.LOCK, C.FREEZE), "--admit не вызывает admit с допускными seeds и путями"
    assert C.main(["--freeze"]) == 0 and got[1] == ("freeze", C.FREEZE, C.ADMIT, C.LOCK), "--freeze не вызывает freeze(FREEZE, ADMIT, LOCK)"
    assert C.main(["--nothing"]) == 2, "без режима — rc 2"


def a_seeds(C, mp, tmp):
    r = lambda t: (t[0], t[-1], len(t))  # noqa: E731
    A, S, L = C.CFG["admit"], C.CFG["smoke"], C.CFG["lock"]
    assert [r(A[k]) for k in ("null", "eff", "effw")] == [(95800, 95849, 50), (95850, 95869, 20), (95870, 95879, 10)], "допуск: диапазоны SEEDS.md"
    assert [r(S[k]) for k in ("null", "eff", "effw")] == [(84810, 84859, 50), (84860, 84879, 20), (84880, 84884, 5)], "smoke: диапазоны"
    assert [tuple(L[k]) for k in ("null", "eff", "effw")] == [(84885, 84886, 84887), (84888,), (84889,)], "lock-test: seeds"
    sets = [set(c[k]) for c in (A, S, L) for k in c]
    assert sum(map(len, sets)) == len(set().union(*sets)), "seeds допуска / smoke / lock пересекаются"
    ad = set().union(*[set(A[k]) for k in A])
    assert not ad & set(range(84800, 84900)) and not ad & set(range(85800, 85900)), "допуск пересекает разработку / тесты"
    assert (C.PRE_NULL, C.PRE_EFF, C.PRE_PIT, C.PRE_EFFW) == (84800, 84801, 84802, 84803), "seeds проверок --pre"


def a_files_fix(C, mp, tmp):
    need = {"models_v2/s18/wbr_data.py", "models_v2/s18/wbr_walk.py", "models_v2/s18/wbr_syn.py", "models_v2/s18/wbr_chk.py"} | {"docs/otchety/harj_struct/W15/BR/%s" % f for f in ("CARD.md", "DIFF.md", "REG.json", "SEEDS.md", "RISKS.md")}
    assert need <= set(C.FILES_FIX), "заморозка не охватывает модули / документы: %s" % sorted(need - set(C.FILES_FIX))
    assert C.ROLES == {"W15-BR1": "main", "W15-BRp": "abl", "W15-BRw": "ctrl"}, "роли"


def a_thresholds(S, mp, tmp):
    assert (S.B8_MAX, S.NZ_MIN, S.SH_MIN, S.SD_MIN, S.N_B8) == (0.50, 0.40, 0.50, 0.25, 5), "пороги условий допуска (CARD разд. 8)"


# ---- условия допуска (wbr_syn)
def a_cost(S, mp, tmp):
    rng = np.random.default_rng(85840)
    n = 30
    Ds = dict(rv=np.exp(rng.normal(0, .5, n)), F0=np.exp(rng.normal(0, .2, n)))
    F = Ds["F0"] * np.exp(rng.normal(0, .05, n))
    act, mk = np.ones(n, bool), np.zeros(n, bool)
    act[:5], mk[10] = False, True
    F[10] = 1e6
    pct, fin, a = S._cost(Ds, pd.DataFrame({"F": F, "active": act, "masked": mk}))
    exp = 100 * (KS.qlike(Ds["rv"][act & ~mk], F[act & ~mk]) / KS.qlike(Ds["rv"][act & ~mk], Ds["F0"][act & ~mk]) - 1)
    assert abs(pct - exp) < 1e-12 and fin and not a[10] and not a[:5].any(), "цена против W9: активные вне маски"
    F[3] = np.nan
    assert not S._cost(Ds, pd.DataFrame({"F": F, "active": act, "masked": mk}))[1], "F с NaN признан конечным"


def _null_run(S, mp, table, fin=True):
    mp.setattr(S, "run_var", lambda Ds, v, pool=None, th_of=None: None)
    it = iter(table)
    mp.setattr(S, "_cost", lambda Ds, df: (next(it)[0], fin, None))
    res = {}
    return S._null({"null": tuple(range(10))}, {"F0": np.ones(8)}, res), res


def _tab(c1, c2=0.0, c3=0.0, n=10, first=5):
    return [(c1 if i < first else c2, 0) if v == 0 else (c3, 0) for i in range(n) for v in range(3)]


def a_null_b8(S, mp, tmp):
    bad, res = _null_run(S, mp, _tab(0.9, 0.0))
    assert any("A-B8 " in b for b in bad) and abs(res["null_wbr1"]["b8"] - 0.9) < 1e-12, "A-B8: первые 5 > 0,50 не отказаны"


def a_null_b8w(S, mp, tmp):
    bad, res = _null_run(S, mp, _tab(0.0, 1.2))
    assert any("A-B8w" in b for b in bad) and not any("A-B8 " in b for b in bad), "A-B8w: среднее по 10 > 0,50 не отказано"


def a_null_ref_only(S, mp, tmp):
    assert _null_run(S, mp, _tab(0.0, 0.0, 5.0))[0] == [], "справочные ряды BRp / BRw влияют на допуск"
    assert _null_run(S, mp, _tab(0.1, 0.1, 0.1))[0] == [], "честный нуль отказан"


def a_null_finite(S, mp, tmp):
    bad, _ = _null_run(S, mp, _tab(0.1, 0.1, 0.1), fin=False)
    assert any("A-F" in b or "не конечен" in b for b in bad), "A-F: F не конечен / ≤ 0 не отказан"


def a_world(S, mp, tmp):
    D = H.world(BW)
    go = np.log(BW.oracle(D, "b") / D["F0"])
    sc = {"wbr1": 0.1, "wbrp": 1.0, "wbrw": 1.0}

    def run(Ds, v, pool=None, th_of=None):
        return pd.DataFrame({"F": Ds["F0"] * np.exp(sc[v] * go), "lnA": sc[v] * go, "active": np.ones(len(go), bool), "masked": D["mask"]})
    mp.setattr(S, "run_var", run)
    cfg, res = {"eff": (85840, 85841)}, {}
    bad = S._world(cfg, D, "eff", "b", res)
    a = ~D["mask"]
    Dss = [KS.with_rv(D, BW.eff(D, s, "b")) for s in cfg["eff"]]
    q0 = np.mean([KS.qlike(Ds["rv"][a], Ds["F0"][a]) for Ds in Dss])
    qo = np.mean([KS.qlike(Ds["rv"][a], (D["F0"] * np.exp(go))[a]) for Ds in Dss])
    qv = np.mean([KS.qlike(Ds["rv"][a], (D["F0"] * np.exp(0.1 * go))[a]) for Ds in Dss])
    assert abs(res["eff_wbr1"]["share_oracle"] - (q0 - qv) / (q0 - qo)) < 1e-9, "доля оракула ≠ (q̄_W9 − q̄)/(q̄_W9 − q̄_orc) со средними по реализациям (№ 187/198)"
    assert 0.1 < res["eff_wbr1"]["share_oracle"] < 0.4, "стенд: доля должна быть между 0,1 и 0,4"
    assert any("A-NZ" in b for b in bad) and any("A-SH" in b for b in bad), "A-NZ / A-SH не отказаны при слабом эффекте"
    sc["wbr1"] = 0.28      # sd-доля 0,28 ≥ 0,25, R²_shape = 1 − 0,72² = 0,48 < 0,50: отказ только по R²
    assert any("A-SH" in b for b in S._world(cfg, D, "eff", "b", {})), "A-SH: R²_shape < 0,50 не отказан"
    sc["wbr1"] = 1.0
    assert S._world(cfg, D, "eff", "b", {}) == [], "полный оракул отказан"
    sc["wbr1"], sc["wbrp"] = 1.0, 5.0
    assert S._world(cfg, D, "eff", "b", {}) == [], "справочный ряд BRp влияет на условие мира"


# ---- реальные (только чтение)
def a_real_shas(C, mp, tmp):
    s = C._shas()
    assert set(s["files"]) == set(C.FILES_FIX) and all(s["files"][f] == C._sha(H.ROOT / f) and s["files"][f] != "нет" for f in C.FILES_FIX), "files: sha ≠ файлам"
    cl = s["closure"]
    assert cl.get("store_sha256") == BW.STORE_SHA and SHARED in cl, "closure: склад / модуль BR"
    assert any(k.endswith("wbr_walk.py") for k in cl) and "data/regen/harj_struct/W9/X/W9-U1n.parquet" in cl and "data/regen/harj_struct/R/rck.parquet" in cl, "closure без wbr_walk / W9-U1n / rck"
    bars = C._bars_files()
    assert len(bars) == 2 * (2 + 16), "входы баров: SBER, IMOEX и 16 бумаг × (архив, новый период)"
    import os
    assert all(os.path.relpath(p, H.ROOT) in cl and cl[os.path.relpath(p, H.ROOT)] not in ("нет", "") for p in bars), "в замыкании нет sha баров (архив / новый период)"


def a_real_reg(C, mp, tmp):
    assert C.k_reg() == [], "REG.json не проходит разбор / роли / card_sha256"


def a_reg_tamper(C, mp, tmp):
    for f in ("CARD.md", "REG.json"):
        shutil.copy(H.BRD / f, tmp / f)
    mp.setattr(C, "OUTD", tmp)
    assert C.k_reg() == [], "копия REG.json + CARD.md (честная) отказана"
    (tmp / "CARD.md").write_text((tmp / "CARD.md").read_text(encoding="utf-8") + "\nправка\n", encoding="utf-8")
    assert C.k_reg(), "card_sha256 ≠ sha CARD.md не отказан"
    shutil.copy(H.BRD / "CARD.md", tmp / "CARD.md")
    r = json.loads((tmp / "REG.json").read_text(encoding="utf-8"))
    r["rows"][1]["role"] = "main"
    (tmp / "REG.json").write_text(json.dumps(r, ensure_ascii=False), encoding="utf-8")
    assert C.k_reg(), "роли ≠ ROLES не отказаны"


def a_connected_scan(C, mp, tmp):
    assert C.connected() is True, "W15/BR нет в таблице волн"
    assert GU.team_scan("BR") == [], "скан изоляции команды BR не пуст (честный код)"
    d = tmp / "models_v2/s18"
    d.mkdir(parents=True)
    (d / "wbr_x.py").write_text("import numpy as np\n\ndef f(x):\n    return np.roll(x, 1)\n", encoding="utf-8")
    assert GU.team_scan("BR", root=tmp), "np.roll (№ 173/181) не ловится сканом"
    (d / "wbr_x.py").write_text('def f():\n    return "CHECKPOINT"\n', encoding="utf-8")
    assert GU.team_scan("BR", root=tmp), "литерал CHECKPOINT не ловится сканом"


def a_snapshot(C, mp, tmp):
    (tmp / "A.md").write_text("1", encoding="utf-8")
    (tmp / "ADMIT.json").write_text("1", encoding="utf-8")
    skip = ("ADMIT.json", "ADMIT.lock", "FREEZE.json")
    base = C.snapshot(tmp, skip)
    (tmp / "ADMIT.json").write_text("2", encoding="utf-8")
    assert C.snapshot(tmp, skip) == base, "запись ADMIT.json (законная) меняет снимок"
    (tmp / "A.md").write_text("2", encoding="utf-8")
    assert C.snapshot(tmp, skip) != base, "правка документа BR не видна снимку (read_only слеп)"
    assert any("CHECKPOINT" in k for k in base) and any("ALL_TRIALS" in k for k in base) and any("rck" in k for k in base), "снимок не охраняет реестр / ключи / rck"


def a_level_pre(C, mp, tmp):
    """D1 (№ 205): `--pre` level на рабочем пути видит мутант (а) в строке применения (мир — синтетический склад, не реальный)."""
    C._C["D"] = H.world(BW)
    bad = C.k_level()
    assert any("mean_T A" in b for b in bad), "`--pre` level не видит мутанта (а): %s" % bad[:2]


def a_level_pre_honest(C, mp, tmp):
    C._C["D"] = H.world(BW)
    bad = C.k_level()
    assert bad == [], "честный `--pre` level не пуст: %s" % bad[:2]


HONEST = [a_no_freeze, a_tamper, a_order, a_repeat, a_exception, a_not_connected, a_readonly_flag, a_fail_flag, a_syn_fail, a_freeze_once, a_main_readonly, a_main_clean, a_main_routes,
          a_seeds, a_files_fix, a_real_shas, a_real_reg, a_reg_tamper, a_connected_scan, a_snapshot]
SYN_H = [a_thresholds, a_cost, a_null_b8, a_null_b8w, a_null_ref_only, a_null_finite, a_world]
MUT = {
    "BRc-m01_dopusk_bez_FREEZE": ([("    fb = frozen_bad(frz)\n    if fb:", "    fb = []\n    if fb:")], a_no_freeze),
    "BRc-m02_sverka_ne_vklyuchaet_files": ([('for g in ("files", "closure") for k in sorted', 'for g in ("closure",) for k in sorted')], a_tamper),
    "BRc-m03_sverka_obedinyonnym_slovarem_192": ([('    fr, now = json.loads(path.read_text(encoding="utf-8"))["sha256"], _shas()\n',
                                                   '    fr, now = json.loads(path.read_text(encoding="utf-8"))["sha256"], _shas()\n    fr, now = {"files": {**fr["files"], **fr["closure"]}, "closure": {}}, {"files": {**now["files"], **now["closure"]}, "closure": {}}\n')], a_tamper),
    "BRc-m04_zamok_posle_rascheta": ([('    lock.write_text(json.dumps({"v": "wbr-lock-1"', '    (lambda *a, **k: 0)(json.dumps({"v": "wbr-lock-1"'),
                                      ("    bad = (pre or _pre)()\n", '    bad = (pre or _pre)()\n    lock.write_text("{}")\n')], a_order),
    "BRc-m05_povtor_dopuska_razreshen": ([("    if out.exists() or lock.exists():\n        raise SystemExit(\"%s или", "    if False:\n        raise SystemExit(\"%s или")], a_repeat),
    "BRc-m06_isklyuchenie_snimaet_zamok": ([("    bad = (pre or _pre)()\n", "    try:\n        bad = (pre or _pre)()\n    except BaseException:\n        lock.unlink()\n        raise\n")], a_exception),
    "BRc-m07_bez_tablitsy_voln": ([("    if not connected():\n        raise SystemExit(\"W15/BR", "    if False:\n        raise SystemExit(\"W15/BR")], a_not_connected),
    "BRc-m08_read_only_vsegda": ([("    ro = snapshot(out.parent, (out.name, lock.name, frz.name)) == before", "    ro = True")], a_readonly_flag),
    "BRc-m09_krasnoe_ne_snimaet_dopusk": ([("    ok = ro and not any(bad.values())\n    rec", "    ok = ro\n    rec")], a_fail_flag),
    "BRc-m10_syn_ne_uchityvaetsya": ([('    bad["syn"] = b\n', '    bad["syn"] = []\n')], a_syn_fail),
    "BRc-m11_zamorozka_perezapisyvaetsya": ([("    if path.exists() or out.exists() or lock.exists():", "    if False:")], a_freeze_once),
    "BRc-m12_main_ro_vsegda": ([("    ro = snapshot() == before", "    ro = True")], a_main_readonly),
    "BRc-m13_seeds_dopuska_v_razrabotke": ([("null=tuple(range(95800, 95850))", "null=tuple(range(84810, 84860))")], a_seeds),
    "BRc-m14_seeds_dopuska_v_testah": ([("eff=tuple(range(95850, 95870))", "eff=tuple(range(85850, 85870))")], a_seeds),
    "BRc-m15_zamorozka_bez_walk": ([('"wbr_walk.py", ', "")], a_files_fix),
    "BRc-m16_admit_so_smoke_seeds": ([('return admit(CFG["admit"], ADMIT, LOCK, FREEZE)', 'return admit(CFG["smoke"], ADMIT, LOCK, FREEZE)')], a_main_routes),
    "BRc-m17_zamykanie_bez_novogo_perioda_barov": ([(' + [s.new_path(t) for t in ("SBER", "IMOEX") + WBD.PAP]', "")], a_real_shas),
    "BRc-m18_roli_BRp_main": ([('"W15-BRp": "abl"', '"W15-BRp": "main"')], a_files_fix),
    "BRc-m19_card_sha_ne_sveryaetsya": ([('card = r.get("card_sha256") == _sha(OUTD / "CARD.md")', "card = True")], a_reg_tamper),
    "BRc-m20_snapshot_bez_dokumentov": ([("    fs += [p for p in sorted(outd.glob(\"*\")) if p.is_file() and p.name not in skip]\n", "")], a_snapshot),
    "BRc-m21_snapshot_bez_reestra": ([("fs = [REG.CKPT, REG.TRIALS, WFD.RCK] + ", "fs = [WFD.RCK] + ")], a_snapshot),
    "BRc-m23_zamok_do_sverki_zamorozki": ([("    fb = frozen_bad(frz)\n    if fb:", '    lock.write_text("{}")\n    fb = frozen_bad(frz)\n    if fb:')], a_tamper),
    "BRc-m22_zamykanie_bez_sklada": ([('    out["store_sha256"] = BW.STORE_SHA\n', "")], a_real_shas),
}
MUT_SYN = {
    "BRs-m31_porog_B8_1_5": ([("B8_MAX, NZ_MIN, SH_MIN, SD_MIN, N_B8 = 0.50,", "B8_MAX, NZ_MIN, SH_MIN, SD_MIN, N_B8 = 1.50,")], a_null_b8),
    "BRs-m32_B8_po_vsem": ([("b8=float(c[:nb].mean())", "b8=float(c.mean())")], a_null_b8),
    "BRs-m33_B8w_snyat": ([('            bad += [] if r["mean_all"] <= B8_MAX else', '            bad += [] if True else')], a_null_b8w),
    "BRs-m34_uslovie_na_BRw": ([('cond = v == "wbr1"\n        print', 'cond = v == "wbrw"\n        print')], a_null_ref_only),
    "BRs-m35_porog_NZ_005": ([("B8_MAX, NZ_MIN, SH_MIN, SD_MIN, N_B8 = 0.50, 0.40,", "B8_MAX, NZ_MIN, SH_MIN, SD_MIN, N_B8 = 0.50, 0.05,")], a_world),
    "BRs-m36_porog_SH_minus": ([("0.40, 0.50, 0.25, 5", "0.40, -1.0, 0.25, 5")], a_world),
    "BRs-m37_dolya_bez_znamenatelya_orakula": ([("share_oracle=(m0 - mv) / (m0 - mo)", "share_oracle=(m0 - mv) / m0")], a_world),
    "BRs-m38_uslovie_na_BRp": ([('cond = wn == "eff" and v == "wbr1"', 'cond = wn == "eff" and v == "wbrp"')], a_world),
    "BRs-m39_cena_s_maskoj": ([('    a, F = (df["active"] & ~df["masked"]).to_numpy(), df["F"].to_numpy()', '    a, F = df["active"].to_numpy(), df["F"].to_numpy()')], a_cost),
    "BRs-m40_znamenatel_po_odnoj_realizatsii": ([("m0, mo = float(np.mean(q0)), float(np.mean(qo))", "m0, mo = float(q0[0]), float(qo[0])")], a_world),
    "BRs-m41_dolya_na_urovne_do_sloev": ([('q[v].append(KS.qlike(Ds["rv"][a], df["F"].to_numpy()[a]))', 'q[v].append(KS.qlike(Ds["rv"][a], Ds["F0"][a]))')], a_world),
    "BRs-m42_konechnost_ne_proveryaetsya": ([('bad += [] if fin else ["%s: F не конечен или ≤ 0 (нуль, seed %d)" % (v, sd)]', "bad += []")], a_null_finite),
}


@pytest.mark.parametrize("c", HONEST, ids=lambda f: f.__name__)
def test_honest_chk(tmp_path, monkeypatch, c):
    c(C0, monkeypatch, tmp_path)


@pytest.mark.parametrize("c", SYN_H, ids=lambda f: f.__name__)
def test_honest_syn(tmp_path, monkeypatch, c):
    c(S0, monkeypatch, tmp_path)


def test_control_copy_clean(tmp_path, monkeypatch):
    C = H.mutant(tmp_path, "wbr_chk", [], "ctl")
    for c in [a_no_freeze, a_tamper, a_order, a_repeat, a_exception, a_not_connected, a_readonly_flag, a_fail_flag, a_syn_fail, a_freeze_once, a_main_readonly, a_main_clean, a_main_routes,
              a_seeds, a_files_fix, a_snapshot]:
        (tmp_path / c.__name__).mkdir()
        with monkeypatch.context() as mp:
            c(C, mp, tmp_path / c.__name__)
    S = H.mutant(tmp_path, "wbr_syn", [], "ctl")
    for c in SYN_H:
        with monkeypatch.context() as mp:
            c(S, mp, tmp_path)


@pytest.mark.parametrize("k", list(MUT), ids=list(MUT))
def test_chk_mutant_caught(tmp_path, monkeypatch, k):
    pairs, check = MUT[k]
    C = H.mutant(tmp_path, "wbr_chk", pairs)
    with pytest.raises(CAUGHT):
        check(C, monkeypatch, tmp_path)


@pytest.mark.parametrize("k", list(MUT_SYN), ids=list(MUT_SYN))
def test_syn_mutant_caught(tmp_path, monkeypatch, k):
    pairs, check = MUT_SYN[k]
    S = H.mutant(tmp_path, "wbr_syn", pairs)
    with pytest.raises(CAUGHT):
        check(S, monkeypatch, tmp_path)


def test_pre_level_d1(tmp_path, monkeypatch):
    """D1 (№ 205): `--pre` level: честный путь пуст; мутант (а) в строке применения (копия `wbr_walk`) краснит `--pre` level (BW подменён в копии `wbr_chk`)."""
    C = H.mutant(tmp_path, "wbr_chk", [], "h")
    a_level_pre_honest(C, monkeypatch, tmp_path)
    C2 = H.mutant(tmp_path, "wbr_chk", [], "m")
    C2.BW = H.mutant(tmp_path, "wbr_walk", [("lnA[okR], m, nclip = SM.final(hT, hR)", "hc = hT.mean()\n            lnA[okR], m, nclip = np.clip(hR - hc, (hT - hc).min(), (hT - hc).max()), hc, 0")], "w")
    a_level_pre(C2, monkeypatch, tmp_path)
    with pytest.raises(AssertionError):
        a_level_pre(C, monkeypatch, tmp_path)      # честный: стенд не краснит


def _cli(path, *args):
    import os
    return subprocess.run([sys.executable, "-W", "ignore", str(path)] + list(args), capture_output=True, text=True, cwd=H.ROOT, env=dict(os.environ, PYTHONPATH=str(H.ROOT)), timeout=300)


def test_cli_main_guard_honest_and_mutants(tmp_path):
    r = _cli(H.S18 / "wbr_chk.py", "--bogus")
    assert r.returncode == 2 and "W15-BR" in r.stdout, "chk: честный CLI"
    W = H.mutant(tmp_path, "wbr_chk", [('if __name__ == "__main__":', "if False:")])
    r = _cli(W.__file_copy__, "--pre")
    assert r.returncode == 0 and "pre: ok" not in r.stdout, "мутант без __main__ должен молча выходить с rc 0, не считая проверок (стенд № 187)"


def test_guard_detects_change(tmp_path):
    f = tmp_path / "x.json"
    f.write_text("1")
    a = H.guard_snapshot([f, tmp_path / "нет"])
    f.write_text("2")
    assert a != H.guard_snapshot([f, tmp_path / "нет"]), "сторож слеп к изменению файла"
    (tmp_path / "нет").mkdir()
    assert H.guard_snapshot([f, tmp_path / "нет"]) != a, "сторож слеп к появлению каталога"
    (tmp_path / "нет" / "y").write_text("1")
    b = H.guard_snapshot([f, tmp_path / "нет"])
    (tmp_path / "нет" / "y").write_text("2")
    assert H.guard_snapshot([f, tmp_path / "нет"]) == b, "стенд: сторож сверяет имена каталога, а не содержимое выходов"
