"""Тестировщик C7, лист T: регистрация (`reg`), лестница (`ladder`), хэш кода, детерминизм LightGBM. Мутанты карточек: h1 № 19 (частично: ключ params_sha), 22, 23 (N по своим строкам),
24, 25 (данные правила), 26 (K1 не регистрируется); h5 № 20, 23, 24, 25; h22 № 16, 18, 20 (ворота); классы № 174, 178, 217, 152. Боевой реестр тесты не пишут."""
from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pytest

import test_gl3v_t4c7_t_mut as MU
from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c7 import gbm as GB, ladder as LD, lin as LN, reg as RG


@pytest.fixture(autouse=True)
def no_real_registry_writes(monkeypatch):
    """Запись на путь `REESTR.csv` (в том числе путь по умолчанию) — отказ; временные реестры пишутся."""
    real, rec = reestr.register, reestr.record

    def guard(fn, pos):
        def wrapped(*a, **k):
            if Path(k.get("path", a[pos] if len(a) > pos else reestr.REESTR)).resolve() == Path(reestr.REESTR).resolve():
                raise AssertionError("тест пишет в боевой реестр")
            return fn(*a, **k)
        return wrapped
    monkeypatch.setattr(reestr, "register", guard(real, 7))
    monkeypatch.setattr(reestr, "record", guard(rec, 2))


@pytest.fixture
def fake_sha(monkeypatch):
    monkeypatch.setattr(RG, "params_sha", lambda: "p" * 64)


def rows(p):
    return reestr.read(p)


def test_t35_registration_after_result_refused_and_nothing_written_before_refusal_h1_n24_h5_n25_h22_n18(tmp_path, fake_sha):
    """Мутанты: регистрация после результата `T4C7*` допущена; запись пар идёт раньше отказа по входам (№ 174)."""
    def after_result():
        p = tmp_path / "a.csv"
        p.unlink(missing_ok=True)
        RG.register(p, dry=False, pairs=[("T4C7H1.B0", 1)])
        reestr.record("T4C7H1.B0", 0.28, p, h=1)
        MU.must_raise(RG.Refusal, lambda: RG.register(p, dry=False, pairs=[("T4C7H1.ANC", 1)]))
        assert len(rows(p)) == 2
    MU.caught(after_result, (RG, "_check", ('r["kind"] == "res" and r["id"].startswith(PREFIX)', "False")))

    def refusal_before_write():
        p = tmp_path / "b.csv"
        p.unlink(missing_ok=True)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(RG, "params_sha", lambda: (_ for _ in ()).throw(RG.Refusal("нет входов")))
            MU.must_raise(RG.Refusal, lambda: RG.register(p, dry=False))
        assert not p.exists(), "запись пар до отказа (нет входов)"
    late = [("sp, sc = params_sha(), code_sha()", 'sp, sc = "x" * 64, code_sha()'), ("\n    return pairs", "\n    params_sha()\n    return pairs")]
    MU.caught(refusal_before_write, (RG, "register", *late))


def test_t36_n_counts_own_rows_only_not_all_not_the_tail_h1_n23_h5_n24_n178(tmp_path, fake_sha):
    """Мутанты: N цикла — все строки реестра; N — строки любых циклов `T4C*`; результаты считаются регистрациями."""
    p = tmp_path / "n.csv"
    RG.register(p, dry=False)
    for cyc in ("T4C6H1.B0", "T4C8H5.B0"):
        reestr.register(cyc, "T4", cyc[2:4], "dev", "a", "b", "", p, h=int(cyc[5]))
    reestr.record("T4C7H1.B0", 0.28, p, h=1)                                              # результат своей пары — не регистрация

    def check():
        assert RG.n_own(p) == 47 and len(rows(p)) == 50 and RG.n_own(tmp_path / "нет.csv") == 0
    MU.caught(check, (RG, "n_own", ("return len(own_pairs(path))", "return len(reestr.read(path))")))
    MU.caught(check, (RG, "own_pairs", ('r["id"].startswith(PREFIX)', 'r["id"].startswith("T4C")')))


def test_t37_k1_and_k1p_are_not_registered_without_owner_yes_h1_n26_h5_h22(tmp_path, fake_sha):
    """Мутант: K1 / K1p внесены в перечень лестницы — регистрация допускает исполнение условного блока без «да» владельца (79)."""
    def check():
        assert not any(i.endswith((".K1", ".K1p")) for i, _ in LD.all_registered()) and set(LD.DEFERRED) == {"K1", "K1p"}
        for k in ("K1", "K1p"):
            MU.must_raise(RG.Refusal, lambda: RG.register(tmp_path / "k.csv", dry=True, pairs=[(f"T4C7H1.{k}", 1)]))
    MU.caught(check, (LD, "IDS", ("=", {**LD.IDS, 1: LD.IDS[1] + ("K1",)})))
    MU.caught(check, (LD, "IDS", ("=", {**LD.IDS, 1: LD.IDS[1] + ("K1p",)})))


def sha_check(tmp_path):
    """Хэш кода покрывает пакет t4c7, `proc_r*.py` и `rule.py` (№ 217): правка любого из них меняет `code_sha`."""
    names = {p.name for p in RG.code_files()}
    assert {"walk.py", "ladder.py", "lin.py", "gbm.py", "s_op.py", "inputs.py", "feat_h1.py", "feat_h5.py", "feat_h22.py", "cp_load.py", "cp_decomp.py"} <= names
    assert not {"reg.py", "run.py", "run_full.py"} & names and {p.name for p in RG.EXTRA} >= {"proc_r.py", "proc_r_loss.py", "rule.py"}
    f = tmp_path / "rule.py"
    f.write_text("x = 1\n")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(RG, "EXTRA", (f,))
        a = RG.code_sha()
        f.write_text("x = 2\n")
        assert RG.code_sha() != a, "правка rule.py / proc_r не меняет code_sha"


def test_t38_code_sha_covers_proc_r_rule_and_package_h1_n_217(tmp_path):
    """Мутанты: в хэш не входят `proc_r*` и `rule.py`; из хэша выпали модули пакета (walk.py)."""
    MU.caught(lambda: sha_check(tmp_path), (RG, "code_sha", ("[*code_files(), *EXTRA]", "code_files()")))
    MU.caught(lambda: sha_check(tmp_path), (RG, "NOT_CODE", ("=", ("reg.py", "run.py", "run_full.py", "walk.py"))))


def b0_check():
    """B0 цикла 5 входит в params_sha как unit-ряд (`T4C5H{h}.unit_O.pkl`), а не как живой манифест FIX (№ 222 (б))."""
    fl = [str(p) for p in RG.inputs_of()]
    for h in LD.HS:
        assert any(f.endswith(f"T4C5H{h}.unit_h{h}_O.pkl") for f in fl), f"h{h}: нет unit-ряда B0 в params_sha"
    assert not any("/FIX/" in f or f.endswith(".json") for f in fl), "в params_sha живой FIX"


def test_t39_params_sha_reads_b0_from_unit_series_not_live_fix_h1_n19_h5_n20_h22_n16():
    """Мутант: ключ входов берёт B0 из живого FIX вместо unit-ряда. Чтение B0 в счёте / отчёте — отложено до K7-11 / K7-12."""
    mut = ('OUT / f"T4C5H{h}.{k}_h{h}{s}.pkl" for h in LD.HS for k, s in (("unit", "_O"), ("full_in", ""))',
           'I.FIX / f"FIX_h{h}.json" for h in LD.HS for k, s in (("unit", "_O"),)')
    MU.caught(b0_check, (RG, "inputs_of", mut))


def test_t40_ladder_rule_constants_recipes_and_controls_h1_n5_n14_n15_n25_h5_n16_n17_n26_h22_n12_n13_n20():
    """Данные правила принятия и рецепты контролей (применение — K7-11/12): мутанты — порог p, порядок цепочки, `better`, ворота, сдвиг LINk / GBMp, блоки к2, число перестановок."""
    def check():
        assert LD.P_LIM == 0.10 and LD.SHIFT == 252 and LD.CHAIN == {1: ("GBM", "LIN", "ANC"), 5: ("GBM", "LIN", "ANC"), 22: ("LIN", "ANC")}
        assert LD.RULES["GBM"]["better"] == ("LIN", "ANC", "LINk", "GBMp") and LD.RULES["LIN"]["better"] == ("ANC", "LINk") and LD.RULES["ANC"]["better"] == ()
        assert LD.GATE == {1: "B0", 5: None, 22: "B0"}
        for h in LD.HS:
            r = LD.recipe
            assert r(h, "LINk")["shift"] == "x" and r(h, "LINk")["kind"] == "lin"           # сдвиг блоков x и r на 252; ℓ и ядро не сдвинуты
            assert r(h, "C2k")["block_len"] == (66 if h == 22 else 22) and r(h, "C2k")["seeds"] == tuple(range(1, 20))
            assert r(h, "ANC")["blocks"] == () and r(h, "LIN")["shift"] is None
        for h in (1, 5):
            assert LD.recipe(h, "GBMp")["shift"] == "tree" and LD.recipe(h, "GBMp")["kind"] == "gbm"   # сдвинуты входы деревьев, LIN-часть прежняя
        assert LD.recipe(1, "GBM.nr")["tree_drop"] == ("r",) and LD.recipe(1, "D1H")["use_ell"] is False
    MU.caught(check, (LD, "P_LIM", ("=", 0.20)))
    MU.caught(check, (LD, "CHAIN", ("=", {**LD.CHAIN, 1: ("LIN", "GBM", "ANC")})))
    MU.caught(check, (LD, "RULES", ("=", {**LD.RULES, "GBM": dict(LD.RULES["GBM"], better=("ANC", "LINk", "GBMp"))})))
    MU.caught(check, (LD, "GATE", ("=", {**LD.GATE, 22: None})))
    MU.caught(check, (LD, "recipe", ('"LINk": dict(base, blocks=allb, shift="x")', '"LINk": dict(base, blocks=allb, shift=None)')))
    MU.caught(check, (LD, "recipe", ('shift="tree"', 'shift="x"')))
    MU.caught(check, (LD, "recipe", ("block_len=66 if h == 22 else 22", "block_len=22")))
    MU.caught(check, (LD, "recipe", ("seeds=tuple(range(1, 20))", "seeds=tuple(range(1, 10))")))


def gbm_rows(n=1200, seed=0):
    rng = np.random.default_rng(seed)
    tk = np.repeat([0, 1], n // 2)
    ell, z = rng.normal(0, 0.5, n), rng.normal(size=(n, 2))
    base = -9.0 + 0.2 * tk
    y = np.exp(base + 0.3 * np.sign(ell * z[:, 0])) * rng.gamma(60.0, 1 / 60.0, n)
    return LN.Rows(tk, ell, z, base, y)


def lightgbm_check():
    rows, spy = gbm_rows(), {"train": [], "predict": []}
    des = GB.GbmDesign()
    lin = des.lin.fit(rows, 1e-2)
    with pytest.MonkeyPatch.context() as mp:
        orig_train, orig_pred = lgb.train, lgb.Booster.predict
        mp.setattr(lgb, "train", lambda params, *a, **k: spy["train"].append(params) or orig_train(params, *a, **k))
        mp.setattr(lgb.Booster, "predict", lambda self, *a, **k: spy["predict"].append(k) or orig_pred(self, *a, **k))
        g1, g2 = des.fit(rows, 50, lin), des.fit(rows, 50, lin)
        try:
            h1, h2 = des.h(g1, rows), des.h(g2, rows)
        except KeyError as e:                                                             # потоки прогноза не заданы в параметрах
            raise AssertionError(f"параметры LightGBM неполны: {e}") from e
    assert len(spy["train"]) == 2 and all(p.get("deterministic") is True and p.get("force_row_wise") is True and p.get("num_threads") == 2 and p.get("seed") == 42
                                          for p in spy["train"])
    assert all(k.get("num_threads") == 2 for k in spy["predict"]) and np.array_equal(h1, h2)    # потоки заданы явно, два прогона побитно равны


def test_t41_lightgbm_deterministic_two_threads_explicit_h1_n22_h5_n23():
    """Мутанты: `deterministic` выключен; потоки по умолчанию (0) в обучении; параметры не переданы в обучение; потоки прогноза не заданы (№ 152)."""
    MU.caught(lightgbm_check, (GB, "PARAMS", ("=", {**GB.PARAMS, "deterministic": False})))
    MU.caught(lightgbm_check, (GB, "PARAMS", ("=", {**GB.PARAMS, "num_threads": 0})))
    MU.caught(lightgbm_check, (GB.GbmDesign, "__init__", ("dict(PARAMS if params is None else params)", "{}")))
    MU.caught(lightgbm_check, (GB.GbmDesign, "h", ('raw_score=True, num_threads=self.params["num_threads"]', "raw_score=True")))
