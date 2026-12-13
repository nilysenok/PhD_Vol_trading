"""AL-TUNE-T, тестировщик: мутанты правил Н.2 и Н.3 — AL-M5 (R / порог выбран по результатам или по проверочному набору) и AL-M19 (R по прохождению, z ≠ 1,645, порог ≠ 0,075)
(S_AL_SPEC разд. 5.5, 8; GATES_AL N.G2). Мутант — копия `al_tune.py` в tmp (`H.mutant`, состояние процесса возвращается, № 185), подменена точечно; число вхождений проверяется.
`holds(mod)` — те же известные ответы, что в `test_s18_al_tune_rules.py` (R, флаг, ŝd, d̄, границы с t = 1,753, знак), на модуле `mod`: на боевом проходит, на каждом мутанте обязан упасть.
Реальные данные не читаются, ничего не пишется (класс № 145)."""
import pytest

import test_s18_al_h as H
import test_s18_al_tune_h as TH
import test_s18_al_tune_rules as TR


@pytest.fixture(scope="module", autouse=True)
def _env():
    yield
    TH.reset()


CASES = [(0.1, 0.12), (0.2, 0.1), (0.1, 0.3), (0.3, 0.4), (0.5, 0.45)]


def holds(mod):
    for sd in (0.12, 0.19, 0.3, 0.4, 0.45, 0.0, 0.18, 0.26, 0.5):
        assert mod.pick_R(sd) == TR.ref_R(sd), sd
    for A, B in CASES:
        F, new, _, d = TR.build(A, B, 0.1, 0.2)
        t = TH.table(mod.derive(F))
        assert (t["N3.R"], t["N3.flag_high_spread"]) == (TR.ref_R(max(A, B))[0], float(TR.ref_R(max(A, B))[1])), (A, B)
        assert t["N3.sd_hat"] == pytest.approx(max(new["mem"].std(ddof=1), new["int"].std(ddof=1)), rel=1e-12)
        assert t["N2.lo"] == pytest.approx(d.mean() - 1.753 * d.std(ddof=1) / 4.0, rel=1e-12) and t["N2.d_bar"] == pytest.approx(d.mean(), rel=1e-12)
    for dm, ds in ((0.1, 0.2), (0.1, 0.23), (-0.1, 0.2), (0.05, 0.05)):
        F, _, _, d = TR.build(0.2, 0.1, dm, ds)
        t = TH.table(mod.derive(F))
        assert t["N2.pass"] == float(d.mean() > 0 and d.mean() - 1.753 * d.std(ddof=1) / 4.0 > 0)
        assert t["N3.R"] == 32                                      # R не зависит ни от прохождения Н.2, ни от d̄ (AL-M19, AL-M5)
    F, *_ = TR.build(0.2, 0.1, 0.1, 0.2, sd_old=3.0)
    assert TH.table(mod.derive(F))["N3.sd_hat"] == pytest.approx(0.2)   # с. о. новой процедуры, не старой


def test_real_module_holds():
    holds(TH.T())


CONST = "T95, Z, THR, GRID = 1.753, 1.645, 0.075, (16, 32, 64, 96)"
MUTANTS = {
    "M19 z=1,96": [(CONST, "T95, Z, THR, GRID = 1.753, 1.96, 0.075, (16, 32, 64, 96)", 1)],
    "M19 z=1,28": [(CONST, "T95, Z, THR, GRID = 1.753, 1.28, 0.075, (16, 32, 64, 96)", 1)],
    "M19 порог 0,1": [(CONST, "T95, Z, THR, GRID = 1.753, 1.645, 0.1, (16, 32, 64, 96)", 1)],
    "M19 порог 0,05": [(CONST, "T95, Z, THR, GRID = 1.753, 1.645, 0.05, (16, 32, 64, 96)", 1)],
    "M19 сетка без 32": [(CONST, "T95, Z, THR, GRID = 1.753, 1.645, 0.075, (16, 64, 96)", 1)],
    "M19 R по прохождению Н.2": [("R, flag = pick_R(sh)", "R, flag = (16, False) if (db > 0 and lo > 0) else pick_R(sh)", 1)],
    "M19 R всегда 96": [("R, flag = pick_R(sh)", "R, flag = 96, False", 1)],
    "M19 без корня из R": [("z * sd / math.sqrt(R) <= thr", "z * sd / R <= thr", 1)],
    "M19 флаг не ставится": [("return grid[-1], True", "return grid[-1], False", 1)],
    "M5 порог из результатов": [("R, flag = pick_R(sh)", "R, flag = pick_R(sh, thr=THR + abs(db))", 1)],
    "M5 ŝd по старой процедуре": [('share(F, s, r, "new") for r in rs], ddof=1)', 'share(F, s, r, "old") for r in rs], ddof=1)', 1)],
    "M5 ŝd = min вместо max": [("sh = max(sds.values())", "sh = min(sds.values())", 1)],
    "ŝd ddof=0": [('share(F, s, r, "new") for r in rs], ddof=1)', 'share(F, s, r, "new") for r in rs], ddof=0)', 1)],
    "Н.2 t=2,131": [(CONST, "T95, Z, THR, GRID = 2.131, 1.645, 0.075, (16, 32, 64, 96)", 1)],
    "Н.2 знак разности": [('share(F, "mem", r, "new") - share(F, "mem", r, "old")', 'share(F, "mem", r, "old") - share(F, "mem", r, "new")', 1)],
    "Н.2 только d̄ > 0": [("float(db > 0 and lo > 0)", "float(db > 0)", 1)],
}


@pytest.mark.parametrize("name", list(MUTANTS))
def test_mutant_is_caught(tmp_path, name):
    with H.mutant("tune", MUTANTS[name], tmp_path) as m:
        with pytest.raises(AssertionError):
            holds(m)


def test_m5_derive_has_no_hidden_input_besides_F():
    import inspect
    sig = inspect.signature(TH.T().derive)
    assert list(sig.parameters) == ["F", "nrep"] and sig.parameters["nrep"].default == 16
    assert list(inspect.signature(TH.T().pick_R).parameters) == ["sd", "z", "thr", "grid"]
