"""Тестировщик C8 (kodir-T): мутанты О6, О7, О8, О9, О10, О11, О12 (часть без счёта) и раздел 5 карточек («не исполняются») для `ladder.py`, `reg.py`, `lin_full.py`.

Форма: `check_*` проходит на честном коде и обязан упасть на подмене; подмена — `pytest.MonkeyPatch.context` (восстанавливается при выходе, № 43/52/110) или копия в `tmp_path`.
Реестр — только копия в `tmp_path`; боевой `REESTR.csv` защищён автоматической заглушкой (№ 226). Что требует счёта (`run.py`, `perm.py`, `rep.py`) — в TESTY_C8.md «отложен»."""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c8 import ladder as LD, lin_full as LF, reg as RG
from tests.test_gl3v_t4c8_b_linfull import META, _frames

BAD = (Exception, pytest.fail.Exception)                                              # `pytest.raises` внутри check падает как Failed


@pytest.fixture(autouse=True)
def no_real_registry_writes(monkeypatch):
    real, rec = reestr.register, reestr.record

    def guard(fn, pos):
        def wrapped(*a, **k):
            path = k.get("path", a[pos] if len(a) > pos else reestr.REESTR)
            if Path(path).resolve() == Path(reestr.REESTR).resolve():
                raise AssertionError("тест пишет в боевой реестр")
            return fn(*a, **k)
        return wrapped

    monkeypatch.setattr(reestr, "register", guard(real, 7))
    monkeypatch.setattr(reestr, "record", guard(rec, 2))


@pytest.fixture
def fake_inputs(monkeypatch):
    monkeypatch.setattr(RG, "params_sha", lambda: "p" * 64)
    monkeypatch.setattr(RG, "pin_check", lambda: None)


def caught(check, apply):
    """`apply(m)` подкладывает мутант через MonkeyPatch; `check` обязан упасть; всё восстанавливается при выходе."""
    with pytest.MonkeyPatch.context() as m:
        apply(m)
        try:
            check()
        except BAD:
            return
    raise AssertionError("мутант не пойман: проверка прошла на подложенной ошибке")


def _set(h, i, **kw):
    """Подмена записи лестницы: поля role, cond, n, formula."""
    def apply(m):
        r, c, n, f = LD._S[h][i]
        m.setitem(LD._S[h], i, (kw.get("role", r), kw.get("cond", c), kw.get("n", n), kw.get("formula", f)))
    return apply


# ---------- О6: «без параметров» — вес ½, без S и R ----------
PARAM_FREE = [(1, "HH½"), (1, "HHk½"), (1, "HH½p"), (5, "P5½"), (5, "P5½p"), (22, "M22"), (22, "M22p")]


def check_param_free_steps():
    for h, i in PARAM_FREE:
        f = LD.formula_of(h, i)
        assert LD.n_params(h, i) == 0 and LD.is_conditional(h, i), (h, i)
        assert "S_i(" not in f and "w·" not in f and "λ" not in f and "θ" not in f, f"{i}: в формуле параметр, S или R: {f}"
        assert f.count("½") >= 2 or "√" in f, f"{i}: вес не ½"


def test_O6_honest_param_free_steps():
    check_param_free_steps()


@pytest.mark.parametrize("h,i", PARAM_FREE)
def test_O6_mutant_param_free_step_gets_weight_is_caught(h, i):
    caught(check_param_free_steps, _set(h, i, n=18))
    caught(check_param_free_steps, _set(h, i, formula="ln F = ln a + S_i(a_i + w·ℓ), w ∈ [0, 1], R"))


# ---------- О7 (часть без счёта): плацебо сдвигает канал/поправку, а не ядро и не B0 ----------
PLACEBO = [(1, "HHp"), (1, "HH½p"), (5, "ANC-Lp"), (5, "P5½p"), (22, "P22p"), (22, "M22p"), (22, "HK22p")]


def check_placebo_formulas():
    for h, i in PLACEBO:
        f = LD.formula_of(h, i)
        assert "252" in f and LD.role_of(h, i) == "ctrl", (h, i, f)
        assert not re.search(r"(F_B0|B0|ядро|core|F⁰)\s*(сдвинут|\(−252\))", f.replace("ln ", "")) or i in ("HK22p", "ANC-Lp", "P5½p"), f"{i}: сдвинуто ядро или B0"
        assert "F_B0(−252)" not in f and "B0 сдвинут" not in f and "−252) − ln F_B0" not in f.replace("A_LIN(−252)", ""), f"{i}: сдвинут B0"
    assert "A_LIN(−252)" in LD.formula_of(1, "HHp") and "F⁰(−252)" not in LD.formula_of(1, "HHp")       # сдвигается поправка C7, ядро текущее
    assert "L(−252)" in LD.formula_of(5, "P5½p") and "ln X сдвинут" in LD.formula_of(22, "P22p")


def test_O7_honest_placebo_formulas_shift_channel_only():
    check_placebo_formulas()


def test_O7_mutant_placebo_shifts_b0_is_caught():
    caught(check_placebo_formulas, _set(1, "HHp", formula="плацебо HH: ℓ = ln F⁰ + ln A_LIN(−252) − ln F_B0(−252)"))


def test_O7_mutant_placebo_shifts_kernel_is_caught():
    caught(check_placebo_formulas, _set(1, "HHp", formula="плацебо HH: ℓ = ln F⁰(−252) + ln A_LIN(−252) − ln F_B0"))


def test_O7_mutant_placebo_without_shift_is_caught():
    caught(check_placebo_formulas, _set(22, "P22p", formula="плацебо P22: ln X, L текущий"))


# ---------- О8: HHk — ядро F⁰ без поправки C7, не LIN ----------
def check_hhk_is_kernel_only():
    for i in ("HHk", "HHk½"):
        f = LD.formula_of(1, i)
        assert "F⁰" in f and "LIN" not in f, f"{i}: контроль содержит LIN: {f}"
        assert LD.role_of(1, i) == "ctrl"
    assert "без поправки C7" in LD.formula_of(1, "HHk")


def test_O8_honest_hhk_kernel_only():
    check_hhk_is_kernel_only()


def test_O8_mutant_hhk_with_lin_is_caught():
    caught(check_hhk_is_kernel_only, _set(1, "HHk", formula="контроль HH: ℓ_K = ln F_LIN − ln F_B0"))
    caught(check_hhk_is_kernel_only, _set(1, "HHk½", formula="√(F_B0·F_LIN)"))


# ---------- О12 (часть без счёта): порядок цепочки упрощения h5 ANC → ANC-L → ANC-Ly → P5½ ----------
def check_chain_order_h5():
    ids = LD.ids(5)
    assert ids.index("ANC-L") < ids.index("ANC-Ly") < ids.index("P5½")
    assert not LD.is_conditional(5, "ANC-L") and LD.is_conditional(5, "ANC-Ly") and LD.is_conditional(5, "P5½")
    assert ids[0] == "B0" and LD.role_of(5, "B0") == "ctrl"                          # база сравнения — ANC C7, а не текущая простейшая


def test_O12_honest_chain_order():
    check_chain_order_h5()


def test_O12_mutant_chain_reordered_is_caught():
    def swap(m):
        t = list(LD.IDS[5])
        a, b = t.index("ANC-Ly"), t.index("P5½")
        t[a], t[b] = t[b], t[a]
        m.setitem(LD.IDS, 5, tuple(t))
    caught(check_chain_order_h5, swap)
    caught(check_chain_order_h5, _set(5, "ANC-Ly", cond=False))


# ---------- раздел 5 карточек: что не исполняется — не в лестнице и не в пакете ----------
FORBIDDEN_IDS = {
    1: ["B10", "X1", "Z", "A5", "A4", "LINB0", "GBMB0"],                                  # А5, X1n, А4, LIN/GBM над B0 как ядром
    5: ["D1", "HJ", "ANC2", "2a", "wX", "LIN", "GBM"],                                    # D1 h5, ANC над HAR-J, два якоря, LIN/GBM над ANC-L
    22: ["LIN", "GBM", "ANC", "ZY", "SB", "Z1", "Z2", "L1", "L2", "HHi"],                 # LIN/GBM над M22, ANC2, повторы
}
ALLOWED_MODULES = {"__init__", "anc2", "anc2_i", "inputs", "ladder", "reg", "lin_full", "run", "perm", "rep", "run_full", "rep_full", "reg_full"}      # reg_full — регистрация счёта на полной выборке (лист full, 29.11), не неисполняемая идея


def check_no_forbidden_pairs():
    for h in LD.HS:
        for i in LD.ids(h):
            for bad in FORBIDDEN_IDS[h]:
                assert bad not in i.replace("ANC-L", "").replace("HHg", "") or (h == 1 and i == "HHg"), f"h{h}: пара {i} из раздела 5 карточки (не исполняется)"
    assert LD.role_of(5, "ANC-Lк") == "diag" and LD.n_params(5, "ANC-Lк") == 18          # ANC над ядром L — диагностика, не ступень
    assert not any(i.endswith("i") for i in LD.ids(22)) and not any(i.endswith("i") for i in LD.ids(5))   # вес по бумаге — только h1 (HHi)
    assert sum(LD.COUNTS.values()) == 36 and not any(i in ("K1", "K1p") for h in LD.HS for i in LD.ids(h))


def check_no_extra_modules(pkg: Path):
    names = {p.stem for p in pkg.glob("*.py") if not re.match(r"(run|perm|rep)", p.stem)}      # run*, perm*, rep* — листы K8-4…K8-6 (параллельный автор)
    assert names <= ALLOWED_MODULES, f"в пакете t4c8 модуль для неисполняемой идеи: {sorted(names - ALLOWED_MODULES)}"


def _add_id(h, i):
    def apply(m):
        m.setitem(LD.IDS, h, LD.IDS[h] + (i,))
        m.setitem(LD._S[h], i, ("main", False, 18, "ln F = ..."))
    return apply


def test_section5_honest_no_forbidden_pairs_and_modules():
    check_no_forbidden_pairs()
    check_no_extra_modules(Path(LD.__file__).parent)


@pytest.mark.parametrize("h,i", [(1, "S-B10"), (1, "X1n"), (1, "Z-A4"), (1, "LINB0"), (5, "D1"), (5, "ANC2"), (5, "ANC-HJ"), (5, "LIN-ANC"), (22, "LIN22"), (22, "GBM22"), (22, "ANC22"), (22, "HHi")])
def test_section5_mutant_forbidden_pair_added_is_caught(h, i):
    caught(check_no_forbidden_pairs, _add_id(h, i))


def test_section5_mutant_anc_l_kernel_as_main_is_caught():
    caught(check_no_forbidden_pairs, _set(5, "ANC-Lк", role="main"))


def test_section5_mutant_k1_registered_is_caught():
    caught(check_no_forbidden_pairs, _add_id(1, "K1"))


def test_section5_mutant_extra_module_in_package_is_caught(tmp_path):
    for p in Path(LD.__file__).parent.glob("*.py"):
        (tmp_path / p.name).write_text("")
    check_no_extra_modules(tmp_path)
    for bad in ("s_b10", "x1n", "z_repr"):
        (tmp_path / f"{bad}.py").write_text("")
        with pytest.raises(AssertionError):
            check_no_extra_modules(tmp_path)
        (tmp_path / f"{bad}.py").unlink()


# ---------- О10: N — по своим строкам T4C8*, а не строки реестра / максимум по ключам ----------
def _filled(p):
    RG.register(p, dry=False)                                                          # все 36 пар
    reestr.register("T4C7H1.LIN", "T4", "C7", "dev", "c", "p", "чужой цикл", p, h=1)
    reestr.register("T4C7H5.ANC", "T4", "C7", "dev", "c", "p", "чужой цикл", p, h=5)


def _own_regs(p):
    """Свой разбор реестра: различные (id, h) среди строк reg с префиксом T4C8; не зависит от серии id."""
    return len({(r["id"], r["h"]) for r in reestr.read(p) if r["kind"] == "reg" and r["id"].startswith("T4C8")})


def check_n_own(tmp):
    p = tmp / "r.csv"
    _filled(p)
    n = _own_regs(p)
    assert n == len(LD.all_registered()), "свой разбор реестра ≠ числу пар лестницы"
    assert RG.n_own(p) == n, "N цикла 8 ≠ числу своих зарегистрированных пар"
    reestr.record("T4C7H1.LIN", 0.27, p, h=1)                                           # чужая запись и результаты своих пар N не меняют
    reestr.record(LD.pid(1, "B0"), 0.2725, p, h=1)
    reestr.record(LD.pid(5, "B0"), 0.3682, p, h=5)
    assert RG.n_own(p) == n
    assert len(reestr.read(p)) == n + 2 + 3                                                   # строк больше N: N — не число строк


def test_O10_honest_n_own_counts_own_registrations_only(tmp_path, fake_inputs):
    check_n_own(tmp_path)


def test_O10_mutant_n_is_number_of_rows_is_caught(tmp_path, fake_inputs):
    caught(lambda: check_n_own(tmp_path), lambda m: m.setattr(RG, "n_own", lambda path=reestr.REESTR: len(reestr.read(path))))


def test_O10_mutant_n_counts_results_too_is_caught(tmp_path, fake_inputs):
    caught(lambda: check_n_own(tmp_path), lambda m: m.setattr(RG, "n_own", lambda path=reestr.REESTR: len([r for r in reestr.read(path) if r["id"].startswith("T4C8")])))


def test_O10_mutant_n_is_tail_of_registry_is_caught(tmp_path, fake_inputs):
    caught(lambda: check_n_own(tmp_path), lambda m: m.setattr(RG, "n_own", lambda path=reestr.REESTR: len({(r["id"], r["h"]) for r in reestr.read(path) if r["kind"] == "reg"})))


# ---------- О11: регистрация до прогноза; отказ до записи ----------
def check_no_registration_after_result(tmp):
    p = tmp / "r.csv"
    RG.register(p, dry=False, pairs=[(LD.pid(1, "B0"), 1)])
    reestr.record(LD.pid(1, "B0"), 0.28, p, h=1)
    try:
        RG.register(p, dry=False, pairs=[(LD.pid(1, "HH"), 1)])
    except RG.Refusal:
        assert len(reestr.read(p)) == 2
        return
    raise AssertionError("регистрация после результата принята (после прогноза, № 174)")


def check_refusal_before_first_write(tmp):
    p = tmp / "r.csv"
    with pytest.MonkeyPatch.context() as m:
        m.setattr(RG, "pin_check", lambda: (_ for _ in ()).throw(RG.Refusal("PIN")))
        try:
            RG.register(p, dry=False, pairs=[(LD.pid(1, "B0"), 1), (LD.pid(1, "HH"), 1)])
        except RG.Refusal:
            pass
    assert not p.exists() or reestr.read(p) == [], "запись выполнена до отказа"
    q = tmp / "q.csv"
    try:
        RG.register(q, dry=False, pairs=[(LD.pid(1, "B0"), 1), (LD.pid(1, "NOPE"), 1)])
    except RG.Refusal:
        pass
    assert not q.exists() or reestr.read(q) == [], "запись выполнена до отказа: пара не заявлена"


def _check_without_result_clause(pairs, path):
    declared = set(LD.all_registered())
    if [(i, h) for i, h in pairs if (i, h) not in declared] or len(set(pairs)) != len(pairs):
        raise RG.Refusal("x")
    done = RG.own_pairs(path)
    if any((i, str(h)) in done for i, h in pairs):
        raise reestr.RegistryError("повтор")


def _register_writes_first(path=reestr.REESTR, dry=True, pairs=None):
    pairs = LD.all_registered() if pairs is None else list(pairs)
    if not dry:
        for i, h in pairs:
            if (i, h) in set(LD.all_registered()):
                reestr.register(i, "T4", "C8", "dev", "c" * 64, "p" * 64, "", path, h=h)
    RG.pin_check()                                                                      # отказы — после записи (мутант)
    RG._check(pairs, path)
    return pairs


def test_O11_honest_registration_before_result_and_refusal_before_write(tmp_path, fake_inputs):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    check_no_registration_after_result(tmp_path / "a")
    check_refusal_before_first_write(tmp_path / "b")


def test_O11_mutant_registration_after_result_allowed_is_caught(tmp_path, fake_inputs):
    caught(lambda: check_no_registration_after_result(tmp_path), lambda m: m.setattr(RG, "_check", _check_without_result_clause))


def test_O11_mutant_write_before_refusal_is_caught(tmp_path, fake_inputs):
    caught(lambda: check_refusal_before_first_write(tmp_path), lambda m: m.setattr(RG, "register", _register_writes_first))


# ---------- О9: full LIN не перезаписывает архив C7 и совпадает с dev-частью побитно ----------
def check_lin_full_dev_bitwise():
    df, arch, rf, arf = _frames()
    assert LF.compare_dev(df[["date", "ticker", "lnf"]], arch, rf, arf) == []
    new = df[["date", "ticker", "lnf"]].copy()
    new.loc[1, "lnf"] = np.nextafter(new.loc[1, "lnf"], 9.0)
    assert LF.compare_dev(new, arch, rf, arf), "1 ulp в dev-части не замечен (допуск вместо побитной сверки)"
    rf2 = rf.copy()
    rf2.loc[0, "won"] = 3
    assert LF.compare_dev(df[["date", "ticker", "lnf"]], arch, rf2, arf), "расхождение снимка RFit не замечено"
    rf3 = rf.copy()
    rf3.loc[1, "won"] = 99                                                              # снимок D > 2021-12-31 в сверку не входит
    assert LF.compare_dev(df[["date", "ticker", "lnf"]], arch, rf3, arf) == [], "post-dev снимок попал в сверку dev-части"


def check_lin_full_never_overwrites(tmp):
    df, arch, rf, arf = _frames()
    p = tmp / LF.FILE_NAME
    assert LF.write_series(p, df, rf, META, arch, arf) == "записан"
    before = p.read_bytes()
    df2 = df.copy()
    df2.loc[7, "lnf"] += 1.0
    with pytest.raises(FileExistsError):
        LF.write_series(p, df2, rf, META, arch, arf)
    assert p.read_bytes() == before
    bad = df.copy()
    bad.loc[0, "lnf"] += 1e-12
    q = tmp / "other.parquet"
    with pytest.raises(LF.Refusal):
        LF.write_series(q, bad, rf, META, arch, arf)
    assert not q.exists()


def check_lin_full_not_archive_path():
    out, full, arch = LF._paths()
    assert full != arch and full.name.startswith("T4C8") and arch.name == "T4C7H1.unit_h1_O.pkl" and full.parent == arch.parent
    assert LF.FILE_NAME != arch.name


def _allclose_compare(new, arch, new_rfit, arch_rfit):
    m = arch.merge(new, on=["date", "ticker"], how="left", suffixes=("_a", "_n"))
    return [] if np.allclose(m["lnf_a"], m["lnf_n"], rtol=1e-9, atol=1e-9) and len(rfit_all(arch_rfit)) == len(rfit_all(new_rfit)) and rfit_all(arch_rfit) == rfit_all(new_rfit) else ["x"]


def rfit_all(df):
    return [tuple(r) for r in df.drop(columns=["D"]).astype(str).to_numpy()]


def test_O9_honest_dev_part_bitwise_and_no_overwrite(tmp_path):
    check_lin_full_dev_bitwise()
    check_lin_full_never_overwrites(tmp_path)
    check_lin_full_not_archive_path()


def test_O9_mutant_dev_compare_with_tolerance_is_caught():
    caught(check_lin_full_dev_bitwise, lambda m: m.setattr(LF, "compare_dev", _allclose_compare))


def test_O9_mutant_rfit_canon_ignores_won_is_caught():
    orig = LF.rfit_canon

    def no_won(df):
        return [t[:4] + t[5:] for t in orig(df)]                                       # индекс 4 — won
    caught(check_lin_full_dev_bitwise, lambda m: m.setattr(LF, "rfit_canon", no_won))


def test_O9_mutant_rfit_canon_includes_post_dev_is_caught():
    def all_rows(df):
        cols = ["v", "D", "active", "point", "won", "g1", "g2", "g3", "level_dev", "n_dates", "n_pairs", "params"]
        return [tuple(LF._hex(r[c]) if c != "D" else str(r[c]) for c in cols) for _, r in df.iterrows()]
    caught(check_lin_full_dev_bitwise, lambda m: m.setattr(LF, "rfit_canon", all_rows))


def test_O9_mutant_other_content_accepted_as_same_is_caught(tmp_path):
    caught(lambda: check_lin_full_never_overwrites(tmp_path), lambda m: m.setattr(LF, "same_content", lambda *a, **k: True))


def test_O9_mutant_dev_check_skipped_before_write_is_caught(tmp_path):
    caught(lambda: check_lin_full_never_overwrites(tmp_path), lambda m: m.setattr(LF, "compare_dev", lambda *a, **k: []))


def test_O9_mutant_output_is_archive_file_is_caught():
    caught(check_lin_full_not_archive_path, lambda m: m.setattr(LF, "_paths", lambda: (LF._paths()[0], LF._paths()[2], LF._paths()[2])))
