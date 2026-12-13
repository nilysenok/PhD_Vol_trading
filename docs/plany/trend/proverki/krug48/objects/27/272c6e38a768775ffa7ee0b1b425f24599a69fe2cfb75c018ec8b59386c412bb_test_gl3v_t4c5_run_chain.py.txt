"""Р5-T4C5R: лестница, цепочка, к2 и абляции цикла 5 на синтетике — известный ответ R1, контроли разрушают проверяемый механизм, мутанты («контроль сохраняет механизм», seed не действует, порог p).

Синтетика: общий фактор в ошибках (h1, h5) и информативная/шумная динамика (h22). strict=False — число бумаг ≠ 17. Реальных данных и реестра нет.
"""
import functools

import numpy as np
import pytest

from models_v2.gl3v.t4 import c1_r1 as R1
from models_v2.gl3v.t4c2 import final as FN
from models_v2.gl3v.t4c5 import h1_steps as H1S, ladder as LD, run_chain as RC
from tests import gl3v_t4c5_run_helpers as W


@functools.lru_cache(maxsize=None)
def ctx(kind: str):
    return {"h1s": lambda: W.ctx_h1(True), "h1n": lambda: W.ctx_h1(False), "h5s": lambda: W.ctx_h5(True), "h22i": lambda: W.ctx_h22("info"), "h22n": lambda: W.ctx_h22("noise"),
            "h22m": lambda: W.ctx_h22("mid")}[kind]()


@functools.lru_cache(maxsize=None)
def lad(kind: str):
    return RC.ladder(ctx(kind), strict=False)


def row(out, name):
    return next(r for r in out["rows"] if r["name"] == name)


def test_threshold_is_unchanged_p010():
    assert R1.P_MAX == 0.10 and R1.ADV_MIN == 0.005 and RC.N_PERM == 19


def test_h1_known_answer_signal_accepts_m1_and_controls_are_not_accepted():
    out = lad("h1s")
    assert out["chain"] == ["M1"] and row(out, "M1")["accepted"] and row(out, "M1")["pass"]
    for c in ("M1o", "M1p"):
        r = row(out, c)
        assert r["role"] == "control" and not r["accepted"] and r["name"] not in out["chain"]
    m1, m1o, m1p = (row(out, n)["m17_alt"] for n in ("M1", "M1o", "M1p"))
    assert m1 < m1o < m1p * 1.0001 and abs(m1p / row(out, "M1")["m17_base"] - 1) < 0.01, "M1p разрушает привязку ко времени: ≈ база"
    assert all(row(out, "M1")["ctl"][c]["ok"] for c in ("M1o", "M1p"))


def test_h1_no_signal_nothing_accepted_and_f_equals_b0_bitwise():
    out = lad("h1n")
    assert out["chain"] == [] and not row(out, "M1")["accepted"]
    assert np.array_equal(out["final"], ctx("h1n")["b0"]), "пустая цепочка: F ≡ B0"


def test_h5_uses_h1_errors_and_known_answer():
    out = RC.ladder(ctx("h5s"), strict=False)
    assert {r["name"] for r in out["rows"]} == {"M1w", "M1wo", "M1wp"}
    assert row(out, "M1w")["m17_alt"] < row(out, "M1w")["m17_base"] and not row(out, "M1wp")["accepted"]


def test_h22_mid_accepts_z1_exact_and_noise_dynamics_do_not():
    """Динамика F⁰ наполовину информативна — Z1 лучше базы, Z1t и Z1c; точная динамика (β = 1, Z1 ≡ база) и чистый шум (β = 0, Z1 ≈ Z1t: «динамика неинформативна») — не принимаются."""
    a, e, n = lad("h22m"), lad("h22i"), lad("h22n")
    assert "Z1" in a["chain"] and a["rows"][0]["slot"] == "S1" and row(a, "Z1")["m17_alt"] < row(a, "Z1")["m17_base"]
    assert all(row(a, "Z1")["ctl"][c]["ok"] for c in ("Z1t", "Z1c"))
    assert "Z1" not in e["chain"] and not row(e, "Z1")["accepted"] and np.array_equal(RC.apply(ctx("h22i"), "Z1", ctx("h22i")["b0"]), ctx("h22i")["b0"]), "точная динамика: β = 1"
    assert "Z1" not in n["chain"], "динамика ≡ шум: Z1 не лучше Z1t по R1 (е)"
    assert {r["name"] for r in a["rows"]} == {"Z1", "Z1t", "Z1c", "Z2", "Z2t"}


def test_h22_z2_runs_over_z1_when_accepted_else_over_b0():
    c = ctx("h22i")
    z1 = RC.apply(c, "Z1", c["b0"])
    assert np.array_equal(RC.chain_run(c, ["Z1", "Z2"]), RC.apply(c, "Z2", z1))
    assert np.array_equal(RC.chain_run(c, ["Z2"]), RC.apply(c, "Z2", c["b0"]))
    assert np.array_equal(RC.chain_run(c, ["Z1", "Z2"], drop="Z1"), RC.chain_run(c, ["Z2"]))


def _future_corrupted(c: dict, day: str) -> dict:
    """Копия контекста: цели пар с t⁺ > day и ряд B0 строк с датой > day заменены случайными (в день `day` они ещё неизвестны)."""
    rng = np.random.default_rng(5)
    key = c["key"].copy()
    fut_y, fut_d = (key["tp"] > day).to_numpy(), (key["date"] > day).to_numpy()
    key.loc[fut_y, "y"] = np.exp(rng.normal(-7, 1, int(fut_y.sum())))
    b0 = c["b0"].copy()
    b0[fut_d] = rng.normal(-7, 1, int(fut_d.sum()))
    out = {**c, "key": key, "b0": b0}
    out.pop("mhat", None)
    if c["h"] == 5:
        out["err"] = c["err"].assign(y=np.where(c["err"]["tp"] > day, 1e-3, c["err"]["y"]))
    return out


@pytest.mark.parametrize("kind,chain,day", [("h1s", ["M1"], "2020-03-02"), ("h22m", ["Z1", "Z2"], "2020-03-02")])
def test_pit_chain_output_up_to_day_ignores_pairs_not_closed_and_future_forecasts(kind, chain, day):
    c = ctx(kind)
    a, b = RC.chain_run(c, chain), RC.chain_run(_future_corrupted(c, day), chain)
    past = (c["key"]["date"] <= day).to_numpy()
    assert past.sum() > 1000 and np.array_equal(a[past], b[past]), "ряд на днях ≤ D зависит от будущего"
    assert not np.array_equal(a[~past], b[~past]), "проверка без силы: будущее не изменилось"


def test_unknown_step_is_refused():
    with pytest.raises(KeyError):
        RC.apply(ctx("h22i"), "K1", ctx("h22i")["b0"])
    with pytest.raises(KeyError):
        RC.apply(ctx("h1s"), "K1", ctx("h1s")["b0"])


def test_mutation_control_preserves_mechanism_blocks_acceptance(monkeypatch):
    """Контроль M1p без сдвига (механизм сохранён, класс № 218 (е)) побитно равен ступени: ступень на синтетике с сигналом не принимается и помечена `ctl_identical`."""
    assert lad("h1s")["chain"] == ["M1"] and row(lad("h1s"), "M1")["ctl_identical"] == []
    monkeypatch.setitem(H1S.SPEC, "M1p", ("common", 1, 0))
    out = RC.ladder(ctx("h1s"), strict=False)
    assert row(out, "M1")["ctl_identical"] == ["M1p"] and not row(out, "M1")["pass"] and out["chain"] == [], "ступень принята при контроле, сохраняющем механизм"


def test_identical_control_and_step_equal_to_base_is_not_flagged():
    """Нет сигнала: ступень ≡ база (γ = 0), контроли тоже база — вложение, не дефект контроля."""
    assert row(lad("h1n"), "M1")["ctl_identical"] == [] and not row(lad("h1n"), "M1")["pass"]


def test_c2k_known_answer_and_permutation_destroys_effect():
    c = ctx("h1s")
    f = FN.scores(c["key"], lad("h1s")["final"], False)
    k2 = RC.c2k(c, ["M1"], f, False, n_perm=19)
    assert k2["n_le"] == 0 and k2["p"] == pytest.approx(1 / 20) and len(k2["m17_perm"]) == 19
    b0 = FN.scores(c["key"], c["b0"], False)["m17"]
    assert (f["m17"] < np.array(k2["m17_perm"])).all() and abs(np.mean(k2["m17_perm"]) / b0 - 1) < 0.02, "перестановка ≈ база: эффект разрушен"


def test_c2k_h22_uses_deviation_blocks_and_mhat_blocks():
    c = ctx("h22i")
    z = RC.apply(c, "Z1", c["b0"])
    assert not np.array_equal(RC.apply(c, "Z1", c["b0"], seed=3), z) and not np.array_equal(RC.apply(c, "Z1", c["b0"], seed=3), RC.apply(c, "Z1", c["b0"], seed=4))
    assert np.array_equal(RC.apply(c, "Z1t", c["b0"]), RC.apply(c, "Z1t", c["b0"], seed=1)), "Z1t = перестановка seed 1"
    m, pm = RC.mhat_of(c), RC.perm_mhat(c, 2)
    ok = np.isfinite(m)
    assert ok.any() and sorted(np.unique(pm[np.isfinite(pm)])) == sorted(np.unique(m[ok])) and not np.array_equal(pm, m, equal_nan=True)


def test_mutation_seed_ignored_in_c2k_is_caught(monkeypatch):
    """Мутант: перестановка не действует (seed игнорируется) — к2 даёт p = 1: ступень «не лучше своей перестановки»."""
    c = ctx("h1s")
    f = FN.scores(c["key"], lad("h1s")["final"], False)
    real = RC.apply
    monkeypatch.setattr(RC, "apply", lambda ctx_, name, lf, seed=None: real(ctx_, name, lf, None))
    bad = RC.c2k(c, ["M1"], f, False, n_perm=3)
    assert bad["n_le"] == 3 and bad["p"] == 1.0


def test_ablation_without_step_equals_b0_and_delta_positive():
    c = ctx("h1s")
    f = FN.scores(c["key"], lad("h1s")["final"], False)
    (a,) = RC.ablations(c, ["M1"], f, False)
    assert a["dropped"] == "M1" and a["delta_pct"] > 0 and a["m17"] == pytest.approx(FN.scores(c["key"], c["b0"], False)["m17"])
    assert RC.ablations(c, [], f, False) == []


def test_ids_cover_series_of_ladder_and_controls_per_h():
    for k, h in (("h1s", 1), ("h22i", 22)):
        res = set(lad(k)["res"])
        want = {i for i in LD.ids(h) if "." not in i and i not in ("B0", "F", "C1k", "C2k")}
        assert want == res, (want, res)
