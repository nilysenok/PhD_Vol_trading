"""Р2-TST2, T1c3 (HAR-C, цикл 3): мутации карточки `docs/otchety/gl3v/T1/C3/C3_CARD.md` разд. 8.

Признаки HAR-C и контроля C-HARC-sh сверяются с независимым расчётом (numpy по бумагам, без pandas-окон); запуск, регистрация и отчёт — на подменах
(реестр, ряды, документы — в tmp; боевые ряды и реестр только читаются). Мутанты — копии модулей `models_v2/gl3v/t1c3/` в scratchpad.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t1 import engine
from models_v2.gl3v.t1c2 import c2_feat
from models_v2.gl3v.t1c3 import c3_feat, c3_report, c3_run, c3_runner, c3_spec

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "models_v2/gl3v/t1c3"
MUT_DIR = Path(os.environ.get(
    "GL3V_R2T2_MUT_DIR",
    "/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/aa75d452-4e9a-4846-ad9b-a2a1e29f0b98/scratchpad/gl3v/R2T2"))
SHIFT22 = 22   # по карточке разд. 3: ровно 22 строки внутри бумаги


def mutant(name: str, *repl: tuple, tag: str):
    """Копия t1c3.<name> с подменами (old, new): old обязано встретиться ровно один раз; импорты — настоящие модули."""
    src = (SRC / f"{name}.py").read_text(encoding="utf-8")
    for old, new in repl:
        assert src.count(old) == 1, f"мутант {tag}: фрагмент встретился {src.count(old)} раз: {old!r}"
        src = src.replace(old, new)
    MUT_DIR.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"\W", "_", tag)
    path = MUT_DIR / f"t1c3_{name}__{safe}.py"
    path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"r2t2_t1c3_{name}_{safe}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(autouse=True)
def drop_mutants():
    yield
    for k in [k for k in sys.modules if k.startswith("r2t2_t1c3_")]:
        del sys.modules[k]


def caught(check, *a, **k) -> bool:
    try:
        check(*a, **k)
    except AssertionError:
        return True
    return False


# ---------------- независимый расчёт признаков ----------------
def panel(lengths=(70, 85, 60), seed=3, jump_scale=0.3) -> pd.DataFrame:
    """Три бумаги разной длины подряд (порядок бумага, дата): rv > 0, 0 <= jump <= scale·rv."""
    rng, parts = np.random.default_rng(seed), []
    for t, n in zip("ABC", lengths):
        rv = np.exp(rng.normal(-8, 0.5, n))
        J = rv * jump_scale * rng.random(n) * (rng.random(n) < 0.6)
        parts.append(pd.DataFrame({"ticker": t, "date": pd.bdate_range("2015-01-05", periods=n), "rv": rv, "jump": J}))
    return pd.concat(parts, ignore_index=True)


def lgn(x: np.ndarray) -> np.ndarray:
    """ln(clip(x, 1e-10)); NaN (неполное окно) → 0, как в t1.feat.lg."""
    with np.errstate(invalid="ignore"):
        return np.nan_to_num(np.log(np.clip(x, 1e-10, None)), nan=0.0)


def windows(v: np.ndarray) -> np.ndarray:
    """Столбцы (значение, среднее 5, среднее 22), окно кончается строкой i; NaN, пока окно неполное."""
    out = np.full((len(v), 3), np.nan)
    for i in range(len(v)):
        out[i, 0] = v[i]
        if i >= 4:
            out[i, 1] = v[i - 4:i + 1].mean()
        if i >= 21:
            out[i, 2] = v[i - 21:i + 1].mean()
    return out


def oracle(p: pd.DataFrame) -> tuple:
    """(ln C окна, ln RV окна, ok) по бумагам независимо."""
    LC, LR, OK = [], [], []
    for _, g in p.groupby("ticker", sort=False):
        LC.append(lgn(windows((g["rv"] - g["jump"]).to_numpy())))
        LR.append(lgn(windows(g["rv"].to_numpy())))
        OK.append(np.arange(len(g)) >= 21)
    return np.vstack(LC), np.vstack(LR), np.concatenate(OK)


def oracle_ctrl(p: pd.DataFrame, shift: int = SHIFT22) -> np.ndarray:
    """ln RV + (ln C − ln RV), циклически сдвинутая на `shift` строк внутри бумаги."""
    out = []
    for _, g in p.groupby("ticker", sort=False):
        lc, lr, _ = oracle(g)
        d = lc - lr
        n = len(g)
        out.append(lr + d[(np.arange(n) - shift) % n])
    return np.vstack(out)


# ---------------- HAR-C: C = RV − J, не RV ----------------
def check_harc_known(mod, p=None):
    p = panel() if p is None else p
    X, ok = mod.build(p, c3_spec.HARC)
    LC, LR, OK = oracle(p)
    assert np.array_equal(ok, OK), "маска неполных окон: первые 21 строка каждой бумаги не ok (по бумаге, не по панели)"
    assert np.allclose(X[OK], LC[OK], rtol=1e-12, atol=0), "ln C_d, ln C_w, ln C_m ≠ независимому расчёту (C = RV − J)"
    assert np.abs(LC[OK] - LR[OK]).max() > 1e-3, "поправка C − RV на синтетике нулевая: проверка слепа"


def test_harc_known_answer_independent():
    check_harc_known(c3_feat)


def check_harc_equals_k6x0_when_no_jumps(mod):
    """Известный ответ карточки: при J ≡ 0 HAR-C = K6x0 побитно (C = RV)."""
    p = panel(jump_scale=0.0)
    X, ok = mod.build(p, c3_spec.HARC)
    K6, ok6 = c2_feat.build(p, {**c3_spec.HARC, "jump": "none"})
    assert np.array_equal(ok, ok6) and np.array_equal(X[ok], K6[ok6]), "при J ≡ 0 HAR-C ≠ K6x0"
    q = panel()
    assert not np.allclose(mod.build(q, c3_spec.HARC)[0][21:], c2_feat.build(q, {**c3_spec.HARC, "jump": "none"})[0][21:], atol=1e-6), \
        "при J ≠ 0 HAR-C совпала с K6x0: замена RV на C не выполнена"


def test_harc_equals_k6x0_when_no_jumps():
    check_harc_equals_k6x0_when_no_jumps(c3_feat)


@pytest.mark.parametrize("tag,old,new", [
    ("c_is_rv_double_count", 'feat.k6d_block(p, "d0")', 'feat.k6d_block(p.assign(jump=0.0), "d0")'),   # C := RV
    ("c_is_bv_with_j_added", 'feat.k6d_block(p, "d0")', 'feat.k6d_block(p.assign(jump=2 * p["jump"]), "d0")'),   # C = RV − 2J
])
def test_harc_mutants_caught(tag, old, new):
    m = mutant("c3_feat", (old, new), tag=tag)
    assert caught(check_harc_known, m), tag
    if tag == "c_is_rv_double_count":
        assert caught(check_harc_equals_k6x0_when_no_jumps, m), "замена RV на C не выполнена: ловится также известным ответом J ≡ 0"


# ---------------- PIT: подмена панели после t не меняет признаки до t ----------------
def check_pit(mod, kind: str):
    p = panel((90, 100, 95))
    cfg = c3_spec.HARC if kind == "harc" else c3_spec.CTRL
    X, ok = mod.build(p, cfg)
    t = p.loc[p["ticker"] == "A", "date"].iloc[60]
    late = (p["date"] > t).to_numpy()
    q = p.copy()
    q.loc[late, ["rv", "jump"]] = q.loc[late, ["rv", "jump"]].to_numpy() * 7.0
    Xq, _ = mod.build(q, cfg)
    local = p.groupby("ticker").cumcount().to_numpy()
    sel = ok & ~late & (local >= 22 if kind == "ctrl" else True)   # у контроля первая пригодная строка (21) берёт D с конца бумаги по построению (циклический сдвиг)
    assert sel.sum() > 100
    assert np.array_equal(Xq[sel], X[sel]), f"PIT: признаки {kind} зависят от строк после даты t"


@pytest.mark.parametrize("kind", ["harc", "ctrl"])
def test_pit_future_rows_do_not_change_features(kind):
    check_pit(c3_feat, kind)


@pytest.mark.parametrize("tag,old,new,kind", [
    # окно кончается днём t + 1 (k6d_block не знает режима «lead», поэтому RV и J сдвигаются на строку вперёд внутри бумаги)
    ("harc_window_lead", 'feat.k6d_block(p, "d0")',
     'feat.k6d_block(p.assign(rv=p.groupby("ticker", sort=False)["rv"].shift(-1), jump=p.groupby("ticker", sort=False)["jump"].shift(-1)), "d0")', "harc"),
    ("rv_window_lead", 'feat.rv_block(p, "d0")', 'feat.rv_block(p, "lead")', "ctrl"),
])
def test_pit_mutants_caught(tag, old, new, kind):
    m = mutant("c3_feat", (old, new), tag=tag)
    assert caught(check_pit, m, kind), tag


# ---------------- контроль C-HARC-sh: ровно 22 строки внутри бумаги ----------------
def check_ctrl_shift22(mod):
    p = panel()
    Xs, ok = mod.build(p, c3_spec.CTRL)
    _, _, OK = oracle(p)
    want = oracle_ctrl(p)
    assert np.allclose(Xs[OK], want[OK], rtol=0, atol=1e-12), "контроль ≠ ln RV + (ln C − ln RV), сдвинутая на 22 строки внутри бумаги"
    X, _ = mod.build(p, c3_spec.HARC)
    assert not np.allclose(Xs[OK], X[OK], atol=1e-6), "контроль совпал с HAR-C (сдвиг не выполнен)"
    assert c3_spec.SHIFT == SHIFT22 == c2_feat.SHIFT, "SHIFT контроля ≠ 22 (карточка разд. 3)"


def test_ctrl_shift_is_22_rows_inside_ticker_known_answer():
    check_ctrl_shift22(c3_feat)


def test_ctrl_keeps_distribution_of_correction():
    """Контроль сохраняет множество значений поправки D (перестановка внутри бумаги), но не привязку к дате."""
    p = panel()
    LC, LR, _ = oracle(p)
    Xs, _ = c3_feat.build(p, c3_spec.CTRL)
    for ix in p.groupby("ticker", sort=False).indices.values():
        a, b = np.sort((LC - LR)[ix], axis=0), np.sort((Xs - LR)[ix], axis=0)
        assert np.allclose(a, b, atol=1e-12), "контроль меняет распределение поправки внутри бумаги"


@pytest.mark.parametrize("tag,new", [
    ("shift_zero", "C - R"),
    ("roll_across_tickers", "np.roll(C - R, 22, axis=0)"),
    ("sign_reversed_d", "c2_feat.shift_cols(R - C, p, [0, 1, 2])"),
    ("shifts_c_not_difference", "c2_feat.shift_cols(C, p, [0, 1, 2])"),
    ("only_first_column", "c2_feat.shift_cols(C - R, p, [0])"),
])
def test_ctrl_mutants_caught(tag, new):
    m = mutant("c3_feat", ("c2_feat.shift_cols(C - R, p, [0, 1, 2])", new), tag=tag)
    assert caught(check_ctrl_shift22, m), tag


@pytest.mark.parametrize("bad", [21, 23, 0])
def test_ctrl_wrong_shift_constant_caught(monkeypatch, bad):
    monkeypatch.setattr(c2_feat, "SHIFT", bad)
    assert caught(check_ctrl_shift22, c3_feat), f"сдвиг {bad} вместо 22 не пойман"


# ---------------- регистрация до расчёта; id/h; кэш ----------------
def row(**kw) -> dict:
    return {"kind": "reg", "id": "T1-C3-HARC", "team": "T1", "cycle": "3", "scope": "dev", "h": "5", **kw}


class Env:
    """Подмены вокруг c3_runner: реестр = rows, ряды в tmp, расчёт — счётчик, результат — запись."""

    def __init__(self, mp, tmp, rows, mod=c3_runner):
        self.mod, self.calls, self.recorded, self.rows = mod, [], [], list(rows)
        mp.setattr(engine, "OUT", tmp)
        mp.setattr(c3_runner.reestr, "read", lambda *a, **k: list(self.rows))
        mp.setattr(c3_runner.reestr, "record", lambda i, q, h=None, **k: self.recorded.append((i, h)))
        mp.setattr(c3_runner.reestr, "register", lambda *a, **k: self.recorded.append(("reg", a[0], k.get("h"))))
        mp.setattr(c3_runner.evalq, "align", lambda d: d)
        mp.setattr(c3_runner.evalq, "d1", lambda L, cols: pd.Series([0.5]))
        mp.setattr(engine, "for_eval", lambda fr: fr)
        self.frame = pd.DataFrame({"date": pd.bdate_range("2018-01-02", periods=3), "ticker": "A", "lnf": [0.1, 0.2, 0.3]})
        mp.setattr(c3_runner.c3_engine, "forecast", lambda cfg, h, scope="dev": (self.calls.append((h, scope)), self.frame)[1])
        mp.setattr(mod, "key_of", lambda cfg, h, scope: "KEY1")
        self.tmp = tmp


def check_run_refuses(mod, mp, tmp, rows, id_="T1-C3-HARC", h=5):
    env = Env(mp, tmp, rows, mod)
    try:
        mod.run(id_, c3_spec.HARC, h)
    except RuntimeError:
        assert env.calls == [] and list(tmp.iterdir()) == [] and env.recorded == [], "отказ после начала расчёта или записи"
        return
    raise AssertionError(f"({id_}, h={h}) не зарегистрирована, но расчёт выполнен")


REFUSED = {
    "no_rows": [],
    "other_h": [row(h="22")],
    "other_id": [row(id="T1-C3-C-HARC-sh")],
    "other_cycle": [row(cycle="2")],
    "other_team": [row(team="T2")],
    "result_row_only": [row(kind="res")],
}


@pytest.mark.parametrize("name", sorted(REFUSED))
def test_run_refuses_before_calculation_when_pair_not_registered(monkeypatch, tmp_path, name):
    check_run_refuses(c3_runner, monkeypatch, tmp_path, REFUSED[name])


def test_run_registered_pair_computes_once_writes_series_and_result(monkeypatch, tmp_path):
    env = Env(monkeypatch, tmp_path, [row()])
    c3_runner.run("T1-C3-HARC", c3_spec.HARC, 5)
    assert env.calls == [(5, "dev")] and (tmp_path / "T1-C3-HARC_h5.parquet").exists() and env.recorded == [("T1-C3-HARC", 5)]
    c3_runner.run("T1-C3-HARC", c3_spec.HARC, 5)   # ключ совпал — кэш, расчёта нет
    assert env.calls == [(5, "dev")], "при совпавшем ключе ряд пересчитан"


def test_run_does_not_overwrite_series_written_by_other_code(monkeypatch, tmp_path):
    env = Env(monkeypatch, tmp_path, [row()])
    c3_runner.run("T1-C3-HARC", c3_spec.HARC, 5)
    monkeypatch.setattr(c3_runner, "key_of", lambda cfg, h, scope: "KEY2")
    env.frame = env.frame.assign(lnf=9.0)   # другой расчёт: ряд не воспроизводится
    before = (tmp_path / "T1-C3-HARC_h5.parquet").read_bytes()
    with pytest.raises(RuntimeError, match="не перезаписываются"):
        c3_runner.run("T1-C3-HARC", c3_spec.HARC, 5)
    assert (tmp_path / "T1-C3-HARC_h5.parquet").read_bytes() == before and (tmp_path / "T1-C3-HARC_h5.key").read_text() == "KEY1"


IS_REG = 'return any(r["kind"] == "reg" and r["id"] == id and r.get("h") == str(h) and r["cycle"] == CYCLE and r["team"] == "T1" for r in reestr.read())'
RUNNER_MUTANTS = {
    "is_registered_ignores_h": IS_REG.replace(' and r.get("h") == str(h)', ""),
    "is_registered_ignores_id": IS_REG.replace(' and r["id"] == id', ""),
    "is_registered_ignores_cycle": IS_REG.replace(' and r["cycle"] == CYCLE', ""),
    "is_registered_ignores_team": IS_REG.replace(' and r["team"] == "T1"', ""),
    "is_registered_counts_result_rows": IS_REG.replace('r["kind"] == "reg" and ', ""),
}


@pytest.mark.parametrize("tag", sorted(RUNNER_MUTANTS))
def test_runner_registration_mutants_caught(monkeypatch, tmp_path, tag):
    m = mutant("c3_runner", (IS_REG, RUNNER_MUTANTS[tag]), tag=tag)
    caught_any = False
    for name, rows in REFUSED.items():
        d = tmp_path / name
        d.mkdir()
        with monkeypatch.context() as mp:
            caught_any |= caught(check_run_refuses, m, mp, d, rows)
    assert caught_any, f"мутант {tag} не пойман ни одним случаем отказа"


def test_runner_calculation_without_registration_check_caught(monkeypatch, tmp_path):
    m = mutant("c3_runner", ("    if not is_registered(id, h):\n        raise", "    if False:\n        raise"), tag="no_registration_check")
    assert caught(check_run_refuses, m, monkeypatch, tmp_path, [])


# ---------------- CLI: порядок «регистрация → расчёт», full только принятое, флаги ----------------
class Spy:
    def __init__(self, mp, tmp, accepted):
        self.log = []
        import json
        (tmp / "decision.json").write_text(json.dumps({"5": {"accepted": accepted[0]}, "22": {"accepted": accepted[1]}}))
        mp.setattr(c3_run.T, "DOCS", tmp)
        mp.setattr(c3_run.R, "register", lambda i, cfg, h, scope, role: self.log.append(("reg", i, h, scope, role)))
        mp.setattr(c3_run.R, "run", lambda i, cfg, h, scope: self.log.append(("run", i, h, scope)))
        mp.setattr(c3_run.T, "write_full", lambda hs: self.log.append(("write_full", tuple(hs))))


def check_full_order(mod, mp, tmp):
    spy = Spy(mp, tmp, (True, False))
    assert mod.run_full() == 0
    assert spy.log == [("reg", "T1-C3-HARC-F", 5, "full", "select"), ("run", "T1-C3-HARC-F", 5, "full"), ("write_full", (5,))], \
        f"full: регистрация до расчёта, только принятые h: {spy.log}"


def check_full_not_accepted(mod, mp, tmp):
    spy = Spy(mp, tmp, (False, False))
    assert mod.run_full() == 1 and spy.log == [], f"full при отклонении ступени: считалось {spy.log}"


def test_full_registers_before_running_only_accepted_h(monkeypatch, tmp_path):
    check_full_order(c3_run, monkeypatch, tmp_path)


def test_full_not_computed_when_stage_not_accepted(monkeypatch, tmp_path):
    check_full_not_accepted(c3_run, monkeypatch, tmp_path)


@pytest.mark.parametrize("tag,old,new,which", [
    ("run_before_register", '        R.register(i, cfg, h, "full", "select")\n        R.run(i, cfg, h, "full")', '        R.run(i, cfg, h, "full")\n        R.register(i, cfg, h, "full", "select")', "order"),
    ("all_h_not_only_accepted", 'hs = [h for h in S.H2 if dec[str(h)]["accepted"]]', "hs = [h for h in S.H2]", "order"),
    ("full_without_acceptance_gate", "    if not hs:", "    if False:", "reject"),
])
def test_full_mutants_caught(monkeypatch, tmp_path, tag, old, new, which):
    m = mutant("c3_run", (old, new), tag=tag)
    check = check_full_order if which == "order" else check_full_not_accepted
    with monkeypatch.context() as mp:
        assert caught(check, m, mp, tmp_path), tag


def test_register_dev_registers_exactly_four_pairs_before_any_run(monkeypatch):
    seen = []
    monkeypatch.setattr(c3_runner, "register", lambda i, cfg, h, scope, role: seen.append((i, h, scope, role)) or True)
    assert c3_runner.register_dev() == 4
    assert sorted(seen) == [("T1-C3-C-HARC-sh", 5, "dev", "control"), ("T1-C3-C-HARC-sh", 22, "dev", "control"),
                            ("T1-C3-HARC", 5, "dev", "select"), ("T1-C3-HARC", 22, "dev", "select")]
    m = mutant("c3_runner", ('c3_spec.PFX + s, c, h, "dev", r', 'c3_spec.PFX + s, c, 5, "dev", r'), tag="h_forced")
    monkeypatch.setattr(m, "register", lambda i, cfg, h, scope, role: seen.append((i, h)) or True)
    seen.clear()
    m.register_dev()
    assert sorted(seen) != sorted([("T1-C3-C-HARC-sh", 5), ("T1-C3-C-HARC-sh", 22), ("T1-C3-HARC", 5), ("T1-C3-HARC", 22)])


def test_cli_unknown_flag_refused_without_any_action(monkeypatch, tmp_path):
    boom = lambda *a, **k: (_ for _ in ()).throw(AssertionError("действие при неизвестном флаге"))  # noqa: E731
    for name in ("register_dev", "run"):
        monkeypatch.setattr(c3_run.R, name, boom)
    monkeypatch.setattr(c3_run.T, "DOCS", tmp_path / "docs_not_created")
    assert c3_run.main(["--bogus"]) == 2 and c3_run.main([]) == 2 and c3_run.main(["--reg", "--bogus"]) == 2
    assert not (tmp_path / "docs_not_created").exists()
    m = mutant("c3_run", ("any(a not in FLAGS for a in argv)", "all(a not in FLAGS for a in argv)"), tag="flags_all")
    assert caught(lambda: m.main(["--reg", "--bogus"]))


# ---------------- отчёт: N цикла, --check ничего не пишет ----------------
def rows_for_n():
    base = {"kind": "reg", "team": "T1", "cycle": "3", "scope": "dev"}
    return [
        {**base, "id": "A", "h": "5"}, {**base, "id": "A", "h": "22"}, {**base, "id": "B", "h": "5"}, {**base, "id": "B", "h": "22"},
        {**base, "id": "B", "h": "22"},                                              # повтор пары — не считается дважды
        {**base, "id": "A", "h": "5", "kind": "res"},                                # результат — не регистрация
        {**base, "id": "R", "h": "22", "kind": "res"},                               # результат без регистрации — тоже не пара
        {**base, "id": "F", "h": "5", "scope": "full"},
        {**base, "id": "X", "h": "5", "cycle": "2"}, {**base, "id": "Y", "h": "1", "team": "T2"},   # чужие цикл и команда
        {**base, "id": "Z", "h": "1", "scope": "full", "team": "T3", "cycle": "3"},
    ]


def check_own_pairs(mod, mp):
    mp.setattr(mod.reestr, "read", lambda *a, **k: rows_for_n())
    assert mod.own_pairs() == {"dev": 4, "full": 1}, f"N цикла 3 T1 по строкам своего цикла: {mod.own_pairs()}"


def test_n_of_cycle_counts_own_registered_pairs_only(monkeypatch):
    check_own_pairs(c3_report, monkeypatch)


@pytest.mark.parametrize("tag,old,new", [
    ("all_program_rows", 'r["kind"] == "reg" and r["team"] == "T1" and r["cycle"] == "3"', 'r["kind"] == "reg"'),
    ("any_team", 'r["kind"] == "reg" and r["team"] == "T1" and r["cycle"] == "3"', 'r["kind"] == "reg" and r["cycle"] == "3"'),
    ("any_cycle", 'r["kind"] == "reg" and r["team"] == "T1" and r["cycle"] == "3"', 'r["kind"] == "reg" and r["team"] == "T1"'),
    ("results_counted", 'r["kind"] == "reg" and r["team"] == "T1" and r["cycle"] == "3"', 'r["team"] == "T1" and r["cycle"] == "3"'),
    ("pairs_by_id_only", 'len({(r["id"], r["h"]) for r in rows if r["scope"] == sc})', 'len({r["id"] for r in rows if r["scope"] == sc})'),
    ("rows_not_pairs", 'len({(r["id"], r["h"]) for r in rows if r["scope"] == sc})', 'len([r for r in rows if r["scope"] == sc])'),
])
def test_n_of_cycle_mutants_caught(monkeypatch, tag, old, new):
    m = mutant("c3_report", (old, new), tag=tag)
    with monkeypatch.context() as mp:
        assert caught(check_own_pairs, m, mp), tag


def test_report_text_does_not_print_program_n():
    src = (SRC / "c3_report.py").read_text(encoding="utf-8")
    assert "reestr.n_program(" not in src.replace("`reestr.n_program()`", ""), "отчёт цикла 3 использует N программы (класс № 178/215)"


def _snapshot(d: Path) -> dict:
    return {str(p.relative_to(d)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.rglob("*")) if p.is_file()}


def test_real_check_is_ok_and_writes_nothing():
    before = _snapshot(c3_report.D)
    assert c3_report.main(["--check"]) == 0
    assert _snapshot(c3_report.D) == before, "--check изменил файлы отчёта"


def _no_write(mp):
    def boom(*a, **k):
        raise AssertionError("запись файла")
    mp.setattr(Path, "write_text", boom)
    mp.setattr(Path, "write_bytes", boom)


def check_report_cli(mod, mp):
    _no_write(mp)
    mp.setattr(mod, "check", lambda: [])
    assert mod.main(["--check"]) == 0, "--check при пустом списке замечаний"
    for argv in (["--chek"], ["--bogus"], [], ["--check", "--write"], ["--write", "--check"]):
        assert mod.main(argv) == 2, f"неизвестные флаги {argv} не отказаны"


def test_report_cli_check_and_unknown_flags_write_nothing(monkeypatch):
    check_report_cli(c3_report, monkeypatch)


@pytest.mark.parametrize("tag,old,new", [
    ("check_also_writes", 'if argv == ["--check"]:', 'if False:'),
    ("unknown_flag_writes", 'if argv not in (["--write"], ["--check"]):', "if False:"),
])
def test_report_cli_mutants_caught(monkeypatch, tag, old, new):
    m = mutant("c3_report", (old, new), tag=tag)
    with monkeypatch.context() as mp:
        assert caught(check_report_cli, m, mp), tag


# ---------------- dev строго: шаги и t⁺ ----------------
def check_run_dev_scope(mod, mp, tmp):
    """`--dev` считает четыре пары только на scope dev (мутант «scope full» в запуске dev — ряд с датами ≥ 2022)."""
    log = []
    mp.setattr(mod.R, "run", lambda i, cfg, h, scope: log.append((i, h, scope)))
    mp.setattr(mod.T, "write_dev", lambda: log.append("write_dev"))
    mod.run_dev()
    assert sorted(x for x in log if x != "write_dev") == [("T1-C3-C-HARC-sh", 5, "dev"), ("T1-C3-C-HARC-sh", 22, "dev"),
                                                         ("T1-C3-HARC", 5, "dev"), ("T1-C3-HARC", 22, "dev")] and log[-1] == "write_dev", log


def test_run_dev_computes_four_pairs_on_dev_scope_only(monkeypatch, tmp_path):
    check_run_dev_scope(c3_run, monkeypatch, tmp_path)
    m = mutant("c3_run", ('R.run(S.PFX + sfx, cfg, h, "dev")', 'R.run(S.PFX + sfx, cfg, h, "full")'), tag="run_dev_on_full")
    with monkeypatch.context() as mp:
        assert caught(check_run_dev_scope, m, mp, tmp_path)


def test_real_dev_panel_and_series_are_strictly_before_2022():
    """Строгость dev обеспечивает панель (`data.load('dev')` режет даты и цели) — проверяется на ней и на записанных рядах (мутант «шаги full
    в base_forecast dev» на dev-панели эквивалентен: строк ≥ 2022 в панели нет)."""
    p = engine.panel("dev")
    assert p["date"].max() <= pd.Timestamp(2021, 12, 31)
    for h in c3_spec.H2:
        assert p[f"tp{h}"].dropna().max() <= pd.Timestamp(2021, 12, 31), f"цель t⁺ после 31.12.2021 при h = {h}"
        for sfx in c3_spec.ITEMS:
            d = pd.read_parquet(engine.OUT / f"{c3_spec.PFX}{sfx}_h{h}.parquet")
            assert d["t_plus"].max() <= pd.Timestamp(2021, 12, 31) and set(d["step"]) <= set(range(2016, 2022)), f"{sfx} h = {h}: dev не строго"
