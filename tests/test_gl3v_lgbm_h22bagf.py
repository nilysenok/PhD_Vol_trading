"""Лист В18-BAGF: ворота full для `H22-60.BAG` / `H22-60.BAGK1` на синтетике (мир `.K`, обучение подменено быстрой функцией того же интерфейса). `--gate` на настоящих данных тесты не запускают.
Мутанты — подмена: инвариант обязан упасть (`MUTANT-CAUGHT`). В сеть тесты не ходят."""
from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import io
import itertools
import json
import pathlib
import shutil
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import test_gl3v_lgbm_h22bag as TB
import test_gl3v_lgbm_h22m_world as TM
from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h22a import load
from models_v2.gl3v.lgbm_h22bag import define as DF, score as SC, store, train
from models_v2.gl3v.lgbm_h22bagf import __main__ as CLI, check, closure, devequal, fullrun, gate, members, panelwin, series, vorota as V, window as W
from models_v2.gl3v.lgbm_h22g import frame as Fr, run, window as WG
from models_v2.gl3v.lgbm_h22k import layer
from models_v2.gl3v.lgbm_h22m import pipeline, window as WM
from models_v2.gl3v.lgbm_h22n import panel as PN
from models_v2.gl3v.lgbm_irao import probe as P

REAL_FIT, T = train.fit_one, pd.Timestamp
TICKS, CALLS, HOOK = {t: i for i, t in enumerate(load.TICKERS)}, [], {"fn": None}
NAMES = tuple(W.CANDS)


def synth_matrix(root, win, log=None):
    """Матрица мира: пары h22 из панели мира (цель — RV через 22 сессии своей бумаги), границы окна как у настоящей: цели считаются ПОСЛЕ отсечки по дате."""
    S = pd.read_parquet(pathlib.Path(root) / load.PANEL, columns=["date", "ticker", "rv"])
    S = S[S["date"] <= W.CUTS[win]].sort_values(["ticker", "date"]).reset_index(drop=True)
    g = S.groupby("ticker", sort=False)
    S["tp"], S["y"], S["x1"] = g["date"].shift(-22), g["rv"].shift(-22), np.log(S["rv"])
    S["x2"] = S.groupby("ticker", sort=False)["x1"].transform(lambda s: s.rolling(5, min_periods=1).mean())
    pr = S[S["y"].notna() & (S["date"] != T("2017-01-02"))].reset_index(drop=True)  # ряды мира начинаются 2017-01-03 (в панели мира будни без праздников)
    return pr, pr[["x1", "x2"]].to_numpy(), np.log(pr["y"].to_numpy() + 1e-10), ["rv", "x1"]


def fake_fit(member, pr, X, y, cols, Y, seed, b, cut=DF.CUT_DEV):
    """Быстрая подмена `train.fit_one` с тем же интерфейсом: PIT-проверка настоящая, прогноз — функция строки (ключ), члена, шага, зерна и b (на общих строках dev и full совпадает)."""
    CALLS.append((member, Y, seed, b))
    if HOOK["fn"]:
        HOOK["fn"](member, Y, seed, b, cut)
    fit, _, test = P.split(pr, Y)
    DF.check_use(pr, fit, test, Y, cut)
    t = pr.loc[test]
    day, tk = (t["date"] - T("2000-01-01")).dt.days.to_numpy(), t["ticker"].map(TICKS).to_numpy()
    raw = X[test, 0] + 0.15 * np.sin(0.011 * day + tk) + (0.02 * b + 0.05 if member == "MON" else -0.02 * b) + 0.01 * (seed - 43) + 0.003 * (Y % 7)
    return {"raw": raw, "meta": {"member": member, "year": Y, "seed": seed, "b": b, "wall_s": 0.0, "n_test": len(test)}}


@pytest.fixture(scope="module", autouse=True)
def patched():
    root, _, cal = TM.shared()
    mp = pytest.MonkeyPatch()
    mp.setattr(WM, "CAL_PIT_SHA", hashlib.sha256(cal.read_bytes()).hexdigest())
    mp.setattr(WG, "MON_FULL_SHA", TM.TW.sha_pins(root))
    mp.setattr(PN, "data_sha", lambda r: "DSHA")
    mp.setattr(train, "fit_one", fake_fit)
    D = pipeline.build(root, WM.FULL, WM.CANDS["H22-11.ENS.K"], "pit", cal_file=cal)["e"].D
    mp.setattr(WG, "BASE_M17_FULL", run.m17_of(D, D["f3"].to_numpy()))
    yield
    mp.undo()


@pytest.fixture(scope="module")
def lab(patched, tmp_path_factory):
    """Мир, 480 «готовых» dev-рядов и проверенные dev-ряды версий — СТАРЫМ путём листа В17-BAG (`score.bag_series`)."""
    root, _, cal = TM.shared()
    d = tmp_path_factory.mktemp("bagf_dev")
    pr, X, y, cols = synth_matrix(root, "dev")
    code = store.code_sha()
    for job in store.jobs():
        store.save(fake_fit(*job[:1], pr, X, y, cols, *job[1:]), store.key_of(*job, "DSHA", code), "DSHA", code, d)
    o = pipeline.build(root, WM.DEV, WM.CANDS["H22-18.ENSK1.K"], "pit", cal_file=cal)
    D, w = o["e"].D, {"e": o["e"], "S": {}, "g2": o["g2"]}
    cache = {k: np.concatenate([P.f_of(store.load_raw(k[0], Y, k[1], k[2], "DSHA", code, d)) for Y in DF.YEARS]) for k in itertools.product(DF.MEMBERS, DF.SEEDS, range(1, 17))}
    SC.bag_series(None, w, SC.Keys(pr, D), cache, "BAG", range(1, 17), True)
    m17 = {}
    for n, f in (("H22-60.BAG", w["S"]["BAG.ALL"]), ("H22-60.BAGK1", layer.apply(w["S"]["BAG.ALL"], o["g2"]))):
        D[["date", "ticker", "rv"]].assign(f=f).to_parquet(d / W.CANDS[n].dev_ref, index=False)
        m17[n] = run.m17_of(D, f, run.YEARS_DEV)
    CALLS.clear()
    return SimpleNamespace(root=root, cal=cal, dev=d, m17=m17)


def mk(lab, tmp, name="H22-60.BAG", dev=None):
    cand = dataclasses.replace(W.CANDS[name], m17_dev=lab.m17[name])
    return W.Paths(cand, vorota_csv=tmp / "VOROTA.csv", doc_root=tmp / "doc", dev_dir=dev or lab.dev, full_dir=tmp / "full", gate_dir=tmp / "gate", cal_file=lab.cal)


def allow(paths, sha=None, status="разрешено", name=None):
    paths.vorota_csv.write_text(f"candidate,status,code_sha256,date,note\n{name or paths.cand.name},{status},{sha or closure.code_sha()},2026-12-05,тест\n", encoding="utf-8")


def marker(paths, sha=None):
    devequal.write_marker(paths, sha or closure.code_sha(), 0.0, 1, paths.cand.m17_dev, 0.0)


def ready(lab, tmp, name="H22-60.BAG"):
    p = mk(lab, tmp, name)
    marker(p)
    allow(p)
    return p


def go(root, paths, workers=1, matrix_fn=synth_matrix):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = gate.main(root, paths, workers, matrix_fn)
    return rc, out.getvalue()


@pytest.fixture(scope="module")
def opened(lab, tmp_path_factory):
    """Один настоящий прогон ворот BAG на синтетике (обучений 480) и BAGK1 поверх: общий для проверок результата."""
    d = tmp_path_factory.mktemp("bagf_open")
    CALLS.clear()
    p = ready(lab, d)
    rc, text = go(lab.root, p)
    n_calls = len(CALLS)
    k1 = dataclasses.replace(p, cand=dataclasses.replace(W.CANDS["H22-60.BAGK1"], m17_dev=lab.m17["H22-60.BAGK1"]))
    marker(k1)
    allow(k1)
    CALLS.clear()
    rc1, text1 = go(lab.root, k1, matrix_fn=lambda *a: pytest.fail("BAGK1 читает матрицу обучения"))
    return SimpleNamespace(p=p, k1=k1, rc=rc, text=text, calls=n_calls, rc1=rc1, text1=text1, calls1=len(CALLS), d=d)


# --- dev-equal ---

@pytest.mark.parametrize("name", NAMES)
def test_dev_equal_reproduces_checked_dev_series_writes_marker_and_check_dev_ok(lab, tmp_path, name, capsys):
    p = mk(lab, tmp_path, name)
    assert devequal.main(lab.root, p, synth_matrix) == 0
    m = json.loads(p.marker.read_text())
    assert m["max_abs_dlnF"] == 0.0 and m["code_sha256"] == closure.code_sha() and m["m17_dev"] == pytest.approx(lab.m17[name], abs=1e-12)
    assert check.main(p) == 0 and "check(dev): OK" in capsys.readouterr().out


def test_dev_equal_catches_substituted_raw_series_reference_and_m17(lab, tmp_path):
    d = tmp_path / "dev"
    shutil.copytree(lab.dev, d)
    p = mk(lab, tmp_path, dev=d)
    f = sorted(d.glob("MON.y2019.s43.b07.*.npy"))[0]
    a = np.load(f)
    np.save(f, a + np.where(np.arange(len(a)) % 5 == 0, 1e-3, 0.0))  # MUTANT-CAUGHT: одна модель из 480, часть строк на 1e-3
    assert devequal.main(lab.root, p, synth_matrix) == 1 and not p.marker.exists()
    np.save(f, a)
    ref = pd.read_parquet(p.dev_ref)
    ref.loc[ref.index[7], "f"] *= 1 + 1e-9
    ref.to_parquet(p.dev_ref, index=False)  # MUTANT-CAUGHT: подмена проверенного dev-ряда на 1e-9
    assert devequal.main(lab.root, p, synth_matrix) == 1 and not p.marker.exists()
    q = dataclasses.replace(mk(lab, tmp_path), cand=dataclasses.replace(W.CANDS["H22-60.BAG"], m17_dev=lab.m17["H22-60.BAG"] + 1e-5))
    assert devequal.main(lab.root, q, synth_matrix) == 1  # М17 dev ≠ записанному


# --- отказы и замок ---

CASES = ("no_row", "wrong_sha", "not_allowed", "other_row", "result_exists", "series_exists", "lock_other_sha", "failed", "no_marker", "marker_other_sha", "marker_ref_changed", "no_dev_ref", "calendar_sha", "k1_no_members")


@pytest.mark.parametrize("case", CASES)
def test_gate_refusals_before_any_read_and_write(lab, tmp_path, monkeypatch, case, capsys):
    p = ready(lab, tmp_path, "H22-60.BAGK1" if case == "k1_no_members" else "H22-60.BAG")
    if case == "no_row":
        p.vorota_csv.unlink()
    elif case in ("wrong_sha", "not_allowed", "other_row"):
        allow(p, "0" * 64 if case == "wrong_sha" else None, "запрещено" if case == "not_allowed" else "разрешено", "H22-60.BAGK1" if case == "other_row" else None)
    elif case in ("result_exists", "series_exists", "lock_other_sha", "failed"):
        f = {"result_exists": p.result_md, "series_exists": p.series, "lock_other_sha": p.lock, "failed": p.failed}[case]
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(("sha кода " + "0" * 64) if case == "lock_other_sha" else "x")
    elif case == "no_marker":
        p.marker.unlink()
    elif case == "marker_other_sha":
        marker(p, "f" * 64)
    elif case == "marker_ref_changed":
        (tmp_path / "devx").mkdir()
        shutil.copy(lab.dev / p.cand.dev_ref, tmp_path / "devx" / p.cand.dev_ref)
        p = dataclasses.replace(p, dev_dir=tmp_path / "devx")
        marker(p)
        pd.read_parquet(p.dev_ref).assign(f=1.0).to_parquet(p.dev_ref, index=False)  # dev-ряд изменён после отметки
    elif case == "no_dev_ref":
        p = dataclasses.replace(p, dev_dir=tmp_path / "empty")
    elif case == "calendar_sha":
        monkeypatch.setattr(WM, "CAL_PIT_SHA", "1" * 64)
    snap = lambda: {d: TM.tree(tmp_path / d) for d in ("gate", "full", "doc")}  # noqa: E731
    before = snap()
    boom = lambda *a, **k: pytest.fail("данные читались при отказе")  # noqa: E731
    for mod, fn in ((series, "world"), (panelwin, "build_matrix"), (Fr, "check_mon_sha"), (pipeline, "build")):
        monkeypatch.setattr(mod, fn, boom)
    assert gate.main(lab.root, p, 1, boom) == 3 and "отказ --gate" in capsys.readouterr().out and snap() == before


def test_lock_written_before_any_read_and_mutant_lock_after_read_is_caught(lab, tmp_path, monkeypatch):
    p = ready(lab, tmp_path)
    seen: list = []
    real_world, real_mx = series.world, panelwin.build_matrix
    monkeypatch.setattr(series, "world", lambda *a, **k: (seen.append(p.lock.exists()), real_world(*a, **k))[1])
    mx = lambda *a, **k: (seen.append(p.lock.exists()), synth_matrix(*a, **k))[1]  # noqa: E731
    assert go(lab.root, p, matrix_fn=mx)[0] == 0 and seen == [True, True]
    shutil.rmtree(tmp_path / "gate")
    shutil.rmtree(tmp_path / "doc")
    marker(p)
    seen.clear()
    monkeypatch.setattr(V, "start_lock", lambda *a, **k: True)  # мутант: замок не ставится до чтения
    go(lab.root, p, matrix_fn=mx)
    assert not any(seen), "MUTANT-CAUGHT: замок после чтения"


def test_cli_unknown_arguments_and_candidates_refused_without_reading(monkeypatch, capsys):
    monkeypatch.setattr(gate, "main", lambda *a, **k: pytest.fail("ворота запущены"))
    for a in (["--gate"], ["--gate", "--cand", "H22-60.BAG"], ["--gate", "--cand", "X", "--data-root", "r"], ["--bogus"], ["--sha", "--check"], ["--gate", "--cand", "H22-60.BAG", "--data-root", "r", "--workers", "0"],
              ["--full"]):
        assert CLI.main(a) == 2, a
    assert CLI.main(["--sha"]) == 0 and capsys.readouterr().out.strip().splitlines()[-1] == closure.code_sha()


# --- ворота на синтетике ---

def test_gate_end_to_end_known_answer_result_tables_and_check_reads_only(lab, opened, capsys):
    p = opened.p
    assert opened.rc == 0 and opened.calls == W.N_MODELS == 480 and "известный ответ: база F3 full" in opened.text
    assert all(f.exists() for f in (p.lock, p.series, p.result_md, p.result_csv, p.members, p.members_meta)) and not p.failed.exists()
    S, r = pd.read_parquet(p.series), pd.read_csv(p.result_csv, dtype=str).iloc[0]
    assert S["date"].max() < WG.FORBIDDEN_FROM and {"f", "f_s42", "f_s43", "f_s44", "tcal", "tpan"} <= set(S.columns) and "g2" not in S.columns
    ql = (lambda a, g: a / g - np.log(a / g) - 1.0)(S["rv"].to_numpy(), S["f"].to_numpy())  # QLIKE r − ln r − 1, независимо от `common`
    yr = S["date"].dt.year.to_numpy()
    ok = (yr >= 2017) & (yr <= 2025)
    assert float(r["m17_full"]) == pytest.approx(pd.Series(ql[ok]).groupby(S["ticker"].to_numpy()[ok]).mean().mean(), rel=1e-12)
    by = json.loads(r["m17_by_year"])
    assert sorted(by) == [str(y) for y in range(2017, 2026)] and sorted(json.loads(r["m17_by_seed"])) == ["42", "43", "44"]
    assert r["code_sha256"] == closure.code_sha() and r["models"] == "480" and r["status"] in ("пройдены", "не пройдены") and r["calendar_sha256"] == WM.CAL_PIT_SHA
    assert float(r["step2021_max_dln"]) == 0.0 and float(r["m17_dev"]) == pytest.approx(lab.m17["H22-60.BAG"], abs=1e-12)
    assert set(json.loads(r["k_by_year"])) == {"H22-11.ENS.K"} and "справочно H22-11.ENS.K" in opened.text and "по зёрнам" in opened.text
    snap = TM.tree(opened.d)
    assert check.main(p) == 0 and TM.tree(opened.d) == snap  # --check ничего не пишет
    assert go(lab.root, p)[0] == 3  # повтор — только --check
    assert "check: OK" in capsys.readouterr().out
    real = p.series.read_bytes()
    S.loc[S.index[9], "f"] *= 1.1
    S.to_parquet(p.series, index=False)
    assert check.main(p) == 1  # подменена ячейка ряда
    p.series.write_bytes(real)
    assert check.main(p) == 0


def test_gate_prints_and_records_no_single_realizations_on_full():
    src = "\n".join(f.read_text() for f in (W.REPO / "models_v2/gl3v/lgbm_h22bagf").glob("*.py"))
    assert "singles(" not in src and "SC.singles" not in src  # одиночные реализации на full не строятся
    assert "singles(" in pathlib.Path(SC.__file__).read_text()  # проверка не пустая: функция в dev-листе есть


def test_k1_reuses_trained_members_without_training_and_is_separate_opening(lab, opened):
    assert opened.rc1 == 0 and opened.calls1 == 0 and "обучений нет" in opened.text1
    S0, S1 = (pd.read_parquet(x.series) for x in (opened.p, opened.k1))
    assert "g2" in S1.columns and (S1["g2"] > 0).any()
    assert np.array_equal(layer.apply(S0["f"].to_numpy(), S1["g2"].to_numpy()), S1["f"].to_numpy())  # BAGK1 = слой K1 поверх ряда BAG, побитно
    r0, r1 = (pd.read_csv(x.result_csv, dtype=str).iloc[0] for x in (opened.p, opened.k1))
    assert r1["candidate"] == "H22-60.BAGK1" and r0["members_sha256"] == r1["members_sha256"] and set(json.loads(r1["k_by_year"])) == {"H22-11.ENS.K", "H22-18.ENSK1.K"}
    assert opened.k1.lock.exists() and opened.k1.result_csv != opened.p.result_csv


def test_k1_refused_before_bag_and_after_bag_failure(lab, tmp_path):
    p = ready(lab, tmp_path, "H22-60.BAGK1")
    assert go(lab.root, p)[0] == 3 and not p.lock.exists()  # членов full ещё нет
    V.mark_failed(dataclasses.replace(p, cand=W.CANDS["H22-60.BAG"]), "тест")
    assert any("завершились отказом" in b for b in V.preconditions(p, closure.code_sha()))


def test_resume_after_interrupt_trains_only_missing_models_and_gives_identical_result(lab, opened, tmp_path):
    p = ready(lab, tmp_path)
    CALLS.clear()

    def stop(member, Y, seed, b, cut):
        if len(CALLS) == 150:
            raise KeyboardInterrupt

    HOOK["fn"] = stop
    try:
        with pytest.raises(KeyboardInterrupt):
            go(lab.root, p)
    finally:
        HOOK["fn"] = None
    assert p.lock.exists() and not p.failed.exists() and not p.series.exists() and len(list(p.full_dir.glob("*.npy"))) == 149
    CALLS.clear()
    rc, text = go(lab.root, p)
    assert rc == 0 and "возобновление" in text and len(CALLS) == 480 - 149  # готовые не пересчитаны
    a, b = pd.read_parquet(p.series), pd.read_parquet(opened.p.series)
    assert np.array_equal(a["f"].to_numpy(), b["f"].to_numpy()) and np.array_equal(a["f_s43"].to_numpy(), b["f_s43"].to_numpy())  # результат тот же, что без прерывания


def test_base_mismatch_stops_before_training_and_leaves_lock_and_failed_mark(lab, tmp_path, monkeypatch):
    p = ready(lab, tmp_path)
    monkeypatch.setattr(WG, "BASE_M17_FULL", WG.BASE_M17_FULL + 1e-3)
    CALLS.clear()
    with pytest.raises(SystemExit, match="база F3"):
        go(lab.root, p)
    assert p.lock.exists() and p.failed.exists() and not CALLS and not p.series.exists() and not p.result_csv.exists()
    assert go(lab.root, p)[0] == 3  # после отказа повтор невозможен без решения дирижёра


def test_dev_part_not_equal_to_checked_dev_series_stops_and_leaves_lock(lab, opened, tmp_path):
    d = tmp_path / "dev"
    shutil.copytree(lab.dev, d)
    p = mk(lab, tmp_path, dev=d)
    shutil.copytree(opened.p.full_dir, p.full_dir)  # обучения готовы: проверяется только сборка
    ref = pd.read_parquet(p.dev_ref)
    ref.loc[ref.index[300], "f"] *= 1 + 1e-7
    ref.to_parquet(p.dev_ref, index=False)
    marker(p)
    allow(p)
    with pytest.raises(SystemExit, match="dev-часть"):
        go(lab.root, p)
    assert p.lock.exists() and p.failed.exists() and not p.series.exists() and not p.result_csv.exists()


def test_step2021_mutant_shared_rows_differ_stops_after_first_group(lab, tmp_path, monkeypatch):
    p = ready(lab, tmp_path)
    CALLS.clear()

    def bad(member, pr, X, y, cols, Y, seed, b, cut=DF.CUT_DEV):
        r = fake_fit(member, pr, X, y, cols, Y, seed, b, cut)
        return {**r, "raw": r["raw"] + (1e-6 if Y == 2021 and cut == W.CUTS["full"] else 0.0)}  # шаг 2021 full ≠ dev на общих строках

    monkeypatch.setattr(train, "fit_one", bad)
    with pytest.raises(SystemExit, match="шаг 2021"):
        go(lab.root, p)
    assert len(CALLS) == 96 and p.failed.exists() and not p.series.exists()  # остановка после группы 2021, остальные 384 не обучались


def test_future_row_in_training_matrix_refused_and_predicate_on_reading(lab, tmp_path):
    p = ready(lab, tmp_path)
    CALLS.clear()

    def future(root, win, log=None):
        pr, X, y, cols = synth_matrix(root, win)
        row = pr.iloc[[-1]].assign(date=T("2026-03-03"), tp=T("2026-04-03"))
        return pd.concat([pr, row], ignore_index=True), np.vstack([X, X[-1:]]), np.append(y, y[-1]), cols

    with pytest.raises(SystemExit, match="позже"):
        go(lab.root, p, matrix_fn=future)  # строка ≥ 2026-03-02 в матрице: отказ до обучения
    assert not CALLS and p.failed.exists()
    pr = synth_matrix(lab.root, "full")[0]
    assert pr["date"].max() <= T("2026-02-27") and pr["tp"].max() <= T("2026-02-27") and pr["date"].max() < WG.FORBIDDEN_FROM  # настоящая граница full
    with pytest.raises(SystemExit):
        panelwin.check_window(pr.assign(date=pr["date"].where(pr.index != 0, T("2026-03-02"))), "full")


# --- усреднение, прореживание, матрица ---

def test_average_over_b_known_answer_and_arithmetic_mean_mutant():
    keys = SimpleNamespace(pos=np.array([2, 0, 1]), years=(2017,))
    cache = {(m, s, b): np.array([1.0, 2.0, 4.0]) * np.exp(0.01 * s + 0.1 * b + (0.3 if m == "MON" else 0.0)) for m, s, b in itertools.product(DF.MEMBERS, DF.SEEDS, range(1, 17))}
    mem = members.member_dict(keys, cache)
    base = np.array([4.0, 1.0, 2.0])  # строки кадра в порядке pos
    exp = base * np.exp(0.01 * np.mean(DF.SEEDS) + 0.1 * np.mean(range(1, 17)))  # среднее ln по 16 b и 3 зёрнам — в закрытой форме
    assert np.allclose(mem["f3"], exp, rtol=1e-13) and np.allclose(mem["mon"], exp * np.exp(0.3), rtol=1e-13)
    assert np.allclose(mem["f3_s43"], base * np.exp(0.43 + 0.1 * 8.5), rtol=1e-13)
    arith = np.mean([cache[("F3", s, b)] for s in DF.SEEDS for b in range(1, 17)], axis=0)[keys.pos]
    assert not np.allclose(arith, exp, rtol=1e-6), "MUTANT-CAUGHT: арифметическое среднее вместо среднего ln"


def test_thinning_blocks_by_date_and_row_wise_mutant_is_caught(monkeypatch):
    pr, *_ = TB.synth()
    members.check_thinning(pr, 2017, 42, 3)  # блоки по датам — проходит
    real = DF.drop_rows

    def rowwise(dates, fit, b, seed, frac=DF.FRAC):
        k = len(real(dates, fit, b, seed, frac))
        return np.sort(np.random.default_rng(DF.gen_seed(b, seed)).choice(np.asarray(fit), k, replace=False))  # случайные строки того же числа

    monkeypatch.setattr(DF, "drop_rows", rowwise)
    with pytest.raises(SystemExit, match="не блоками по датам"):  # MUTANT-CAUGHT: прореживание по строкам, а не по датам
        members.check_thinning(pr, 2017, 42, 3)
    with pytest.raises(SystemExit):
        fullrun.run((pr, np.zeros((len(pr), 1)), np.zeros(len(pr)), ["rv"]), (2017,), 1, "d", "c", pathlib.Path("/nonexistent"), W.CUTS["full"], say=lambda s: None, only=[("F3", 2017, 42, 3)])


def test_pool_equals_inline_with_real_lightgbm_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "fit_one", REAL_FIT)
    pr, X, y, cols = TB.synth()
    jobs, m, out = [("F3", 2017, 42, 1), ("MON", 2017, 43, 2)], (pr, X, y, cols), {w: tmp_path / f"w{w}" for w in (1, 2)}
    for w in (2, 1):  # сначала процессы fork (в родителе LightGBM не запускался), затем один процесс
        assert fullrun.run(m, (2017,), w, "d", "c", out[w], W.CUTS["full"], say=lambda s: None, only=jobs)[:2] == (2, 2)
    for j in jobs:
        k = store.key_of(*j, "d", "c")
        assert np.array_equal(np.load(store.path_of(*j, k, "npy", out[1])), np.load(store.path_of(*j, k, "npy", out[2])))  # процессы fork = один процесс, побитно
    assert fullrun.run(m, (2017,), 2, "d", "c", out[2], W.CUTS["full"], say=lambda s: pytest.fail("готовое пересчитано"), only=jobs)[:2] == (2, 2)  # возобновление: готовое пропущено


def test_matrix_window_predicate_dev_equality_and_mutants(tmp_path, monkeypatch):
    own, ext = list(data.OWN_FEATURES), [f"e{i}" for i in range(211)]
    (tmp_path / "config.json").write_text(json.dumps({"feature_cols": own + ext}))
    monkeypatch.setattr(data, "CONFIG", tmp_path / "config.json")
    days = pd.DatetimeIndex(list(pd.bdate_range("2015-01-01", "2018-06-30")) + list(pd.bdate_range("2021-09-01", "2022-03-15")) + list(pd.bdate_range("2026-01-05", "2026-03-31")))
    rng = np.random.default_rng(1)
    F = pd.DataFrame({"date": np.repeat(days, 17), "ticker": list(data.TICKERS) * len(days)})
    for c in own + ext:
        F[c] = rng.lognormal(size=len(F)) if c == "rv" else np.where(rng.random(len(F)) < 0.05, np.nan, rng.normal(size=len(F)))
    for rel, cols in ((PN.DISS_REL, ["date", "ticker"] + own + ext), (PN.PIT_REL, ["date", "ticker"] + ext)):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        F[cols].to_parquet(tmp_path / rel, index=False)
    pr, X, y, cols = panelwin.build_matrix(tmp_path, "full")
    assert T("2026-01-05") <= pr["date"].max() <= T("2026-02-27") and pr["tp"].max() <= T("2026-02-27") and (pr["date"] < WG.FORBIDDEN_FROM).all()  # предикат: строки 02.03.2026 и позже в память не попали
    m = panelwin.build_matrix(tmp_path, "dev")
    assert m[0]["date"].max() <= T("2021-12-31") and m[0]["tp"].max() <= T("2021-12-31") and panelwin.same_as_dev_matrix(tmp_path, m)
    assert not panelwin.same_as_dev_matrix(tmp_path, (m[0], m[1] + np.where(np.arange(len(m[1]))[:, None] == 3, 1e-9, 0.0), m[2], m[3]))  # MUTANT-CAUGHT: матрица dev ≠ листа В17-BAG
    monkeypatch.setitem(W.CUTS, "full", T("2100-01-01"))  # мутант «без предиката»: граница отодвинута — вторая страховка отказывает
    with pytest.raises(SystemExit, match="позже"):
        panelwin.build_matrix(tmp_path, "full")


def test_sha_covers_bag_definition_and_gate_modules_and_changes_with_any_byte(monkeypatch):
    files = closure.files()
    for need in ("models_v2/gl3v/lgbm_h22bag/define.py", "models_v2/gl3v/lgbm_h22bag/train.py", "models_v2/gl3v/lgbm_h22bagf/gate.py", "models_v2/gl3v/lgbm_h22m/window.py", "models_v2/gl3v/lgbm_irao/probe.py"):
        assert need in files
    s = closure.code_sha()
    assert len(s) == 64 and s == closure.code_sha()
    real = pathlib.Path.read_bytes
    monkeypatch.setattr(pathlib.Path, "read_bytes", lambda self: real(self) + (b"#" if self.as_posix().endswith("lgbm_h22bag/define.py") else b""))
    assert closure.code_sha() != s  # MUTANT-CAUGHT: байт в определении версии меняет sha ворот
