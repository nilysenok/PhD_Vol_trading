"""Лист В13-H5A: H5-7.SREZ (срез над GF175) и инструмент ворот h5 — синтетический мир в tmp_path (реальные данные и `--gate` не используются).
Мир: 17 бумаг × будни 2016-01-04 … 2026-03-31; AR-уровень даты + дрейфующий уровень бумаги + шум; ряды зёрен dev / add (с запретными строками ≥ 2026-03-02) / тест 2019.
Эталон среза — независимый перебор циклами. Мутанты — monkeypatch: «MUTANT-CAUGHT» — тест падает на мутанте.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import pathlib
import shutil

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common.data import TICKERS
from models_v2.gl3v.lgbm_h22a import layers as Ly
from models_v2.gl3v.lgbm_h5a import __main__ as cli
from models_v2.gl3v.lgbm_h5a import check, closure, dev, devequal, frames, gate, layer, read, results, score, spec

SEEDS = spec.SEEDS
DATES = pd.bdate_range("2016-01-04", "2026-03-31")
BAD_FROM = pd.Timestamp("2026-03-02")
X0 = pd.Timestamp("2019-06-28")


# ---- мир -----------------------------------------------------------------------------------------------------------------------------------
def _raw() -> tuple:
    """(RV панели [даты × бумаги], ln f зёрен) — детерминированно; f не зависит от RV будущего."""
    rng = np.random.default_rng(7)
    n, k = len(DATES), len(TICKERS)
    c = np.zeros(n)
    for i in range(1, n):
        c[i] = 0.9 * c[i - 1] + 0.25 * rng.standard_normal()
    mu = np.linspace(-1.0, 1.0, k)[None, :] + np.cumsum(0.03 * rng.standard_normal((n, k)), axis=0)  # уровень бумаги дрейфует: якорь m252 отстаёт — w внутри сетки, не 0 и не 1
    rv = np.exp(mu + c[:, None] + 0.3 * rng.standard_normal((n, k)) - 5.0)
    return rv, {s: mu - 5.0 + 0.8 * c[:, None] + 0.3 * rng.standard_normal((n, k)) for s in SEEDS}


def build_world(tmp: pathlib.Path, corrupt_after: pd.Timestamp | None = None) -> spec.Paths:
    """Файлы входов и выходов в tmp. corrupt_after — RV панели после даты (и цели строк с t⁺ после неё) × 1000; прогноз f не меняется."""
    rv, lf = _raw()
    if corrupt_after is not None:
        rv = np.where((DATES > corrupt_after)[:, None], rv * 1000.0, rv)
    p = spec.Paths(root=tmp / "root", ref_root=tmp / "root", vorota_csv=tmp / "VOROTA.csv", doc_dir=tmp / "vorota" / spec.NAME, data_dir=tmp / "h5a")
    p.panel().parent.mkdir(parents=True)
    pd.DataFrame({"date": np.repeat(DATES.to_numpy(), len(TICKERS)), "ticker": list(TICKERS) * len(DATES), "rv": rv.reshape(-1)}).to_parquet(p.panel(), index=False)
    n = len(DATES) - 5
    for s in SEEDS:
        S = pd.DataFrame({"date": np.repeat(DATES[:n].to_numpy(), len(TICKERS)), "ticker": list(TICKERS) * n, "tp": np.repeat(DATES[5:].to_numpy(), len(TICKERS)),
                          "rv": rv[5:].reshape(-1), "f": np.exp(lf[s][:n]).reshape(-1)})
        p.series("dev", s).parent.mkdir(parents=True, exist_ok=True)
        S[S["tp"] <= spec.CUT_DEV].drop(columns="tp").to_parquet(p.series("dev", s), index=False)
        add = S[(S["tp"] > spec.CUT_DEV) & ((S["tp"] <= pd.Timestamp("2026-02-27")) | (S["date"] >= BAD_FROM))]  # + запретные строки d ≥ 2026-03-02
        add.drop(columns="tp").to_parquet(p.series("add", s), index=False)
        p.t19(s).parent.mkdir(parents=True, exist_ok=True)
        T = S[S["date"].dt.year.between(2017, 2019) & (S["tp"] <= pd.Timestamp("2020-02-10"))]
        T.assign(year=T["date"].dt.year).to_parquet(p.t19(s), index=False)
    return p


def own_m17(S: pd.DataFrame, col: str, years=range(2017, 2026)) -> float:
    """М17 независимо: QLIKE r − ln r − 1 строки (среднее по зёрнам), среднее по бумаге, среднее по 17 бумагам; годы даты `years`, rv > 0."""
    m = (S["date"].dt.year.isin(list(years)) & (S["rv"] > 0)).to_numpy()
    q = np.mean([(S["rv"] / S[f"{col}_s{s}"]) - np.log(S["rv"] / S[f"{col}_s{s}"]) - 1.0 for s in SEEDS], axis=0)
    return float(pd.Series(q[m]).groupby(S["ticker"].to_numpy()[m]).mean().mean())


def brute_anchor(P: pd.DataFrame) -> pd.Series:
    """m252 циклами: среднее RV бумаги за последние 252 строки по день d включительно (не меньше 126)."""
    out = pd.Series(np.nan, index=P.index)
    for t in TICKERS:
        v = P[P["ticker"] == t].sort_values("date")
        out[v.index[125:]] = [v["rv"].to_numpy()[max(0, i - 251):i + 1].mean() for i in range(125, len(v))]
    return out


def brute_stage(fr: pd.DataFrame, grid=Ly.GW, frozen: bool = False) -> tuple:
    """(G, w) циклами по карточке: ln G = ln F + w·[(la − ср. la) − (ln F − ср. ln F)] на бумагах даты с якорем (≥ 12); w — минимум суммы QLIKE закрытых пар (≥ 60), ничья — меньшее."""
    n, F, la = len(fr), fr["F"].to_numpy(), np.log(fr["m252"].to_numpy())
    date, tp, y = fr["date"].to_numpy(), fr["tp"].to_numpy(), fr["rv"].to_numpy()
    by_date: dict = {}
    for i, d in enumerate(date):
        by_date.setdefault(d, []).append(i)

    def apply(wv: float) -> np.ndarray:
        out = F.copy()
        for ix in by_date.values():
            fin = [i for i in ix if np.isfinite(la[i])]
            if wv == 0 or len(fin) < 12:
                continue
            mk, ma = np.mean([np.log(F[i]) for i in fin]), np.mean([la[i] for i in fin])
            for i in fin:
                out[i] = np.exp(np.log(F[i]) + wv * ((la[i] - ma) - (np.log(F[i]) - mk)))
        return out

    cand = {v: apply(v) for v in grid}
    ql = {v: np.where(y > 0, y / cand[v] - np.log(np.where(y > 0, y, 1.0) / cand[v]) - 1.0, 0.0) for v in grid}
    order, top = np.argsort(tp, kind="stable"), np.datetime64(spec.D_STAR, "ns")
    G, w, sums, cnt, ptr = np.empty(n), np.zeros(n), {v: 0.0 for v in grid}, 0, 0
    for d in sorted(by_date):
        while ptr < n and tp[order[ptr]] <= (min(d, top) if frozen else d):
            j = order[ptr]
            ptr += 1
            if y[j] > 0:
                cnt += 1
                for v in grid:
                    sums[v] += ql[v][j]
        wv = min(grid, key=lambda v: sums[v]) if cnt >= 60 else 0.0
        for i in by_date[d]:
            w[i], G[i] = wv, cand[wv][i]
    return G, w


@pytest.fixture(scope="module")
def world(tmp_path_factory) -> spec.Paths:
    return build_world(tmp_path_factory.mktemp("w"))


@pytest.fixture(scope="module")
def devrun(world):
    return dev.run(world, [])


@pytest.fixture(scope="module")
def full_S(world):
    return dev.series_of(dev.staged(frames.full_frames(world, []).frames))


@pytest.fixture(scope="module")
def synth(world, devrun):
    """Эталон dev-equal на синтетике (независимый перебор) и известные ответы мира."""
    G = [brute_stage(f)[0] for f in devrun["dev"]]
    Gt = [brute_stage(f, frozen=True)[0] for f in devrun["fz"]]
    D = [f.assign(G=g) for f, g in zip(devrun["dev"], G)]
    T = [f.assign(G=g)[f["part"] == "test"].reset_index(drop=True) for f, g in zip(devrun["fz"], Gt)]
    return {"dev": [d[["date", "ticker", "G"]] for d in D], "m17_dev": score.m17_frames(D, "G"), "m17_dev_base": score.m17_frames(D, "F"),
            "t19": score.m17_frames(T, "G"), "t19_base": score.m17_frames(T, "F"), "files": {"r2.py": "x"}}


def refs(synth: dict) -> dict:
    """Известные ответы мира вместо реальных констант spec (как 0,361472 и т. д. — шесть знаков)."""
    return {"REF_DEV": round(synth["m17_dev"], 6), "REF_DEV_BASE": synth["m17_dev_base"], "REF_T19": round(synth["t19"], 6), "REF_T19_BASE": round(synth["t19_base"], 6)}


@pytest.fixture()
def known(monkeypatch, synth, full_S):
    for k, v in (refs(synth) | {"BASE_M17_FULL": own_m17(full_S, "F")}).items():
        monkeypatch.setattr(spec, k, v)


@pytest.fixture(scope="module")
def ready_dir(world, synth, tmp_path_factory):
    """Результат `--dev-equal` на синтетике: dev-ряд версии и отметка с sha кода."""
    p = dataclasses.replace(world, data_dir=tmp_path_factory.mktemp("ready") / "h5a")
    with pytest.MonkeyPatch.context() as m:
        for k, v in refs(synth).items():
            m.setattr(spec, k, v)
        assert devequal.main(p, lambda _p: synth) == 0
    return p.data_dir


def allow(p: spec.Paths, sha: str | None = None, status: str = "разрешено", cand: str = spec.NAME) -> None:
    p.vorota_csv.write_text(f"candidate,status,code_sha256,date,note\n{cand},{status},{sha or closure.code_sha()},2026-12-05,тест\n", encoding="utf-8")


@pytest.fixture()
def env(tmp_path, world, ready_dir, known):
    p = dataclasses.replace(world, vorota_csv=tmp_path / "VOROTA.csv", doc_dir=tmp_path / "vorota" / spec.NAME, data_dir=tmp_path / "h5a")
    shutil.copytree(ready_dir, p.data_dir)
    allow(p)
    return p


def tree(root: pathlib.Path) -> dict:
    return {str(f.relative_to(root)): f.stat().st_size for f in sorted(root.rglob("*")) if f.is_file()}


# ---- известный ответ среза -----------------------------------------------------------------------------------------------------------------
def test_known_identity_w0_returns_f_bitwise_and_mutant_roundtrip_is_caught(devrun, monkeypatch):
    fr = devrun["dev"][0]
    G, w, _ = layer.slice_stage(fr, grid=(0.0,))
    assert np.array_equal(G, fr["F"].to_numpy()) and not w.any()
    real = Ly.xs
    monkeypatch.setattr(Ly, "xs", lambda f, la, w_, dt: np.exp(np.log(real(f, la, w_, dt))))  # мутант: exp(ln F) вместо F
    assert not np.array_equal(layer.slice_stage(fr, grid=(0.0,))[0], fr["F"].to_numpy()), "MUTANT-CAUGHT"


def test_known_w1_relative_level_equals_anchor_and_mutant_sign_is_caught(devrun, monkeypatch):
    fr = devrun["dev"][0]

    def dev_(f):
        G, w, n = layer.slice_stage(f, grid=(1.0,))
        d = f.assign(lg=np.log(G), la=np.log(f["m252"]), n=n)
        d = d[(d["n"] >= 60) & d["la"].notna()]
        g = d.groupby("date")
        ok = g["la"].transform("size") >= 12
        return float(np.abs((d["lg"] - g["lg"].transform("mean")) - (d["la"] - g["la"].transform("mean")))[ok].max())

    assert dev_(fr) <= 1e-12
    real = Ly.xs
    monkeypatch.setattr(Ly, "xs", lambda f, la, w_, dt: real(f, -np.asarray(la, float), w_, dt))  # мутант: знак отклонения якоря перепутан
    assert dev_(fr) > 1e-3, "MUTANT-CAUGHT"


def test_known_mean_ln_by_date_is_preserved_and_mutant_uncentered_is_caught(devrun, monkeypatch):
    fr = devrun["dev"][0]

    def drift(f):
        G, _, _ = layer.slice_stage(f, grid=(0.5,))  # w фиксирован (0 или 0,5): PIT не может «спрятать» мутанта выбором w = 0
        d = f.assign(g=np.log(G), f_=np.log(f["F"]))[f["m252"].notna()]
        return float(np.abs(d.groupby("date")["g"].mean() - d.groupby("date")["f_"].mean()).max())

    assert drift(fr) <= 1e-12
    monkeypatch.setattr(Ly, "xs", lambda f, la, w_, dt: np.exp(np.log(f) + np.asarray(w_) * (np.nan_to_num(la) - np.log(f))))  # мутант: без центрирования
    assert drift(fr) > 1e-3, "MUTANT-CAUGHT"


def test_brute_force_matches_layer_anchor_and_mutant_minp_is_caught(devrun, monkeypatch):
    fr, P = devrun["dev"][0], devrun["world"].panel
    m = P.assign(b=brute_anchor(P)).merge(devrun["world"].anchors, on=["date", "ticker"])
    assert np.allclose(m["b"], m["m252"], rtol=1e-12, equal_nan=True)
    G, w = brute_stage(fr)
    assert len(set(w)) >= 2 and np.abs(np.log(G) - np.log(fr["G"])).max() <= 1e-12 and (w == fr["w"]).all()
    monkeypatch.setattr(Ly, "MINP", 10 ** 9)  # мутант: порог числа закрытых пар
    assert (layer.slice_stage(fr)[1] != w).any(), "MUTANT-CAUGHT"


# ---- PIT -----------------------------------------------------------------------------------------------------------------------------------
def _early_g(p):
    G = dev.staged([frames.dev_frames(p, []).frames[0]])[0]
    return G[G["date"] <= X0]["G"].to_numpy()


def test_pit_leak_future_corruption_does_not_change_early_g_and_mutants_are_caught(tmp_path, monkeypatch):
    pn, pc = build_world(tmp_path / "n"), build_world(tmp_path / "c", X0)
    a, b = _early_g(pn), _early_g(pc)
    assert len(a) > 10000 and (a == b).all()  # порча ×1000 после X0: G строк d ≤ X0 не меняется (Δ = 0)
    with monkeypatch.context() as m:  # мутант «пара закрыта по d»
        m.setattr(layer, "make_pairs", lambda d, tp, y, frozen: Ly.Pairs(d, d, y))
        assert np.abs(_early_g(pn) - _early_g(pc)).max() > 1e-6, "MUTANT-CAUGHT: закрытие по d"
    real = layer.anchor_m252
    with monkeypatch.context() as m:  # мутант «окно якоря +1 день»
        m.setattr(layer, "anchor_m252", lambda P: real(P.assign(rv=P.groupby("ticker", sort=False)["rv"].shift(-1))))
        assert np.abs(_early_g(pn) - _early_g(pc)).max() > 1e-6, "MUTANT-CAUGHT: якорь +1 день"


def test_dev_guard_refuses_row_after_cut_and_t19_target_after_limit(devrun, world, tmp_path):
    fr = devrun["dev"][0].tail(5).assign(tp=pd.Timestamp("2022-01-03"))
    with pytest.raises(read.Refusal):
        read.guard_frame(fr, spec.CUT_DEV, False, "x")
    p = build_world(tmp_path)
    T = pd.read_parquet(p.t19(42))
    T.loc[T.index[-1], "tp"] = pd.Timestamp("2020-03-02")
    T.to_parquet(p.t19(42), index=False)
    W = frames.dev_frames(p, [])
    with pytest.raises(read.Refusal):
        frames.t19_frames(p, W.panel, W.anchors, [])


def test_frozen_test2019_params_constant_equal_to_dstar_value_and_mutant_unfrozen_is_caught(devrun, monkeypatch):
    z = devrun["fz"][0]
    t, pool = z[z["part"] == "test"], z[z["part"] == "pul"].reset_index(drop=True)
    w_star = layer.slice_stage(pool)[1][-1]  # w на последней дате пула (2018-12-31), размороженный расчёт
    assert t["w"].nunique() == 1 and t["w"].iloc[0] == w_star and t["npairs"].nunique() == 1
    assert t["npairs"].iloc[0] == int(((pd.to_datetime(pool["tp"]) <= spec.D_STAR) & (pool["rv"] > 0)).sum())
    monkeypatch.setattr(layer, "make_pairs", lambda d, tp, y, frozen: Ly.Pairs(d, tp, y))  # мутант: пары не заморожены
    zz = z.assign(**dict(zip(("G", "w", "npairs"), layer.slice_stage(z, frozen=True))))
    assert zz[zz["part"] == "test"]["npairs"].nunique() > 1, "MUTANT-CAUGHT"  # пары 2019 года попадают в оценку
    Gb, wb = brute_stage(z, frozen=True)
    monkeypatch.undo()
    assert (wb == z["w"].to_numpy()).all() and np.abs(np.log(Gb) - np.log(z["G"])).max() <= 1e-12


# ---- отказы, замок, предикат ---------------------------------------------------------------------------------------------------------------
def no_reads(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("данные читались при отказе")
    monkeypatch.setattr(read, "read", boom)
    monkeypatch.setattr(frames, "full_frames", boom)


CASES = {"no_row": lambda e: e.vorota_csv.unlink(), "wrong_sha": lambda e: allow(e, "0" * 64), "not_allowed": lambda e: allow(e, status="запрещено"),
         "other_candidate_row": lambda e: allow(e, cand="H1-5.OBA"), "result_exists": lambda e: (e.doc_dir.mkdir(parents=True), e.result_md.write_text("x")),
         "series_exists": lambda e: e.full_series.write_text("x"), "lock_exists": lambda e: e.lock.write_text("x"), "no_marker": lambda e: e.marker.unlink(),
         "marker_other_sha": lambda e: e.marker.write_text(e.marker.read_text().replace(closure.code_sha(), "f" * 64)),
         "marker_loose": lambda e: e.marker.write_text(json.dumps(json.loads(e.marker.read_text()) | {"max_abs_dlnF": 1e-9})), "no_dev_series": lambda e: e.dev_series.unlink()}


@pytest.mark.parametrize("case", list(CASES))
def test_gate_refusals_before_any_read_and_write(env, monkeypatch, case, capsys):
    CASES[case](env)
    before = tree(env.data_dir.parent)
    no_reads(monkeypatch)
    assert gate.main(env) == 3
    assert "отказ --gate" in capsys.readouterr().out and tree(env.data_dir.parent) == before
    if case not in ("lock_exists", "series_exists", "result_exists"):
        assert not env.lock.exists() and not env.full_series.exists() and not env.result_md.exists()


def test_lock_written_before_any_read_and_mutant_lock_after_read_is_caught(env, monkeypatch):
    seen: list = []
    real = read.read

    def spy(*a, **k):
        seen.append(env.lock.exists())
        return real(*a, **k)

    with monkeypatch.context() as m:
        m.setattr(read, "read", spy)
        assert gate.main(env) == 0
    assert len(seen) >= 7 and all(seen)
    for f in (env.lock, env.full_series, env.result_csv, env.result_md):
        f.unlink()
    seen.clear()
    with monkeypatch.context() as m:  # мутант: замок ставится после чтения (шаг замка — пустой)
        m.setattr(gate, "start_lock", lambda *a, **k: None)
        m.setattr(read, "read", spy)
        assert gate.main(env) == 0
    assert not all(seen), "MUTANT-CAUGHT: замок после чтения"


def test_predicate_excludes_forbidden_rows_and_mutants_without_filter_are_caught(world, monkeypatch):
    assert pd.read_parquet(world.series("add", 42))["date"].max() >= BAD_FROM and pd.read_parquet(world.panel())["date"].max() >= BAD_FROM  # запретные строки в файлах есть
    W = frames.full_frames(world, [])
    assert W.panel["date"].max() < BAD_FROM and all(f["date"].max() < BAD_FROM and f["tp"].max() < BAD_FROM for f in W.frames)
    with monkeypatch.context() as m:  # мутант «без предиката»: вторая страховка — отказ
        m.setattr(read, "predicate", lambda b, s: None)
        with pytest.raises(read.Refusal, match="за границей"):
            frames.full_frames(world, [])
    with monkeypatch.context() as m:  # мутант «без предиката и без страховки»: запретные строки в памяти — тест выше упал бы
        m.setattr(read, "predicate", lambda b, s: None)
        m.setattr(read, "check_dates", lambda *a, **k: None)
        W2 = frames.full_frames(world, [])
        assert W2.panel["date"].max() >= BAD_FROM, "MUTANT-CAUGHT: чтение без фильтра даты"


def test_forbidden_rows_in_gate_stop_before_series_and_leave_lock(env, monkeypatch):
    with monkeypatch.context() as m:  # предикат снят: отказ по строке ≥ 2026-03-02, ряд не записан, замок оставлен
        m.setattr(read, "predicate", lambda b, s: None)
        with pytest.raises(read.Refusal):
            gate.main(env)
    assert env.lock.exists() and not env.full_series.exists() and not env.result_csv.exists()
    env.lock.unlink()
    with monkeypatch.context() as m:  # снята и страховка чтения: срабатывает последняя проверка ряда full
        m.setattr(read, "predicate", lambda b, s: None)
        m.setattr(read, "check_dates", lambda *a, **k: None)
        with pytest.raises(SystemExit):
            gate.main(env)
    assert env.lock.exists() and not env.full_series.exists()


# ---- ворота end-to-end, check --------------------------------------------------------------------------------------------------------------
def test_end_to_end_known_answer_by_year_seeds_changed_rows_and_check_reads_only(env, capsys):
    assert gate.main(env) == 0
    out = capsys.readouterr().out
    S, r = pd.read_parquet(env.full_series), pd.read_csv(env.result_csv, dtype=str).iloc[0]
    assert S["date"].max() < BAD_FROM and r["candidate"] == spec.NAME and r["code_sha256"] == closure.code_sha() and "ПРОЙДЕНЫ" in out
    mc, mb = own_m17(S, "G"), own_m17(S, "F")
    assert float(r["m17_full"]) == pytest.approx(mc, rel=1e-12) and float(r["base_m17_full"]) == pytest.approx(mb, rel=1e-12)
    assert float(r["effect_pct"]) == pytest.approx(100 * (1 - mc / mb), rel=1e-9) and (r["status"] == "пройдены") == (mc <= mb) and mc < mb
    by_year, by_seed, ch = json.loads(r["by_year"]), json.loads(r["by_seed"]), json.loads(r["changed"])
    for y in range(2017, 2026):
        assert by_year[str(y)]["cand"] == pytest.approx(own_m17(S, "G", [y]), rel=1e-12) and by_year[str(y)]["rows"] == int((S["date"].dt.year == y).sum())
    m = S["date"].dt.year.between(2017, 2025).to_numpy()
    for s in SEEDS:
        assert ch[str(s)]["changed"] == int(((S[f"G_s{s}"] != S[f"F_s{s}"]).to_numpy() & m).sum()) > 0 and ch[str(s)]["rows"] == int(m.sum())
        assert by_seed[str(s)]["cand"] == pytest.approx(own_m17(S.assign(G_s42=S[f"G_s{s}"], G_s43=S[f"G_s{s}"], G_s44=S[f"G_s{s}"]), "G"), rel=1e-12)
    assert int(r["n_rows"]) == int(m.sum())
    before = tree(env.data_dir.parent)
    assert check.main(env) == 0 and tree(env.data_dir.parent) == before  # --check ничего не пишет
    assert gate.main(env) == 3  # повтор — только --check
    assert "check: OK" in capsys.readouterr().out


def test_status_rule_version_not_worse_than_base_equality_passes_and_worse_fails(full_S):
    assert results.summarize(full_S.assign(**{f"G_s{s}": full_S[f"F_s{s}"] for s in SEEDS}))["status"] == "пройдены"  # равенство — пройдены
    assert results.summarize(full_S.assign(**{f"G_s{s}": full_S[f"F_s{s}"] * 1.5 for s in SEEDS}))["status"] == "не пройдены"
    assert results.summarize(full_S)["status"] == "пройдены"


def test_check_catches_substituted_number_table_series_and_code_change(env, monkeypatch):
    gate.main(env)
    good = env.result_csv.read_text(encoding="utf-8")
    env.result_csv.write_text(good.replace(good.split("\n")[1].split(",")[3], "0.5"), encoding="utf-8")
    assert check.main(env) == 1  # подменён М17 full
    env.result_csv.write_text(good, encoding="utf-8")
    md = env.result_md.read_text(encoding="utf-8")
    env.result_md.write_text(md.replace("ПРОЙДЕНЫ", "НЕ ПРОЙДЕНЫ"), encoding="utf-8")
    assert check.main(env) == 1  # подменён статус в md
    env.result_md.write_text(md, encoding="utf-8")
    assert check.main(env) == 0
    with monkeypatch.context() as m:
        m.setattr(closure, "code_sha", lambda: "0" * 64)
        assert check.main(env) == 1  # код менялся после ворот
    S = pd.read_parquet(env.full_series)
    S.loc[S.index[500], "G_s43"] *= 1.01
    S.to_parquet(env.full_series, index=False)
    assert check.main(env) == 1  # подменён ряд


def test_base_mismatch_stops_before_version_is_computed_and_leaves_lock(env, monkeypatch):
    monkeypatch.setattr(spec, "BASE_M17_FULL", spec.BASE_M17_FULL + 1e-3)
    monkeypatch.setattr(dev, "staged", lambda *a, **k: pytest.fail("версия считалась до сверки базы"))
    with pytest.raises(SystemExit, match="база GF175"):
        gate.main(env)
    assert env.lock.exists() and not env.full_series.exists() and not env.result_csv.exists()


def _tamper_dev_series(env, rehash: bool):
    S = pd.read_parquet(env.dev_series)
    S.loc[S.index[300], "G_s44"] *= 1.0000001
    S.to_parquet(env.dev_series, index=False)
    if rehash:  # подмена вместе с отметкой (чтобы дойти до сверки dev-части)
        m = json.loads(env.marker.read_text())
        env.marker.write_text(json.dumps(m | {"dev_series_sha256": hashlib.sha256(env.dev_series.read_bytes()).hexdigest()}))


def test_refusal_dev_series_changed_after_devequal_and_missing_input(env, monkeypatch, capsys):
    assert check.main(env) == 0 and "check(dev): OK" in capsys.readouterr().out  # до ворот --check проверяет dev-артефакты
    _tamper_dev_series(env, rehash=False)
    assert check.main(env) == 1
    capsys.readouterr()
    no_reads(monkeypatch)
    assert gate.main(env) == 3 and "изменён после dev-equal" in capsys.readouterr().out and not env.lock.exists()
    assert gate.main(dataclasses.replace(env, root=env.root.parent / "nowhere")) == 3 and "нет входа" in capsys.readouterr().out and not env.lock.exists()


def test_dev_part_not_equal_to_dev_series_stops_and_leaves_lock(env):
    _tamper_dev_series(env, rehash=True)
    with pytest.raises(SystemExit, match="dev-часть"):
        gate.main(env)
    assert env.lock.exists() and not env.full_series.exists() and not env.result_csv.exists()


# ---- dev-equal -----------------------------------------------------------------------------------------------------------------------------
def test_devequal_writes_marker_with_sha_and_catches_substituted_reference(world, synth, known, tmp_path, monkeypatch, capsys):
    p = dataclasses.replace(world, data_dir=tmp_path / "h5a")
    assert devequal.main(p, lambda _p: synth) == 0
    capsys.readouterr()
    m = json.loads(p.marker.read_text())
    assert m["status"] == "OK" and m["code_sha256"] == closure.code_sha() and m["max_abs_dlnF"] <= 1e-12 and p.dev_series.exists()  # эталон — перебор циклами: совпадение до ошибки округления
    bad = dict(synth, dev=[synth["dev"][0], synth["dev"][1], synth["dev"][2].assign(G=lambda d: d["G"].where(d.index != 700, d["G"] * (1 + 1e-9)))])
    q = dataclasses.replace(world, data_dir=tmp_path / "h5b")
    assert devequal.main(q, lambda _p: bad) == 1 and not q.marker.exists()  # подмена одной строки на 1e-9 ловится
    assert "max |Δ ln F|" in capsys.readouterr().out
    with monkeypatch.context() as mm:  # мутант: допуск ослаблен — подмена не поймана
        mm.setattr(spec, "DEV_TOL", 1e-6)
        assert devequal.main(q, lambda _p: bad) == 0, "MUTANT-CAUGHT: ослабленный допуск"
    r = dataclasses.replace(world, data_dir=tmp_path / "h5c")
    with monkeypatch.context() as mm:
        mm.setattr(spec, "REF_T19", spec.REF_T19 + 1e-3)
        assert devequal.main(r, lambda _p: synth) == 1 and not r.marker.exists()  # тест 2019 ≠ известному ответу
    s = dataclasses.replace(world, data_dir=tmp_path / "h5d")
    assert devequal.main(s, lambda _p: dict(synth, dev=[x.iloc[:-1] for x in synth["dev"]])) == 1  # ключи различаются


def test_devequal_catches_substituted_package_series(world, synth, known, tmp_path, monkeypatch):
    real = layer.slice_stage

    def bent(fr, grid=layer.GRID, frozen=False):  # мутант слоя: одна строка сдвинута
        G, w, n = real(fr, grid, frozen)
        return G * np.where(np.arange(len(G)) == 3, 1.000001, 1.0), w, n

    monkeypatch.setattr(layer, "slice_stage", bent)
    p = dataclasses.replace(world, data_dir=tmp_path / "h5a")
    assert devequal.main(p, lambda _p: synth) == 1 and not p.marker.exists(), "MUTANT-CAUGHT"


# ---- sha, CLI ------------------------------------------------------------------------------------------------------------------------------
def _flip(monkeypatch, suffix: str):
    real = pathlib.Path.read_bytes
    monkeypatch.setattr(pathlib.Path, "read_bytes", lambda self: real(self) + (b"#" if self.as_posix().endswith(suffix) else b""))


def test_closure_sha_is_stable_and_changes_with_closure_files_only(monkeypatch):
    sha = closure.code_sha()
    assert sha == closure.code_sha() and len(sha) == 64
    names = set(closure.files())
    assert {"models_v2/gl3v/lgbm_h5a/layer.py", "models_v2/gl3v/lgbm_h22a/layers.py", "models_v2/gl3v/common/m17.py", "models_v2/gl3v/lgbm_t19/calib.py"} <= names
    assert not any("tests/" in n or "docs/" in n for n in names)  # тесты и код диагностики — вне замыкания
    for suf in ("lgbm_h5a/layer.py", "lgbm_h22a/layers.py", "common/m17.py"):
        with monkeypatch.context() as m:
            _flip(m, suf)
            assert closure.code_sha() != sha, f"MUTANT-CAUGHT: {suf}"
    with monkeypatch.context() as m:
        _flip(m, "gipotezy_h5_r2/diag/r2lib.py")
        _flip(m, "tests/test_gl3v_lgbm_h5a.py")
        assert closure.code_sha() == sha


def test_cli_refusals_and_sha(capsys, tmp_path, monkeypatch):
    assert cli.main(["--bogus"]) == 2 and cli.main(["--gate", "--cand", "H1-5.OBA", "--data-root", "x"]) == 2 and cli.main(["--gate", "--cand", spec.NAME]) == 2
    assert cli.main(["--gate", "--dev-equal", "--cand", spec.NAME, "--data-root", "x"]) == 2 and cli.main(["--check"]) == 2
    capsys.readouterr()
    assert cli.main(["--sha"]) == 0 and closure.code_sha() in capsys.readouterr().out
    p = spec.Paths(vorota_csv=tmp_path / "none.csv", doc_dir=tmp_path / "d", data_dir=tmp_path / "h")
    no_reads(monkeypatch)
    assert cli.main(["--gate", "--cand", spec.NAME, "--data-root", str(tmp_path)], paths=p) == 3 and not (tmp_path / "h").exists()
