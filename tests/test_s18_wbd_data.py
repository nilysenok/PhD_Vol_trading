"""W15-BD, тестировщик: `wbd_data` — канал K2/K3, образец обмена, состояния Ê, маска, чтение входов (отказы на tmp-файлах), независимая сверка реальных входов (read-only), статистика, CLI (№ 187).
Мутанты — копии модуля в tmp_path. Реальная RV не считается и не используется (колонка rv архивов K2/K3 и W9 не читается; в кадре — NaN)."""
from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import s18_wbd_helpers as H
from models_v2.s18 import wbd_data as BD
from models_v2.s18 import wf_data as WFD

guard = H.guard
CAUGHT = H.CAUGHT + (ValueError, np.linalg.LinAlgError, IndexError, KeyError)
EPS = 1e-15


def frame_of(B):
    return H.frame() if B is BD else B.load()


# ---------------------------------------------------------------- канал, обмен, состояния
def c_channel(B, mp, tmp):
    K2, K3 = np.array([4.0, 1.0, 2.25]), np.array([1.0, 1.0, 1.0])
    b, d = B.channel(K2, K3)
    assert np.allclose(b, [2.0, 1.0, 1.5], rtol=1e-14, atol=0) and np.allclose(d, [np.log(2.0), 0.0, np.log(1.5)], rtol=1e-14, atol=1e-16), "B = √(K2·K3), d = ½·ln(K2/K3) — известный ответ"
    bs, ds = B.channel(K3, K2)
    assert bs.tobytes() == b.tobytes() and float(np.max(np.abs(ds + d))) <= EPS, "обмен имён меняет B или |d|"
    H.expect_refuse(lambda: B.channel(np.array([-1.0, 2.0]), np.array([1.0, 2.0])), "K2 < 0")
    H.expect_refuse(lambda: B.channel(np.array([2.0, 2.0]), np.array([np.nan, 1.0])), "K3 = NaN")


def c_flip(B, mp, tmp):
    D = {"d": np.array(["2019-01-15", "2019-02-15", "2018-12-31", "2019-03-01", "2020-01-02", "2020-02-03"], "datetime64[ns]")}
    got = B.flip_months(D)
    assert got.tolist() == [-1.0, 1.0, 1.0, -1.0, -1.0, 1.0] == H.my_flip(D["d"]).tolist(), "σ = −1 при нечётном 12·год + месяц: %s" % got.tolist()
    sg = B.flip_months(H.frame())
    share = float(np.mean(sg < 0))
    assert set(np.unique(sg)) == {-1.0, 1.0} and 0.4 <= share <= 0.6, "обмен не около половины дат: %.3f" % share


def c_states(B, mp, tmp):
    rng = np.random.default_rng(H.SEED_NULL + 10)
    n = 40
    c, Z = rng.normal(0, 0.03, n), rng.normal(0, 1, (n, 3))
    D = {"Z": {"main": Z}}
    S = B.states(D, c)
    assert S.shape == (n, 5) and np.isnan(S[:5, :2]).all() and np.isfinite(S[5:]).all(), "форма / ранние строки"
    assert np.allclose(S[5:, 0], c[4:-1], rtol=0, atol=0) and np.allclose(S[5:, 2:], Z[5:], rtol=0, atol=0), "лаг 1 и z"
    for i in (5, 17, 39):
        assert abs(S[i, 1] - c[i - 5:i].mean()) <= 1e-15, "среднее c_{i−5}…c_{i−1} в строке %d" % i
    k = 20
    c2 = c.copy()
    c2[k:] += rng.normal(0, 1, n - k)
    S2 = B.states(D, c2)
    assert S2[: k + 1].tobytes() == S[: k + 1].tobytes() and not np.array_equal(S2[k + 1, 0], S[k + 1, 0]), "состояние строки i зависит от c_{j ≥ i} (будущее) или не зависит от c_{i−1}"


def c_mask(B, mp, tmp):
    D = frame_of(B)
    m, w = D["mask_bd"], np.asarray(D["masks"]["main"], bool)
    d = pd.DatetimeIndex(D["d"])
    assert m[:5].all() and int(m.sum()) == 6 and np.array_equal(m[5:], w[5:]) and w[:5].sum() == 0, "маска BD: 6 строк = маска W9 ∪ первые 5"
    assert [str(x.date()) for x in d[np.flatnonzero(m)]][-1] == "2022-04-29" and len(d) == WFD.N_D, "2022-04-29 в маске, 2198 дат"
    assert not m[d == pd.Timestamp("2022-02-24")].any(), "24.02.2022 удалён / замаскирован (должен остаться)"


def c_frame_inputs(B, mp, tmp):
    """Независимое чтение входов из parquet (pandas) и побитная сверка кадра: K2, K3 из архива (№ 168), W9 = выпущенный, d = ½ ln(K2/K3), rv кадра NaN."""
    D = frame_of(B)
    ka = pd.read_parquet(H.ROOT / "data/fwd/models/k23.parquet", columns=["date", "t_plus", "sigma2_k2", "sigma2_k3"])
    kn = pd.read_parquet(H.ROOT / "data/fwd/models/new/k23.parquet", columns=["date", "t_plus", "sigma2_k2", "sigma2_k3"])
    ka = ka[pd.to_datetime(ka["t_plus"]) <= pd.Timestamp("2026-02-27")]
    k = pd.concat([ka, kn]).assign(date=lambda f: pd.to_datetime(f["date"])).set_index("date")
    ix = pd.DatetimeIndex(D["d"])
    assert D["K2"].tobytes() == k.loc[ix, "sigma2_k2"].to_numpy(float).tobytes() and D["K3"].tobytes() == k.loc[ix, "sigma2_k3"].to_numpy(float).tobytes(), "K2 / K3 кадра ≠ архиву (не пересчитаны, колонки не перепутаны)"
    w9 = pd.read_parquet(H.ROOT / "data/regen/harj_struct/W9/X/W9-U1n.parquet", columns=["d", "t_plus", "F"])
    assert D["F0"].tobytes() == w9["F"].to_numpy(float).tobytes() and np.array_equal(pd.DatetimeIndex(w9["d"]).to_numpy("datetime64[ns]"), D["d"]), "F⁰ ≠ выпущенному W9-U1n"
    assert D["c"].tobytes() == (0.5 * np.log(D["K2"] / D["K3"])).tobytes() and D["B"].tobytes() == np.sqrt(D["K2"] * D["K3"]).tobytes(), "c ≠ ½·ln(K2/K3) или B ≠ √(K2·K3)"
    assert np.array_equal(pd.to_datetime(k.loc[ix, "t_plus"]).to_numpy("datetime64[ns]"), D["tp"]), "t⁺ K2/K3 ≠ rck"


def _w9_files(mp, B, tmp, bad=None):
    d = np.array(["2019-01-02", "2019-01-03", "2019-01-04", "2019-01-09", "2019-01-10"], "datetime64[ns]")
    tp = np.r_[d[1:], np.datetime64("2019-01-11", "ns")]
    D = {"d": d, "tp": tp}
    F = np.array([1.0, 2.0, 3.0, 2.5, 1.5])
    dd = d.copy()
    if bad == "dates":
        dd[2] = np.datetime64("2019-01-05", "ns")
    if bad == "neg":
        F[3] = -1.0
    if bad == "nan":
        F[1] = np.nan
    p = tmp / "w9.parquet"
    pd.DataFrame({"d": dd, "t_plus": tp, "F": F}).to_parquet(p)
    mp.setattr(B, "W9_PATH", p)
    mp.setattr(B, "W9_SHA", WFD.sha_file(p) if bad != "sha" else "0" * 64)
    return D, F


def c_w9(B, mp, tmp):
    D, F = _w9_files(mp, B, tmp)
    assert B.load_w9(D).tolist() == F.tolist(), "честный W9 не читается"
    for bad in ("sha", "dates", "neg", "nan"):
        D, _ = _w9_files(mp, B, tmp, bad)
        H.expect_refuse(lambda: B.load_w9(D), "W9: " + bad)


def _k23_files(mp, B, tmp, bad=None):
    d = np.array(["2019-01-02", "2019-01-03", "2019-01-04", "2019-01-09", "2019-01-10"], "datetime64[ns]")
    tp = np.r_[d[1:], np.datetime64("2019-01-11", "ns")]
    k2, k3 = np.array([4.0, 2.0, 3.0, 1.0, 5.0]), np.array([1.0, 2.0, 4.0, 1.5, 5.0])
    late = np.datetime64("2026-06-01", "ns")
    ar = pd.DataFrame({"date": d[:4], "t_plus": np.r_[tp[:3], late], "sigma2_k2": k2[:4], "sigma2_k3": k3[:4]})       # строка d4 в архиве с t⁺ > 2026-02-27 — берётся из продолжения
    nw = pd.DataFrame({"date": d[3:], "t_plus": tp[3:], "sigma2_k2": k2[3:], "sigma2_k3": k3[3:]})
    if bad == "dup":
        nw = pd.concat([nw, ar.iloc[[2]].assign(t_plus=tp[2])])
    if bad == "gap":
        nw = nw.iloc[:1]
    if bad == "tplus":
        nw.loc[nw.index[0], "t_plus"] = tp[3] + np.timedelta64(1, "D")
    if bad == "neg":
        nw.loc[nw.index[1], "sigma2_k3"] = -1.0
    ar.to_parquet(tmp / "a.parquet")
    nw.to_parquet(tmp / "n.parquet")
    sa, sn = WFD.sha_file(tmp / "a.parquet"), WFD.sha_file(tmp / "n.parquet") if bad != "sha" else "0" * 64
    mp.setattr(B, "K23", {"a": (tmp / "a.parquet", sa), "n": (tmp / "n.parquet", sn)})
    return {"d": d, "tp": tp}, k2, k3


def c_k23(B, mp, tmp):
    D, k2, k3 = _k23_files(mp, B, tmp)
    g2, g3 = B.load_k23(D)
    assert g2.tolist() == k2.tolist() and g3.tolist() == k3.tolist(), "K2 / K3: известный ответ (архив + продолжение, дубль d4 берётся из продолжения)"
    for bad in ("sha", "dup", "gap", "tplus", "neg"):
        D, _, _ = _k23_files(mp, B, tmp, bad)
        H.expect_refuse(lambda: B.load_k23(D), "k23: " + bad)


def c_stats(B, mp, tmp):
    c = np.array([0.10, -0.20, 0.06, 0.02, -0.04, 0.0])
    tp = np.array(["2019-03-01", "2019-03-04", "2019-03-05", "2020-03-01", "2020-03-02", "2020-03-03"], "datetime64[ns]")
    s = B.stats({"c": c, "tp": tp})
    r = s[s["period"] == "все"].iloc[0]
    assert r["n"] == 6 and abs(r["mean_d"] - c.mean()) < 1e-15 and abs(r["sd_d"] - c.std(ddof=1)) < 1e-15, "mean / sd (ddof = 1, Д7)"
    assert abs(r["share_k2_gt_k3"] - 3 / 6) < 1e-15 and abs(r["share_gt_005"] - 3 / 6) < 1e-15 and abs(r["share_gt_010"] - 1 / 6) < 1e-15, "доли"
    assert abs(r["med_ratio_dev_pct"] - 100 * np.median(np.abs(np.exp(2 * c) - 1))) < 1e-12 and list(s["period"]) == ["2019", "2020", "все"], "медиана отклонения отношения, периоды по t⁺"


HONEST = [c_channel, c_flip, c_states, c_mask, c_frame_inputs, c_w9, c_k23, c_stats]
MUT = {
    "TB-m01_d_bez_poloviny": ([("d = np.sqrt(K2 * K3), 0.5 * np.log(K2 / K3)", "d = np.sqrt(K2 * K3), np.log(K2 / K3)")], c_channel),
    "TB-m02_B_arifmeticheskoe": ([("np.sqrt(K2 * K3), 0.5", "0.5 * (K2 + K3), 0.5")], c_channel),
    "TB-m03_dopusk_toschdestva_1": ([("np.allclose(B * np.exp(d), K2, rtol=TOL_ID, atol=0) and np.allclose(B * np.exp(-d), K3, rtol=TOL_ID, atol=0)", "True")], c_channel),
    "TB-m04_obmen_vezde": ([("return np.where((12 * di.year + di.month) % 2 == 1, -1.0, 1.0)", "return -np.ones(len(di))")], c_flip),
    "TB-m05_obmen_nigde": ([("return np.where((12 * di.year + di.month) % 2 == 1, -1.0, 1.0)", "return np.ones(len(di))")], c_flip),
    "TB-m06_obmen_po_chetnosti_goda": ([("(12 * di.year + di.month) % 2 == 1", "di.year % 2 == 1")], c_flip),
    "TB-m07_lag_nulevoj": ([("S[1:, 0] = c[:-1]", "S[:, 0] = c")], c_states),
    "TB-m08_srednee_s_tekushchim": ([("S[NLAG:, 1] = (cs[i] - cs[i - NLAG]) / NLAG", "S[NLAG:, 1] = (cs[i + 1] - cs[i + 1 - NLAG]) / NLAG")], c_states),
    "TB-m09_z_dnya_d_plus_1": ([('S[:, 2:] = D["Z"]["main"]', 'S[:, 2:] = np.vstack([D["Z"]["main"][1:], D["Z"]["main"][-1:]])')], c_states),
    "TB-m10_lag_budushchego_c": ([("S[1:, 0] = c[:-1]", "S[:-1, 0] = c[1:]")], c_states),
    "TB-m11_maska_bez_pervyh_5": ([("mb[:NLAG] = True", "mb[:NLAG - 1] = True")], c_mask),
    "TB-m12_maska_bez_W9": ([('mb = D["masks"]["main"].copy()', 'mb = np.zeros(len(D["d"]), bool)')], c_mask),
    "TB-m13_K2_K3_perepyutany": ([('K2, K3 = m["sigma2_k2"].to_numpy(float), m["sigma2_k3"].to_numpy(float)', 'K3, K2 = m["sigma2_k2"].to_numpy(float), m["sigma2_k3"].to_numpy(float)')], c_frame_inputs),
    "TB-m14_K2_pereschitan": ([('K2, K3 = m["sigma2_k2"].to_numpy(float), m["sigma2_k3"].to_numpy(float)', 'K2, K3 = m["sigma2_k2"].to_numpy(float) * 1.0000001, m["sigma2_k3"].to_numpy(float)')], c_frame_inputs),
    "TB-m15_W9_ne_vypushchennyj": ([('F = w["F"].to_numpy(float)', 'F = w["F"].to_numpy(float) * 1.0000001')], c_frame_inputs),
    "TB-m16_arhiv_bez_obrezki_t_plus": ([('parts.append(f[f["t_plus"] <= ARCH_END] if k == "a" else f)', "parts.append(f)")], c_k23),
    "TB-m17_sha_k23_ne_proveryaetsya": ([('if check and WFD.sha_file(p) != sha:', "if False:")], c_k23),
    "TB-m18_t_plus_ne_proveryaetsya": ([("or not np.array_equal(m[\"t_plus\"].to_numpy(\"datetime64[ns]\"), D[\"tp\"])", "")], c_k23),
    "TB-m19_K_polozhitelnost_snyata": ([("(K2 > 0).all() and (K3 > 0).all()", "True")], c_k23),
    "TB-m20_sha_W9_ne_proveryaetsya": ([("if check and WFD.sha_file(W9_PATH) != W9_SHA:", "if False:")], c_w9),
    "TB-m21_daty_W9_ne_proveryayutsya": ([("if not _same_pairs(w, D):", "if False:")], c_w9),
    "TB-m22_F_W9_polozhitelnost_snyata": ([("if not (np.isfinite(F).all() and (F > 0).all()):", "if False:")], c_w9),
    "TB-m23_sd_ddof0": ([("sd_d=s.std(ddof=1)", "sd_d=s.std(ddof=0)")], c_stats),
    "TB-m24_dolya_K2_menshe_K3": ([("share_k2_gt_k3=np.mean(s > 0)", "share_k2_gt_k3=np.mean(s < 0)")], c_stats),
    "TB-m25_god_ne_po_t_plus": ([('pd.DatetimeIndex(D["tp"]).year', '(pd.DatetimeIndex(D["tp"]) - pd.Timedelta(days=70)).year')], c_stats),
}


@pytest.mark.parametrize("c", HONEST, ids=lambda f: f.__name__)
def test_honest_data(tmp_path, monkeypatch, c):
    c(BD, monkeypatch, tmp_path)


def test_control_copy_clean(tmp_path, monkeypatch):
    B = H.mutant(tmp_path, "wbd_data", [], "ctl")
    for c in HONEST:
        (tmp_path / c.__name__).mkdir()
        with monkeypatch.context() as mp:
            c(B, mp, tmp_path / c.__name__)


@pytest.mark.parametrize("k", list(MUT), ids=list(MUT))
def test_data_mutant_caught(tmp_path, monkeypatch, k):
    pairs, check = MUT[k]
    B = H.mutant(tmp_path, "wbd_data", pairs)
    with pytest.raises(CAUGHT):
        check(B, monkeypatch, tmp_path)


# ---------------------------------------------------------------- CLI: без `if __name__ == "__main__"` — молчаливый rc 0 (№ 187)
def _cli(path, *args):
    return subprocess.run([sys.executable, "-W", "ignore", str(path)] + list(args), capture_output=True, text=True, cwd=H.ROOT, env=dict(os.environ, PYTHONPATH=str(H.ROOT)), timeout=300)


def _cli_ok(path):
    r = _cli(path, "--bogus")
    assert r.returncode == 2 and "W15-BD" in (r.stdout + r.stderr), "CLI %s: rc %d, без объявления" % (os.path.basename(path), r.returncode)


@pytest.mark.parametrize("mod", ["wbd_data", "wbd_walk", "wbd_chk", "wbd_pre", "wbd_syn"])
def test_cli_main_guard_honest_and_mutant(tmp_path, mod):
    _cli_ok(H.S18 / (mod + ".py"))
    W = H.mutant(tmp_path, mod, [('if __name__ == "__main__":', "if False:")])
    with pytest.raises(AssertionError):
        _cli_ok(W.__file_copy__)


def test_guard_detects_change(tmp_path):
    f = tmp_path / "x.json"
    f.write_text("1")
    a = H.guard_snapshot([f, tmp_path / "нет"])
    f.write_text("2")
    assert a != H.guard_snapshot([f, tmp_path / "нет"]), "сторож слеп к изменению файла"
    (tmp_path / "нет").mkdir()
    assert H.guard_snapshot([f, tmp_path / "нет"]) != a, "сторож слеп к появлению каталога"
