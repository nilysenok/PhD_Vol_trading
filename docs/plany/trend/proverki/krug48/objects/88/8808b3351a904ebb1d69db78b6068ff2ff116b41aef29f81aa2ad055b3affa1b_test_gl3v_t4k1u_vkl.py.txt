"""П4-K1U: таблица включения сигнала h1 (`vkl.py`, K1S_VKL_H1): сравнение без сигнала не берёт слой, Холм m = 3, сверка с R11, `--check` только читает.
Мутант: «сравнение без сигнала берёт ряд с сигналом»."""
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import stats
from models_v2.gl3v.t4k1u import calc as C, data as D, vkl as V


def _synth_d(seed=3, n_days=60):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-03-01", periods=n_days)
    key = pd.DataFrame([(d, t) for t in range(17) for d in dates], columns=["date", "ticker"])
    key["tp"] = key["date"] + pd.offsets.BDay(1)
    key["y"] = np.exp(rng.normal(-8, 0.3, len(key)))
    base = key["y"].to_numpy() * np.exp(rng.normal(0, 0.2, len(key)))
    key["lb0"] = np.log(base)
    g2 = np.zeros(len(key))
    ev = rng.choice(len(key), 30, replace=False)
    g2[ev] = np.exp(rng.normal(-7, 0.3, 30))
    models = {m: [key["y"].to_numpy() * np.exp(rng.normal(0, 0.4, len(key)))] for m in ("HARJ", "XGB", "LGBM")}
    return dict(key=key, g2=g2, lb0=key["lb0"].to_numpy(), models=models, n_events=30, n_rows=30)


def test_no_signal_table_has_no_layer_known_answer():
    d = _synth_d()
    y = d["key"]["y"].to_numpy(float)
    L = V.table(d, "HARJ", False, "full")
    assert np.allclose(L["a"], (y / np.exp(d["lb0"])) - np.log(y / np.exp(d["lb0"])) - 1.0)
    f = d["models"]["HARJ"][0]
    assert np.allclose(L["b"], y / f - np.log(y / f) - 1.0)
    Ls = V.table(d, "HARJ", True, "full")
    assert not np.allclose(Ls["a"], L["a"]) and not np.allclose(Ls["b"], L["b"])      # слой на обеих сторонах меняет обе потери


def test_mutation_no_signal_takes_series_with_signal_is_caught(monkeypatch):
    d = _synth_d()
    honest = V.table(d, "XGB", False, "full")
    monkeypatch.setattr(V, "add_of", lambda d_, signal: d_["g2"])                    # мутант: слой подмешан всегда
    mutant = V.table(d, "XGB", False, "full")
    assert not np.allclose(honest["a"], mutant["a"])
    assert np.allclose(mutant["a"], V.table(d, "XGB", True, "full")["a"])             # мутант неотличим от «с сигналом»


def test_mutation_no_signal_caught_by_reconcile_with_r11(monkeypatch):
    O_ok = V.compute()
    assert V.reconcile(O_ok) == []                                                     # честный путь: без сигнала == R11
    monkeypatch.setattr(V, "add_of", lambda d_, signal: d_["g2"])
    assert V.reconcile(V.compute()) != []                                              # мутант не совпал с R11


def test_window_oos_keeps_only_target_after_2021():
    d = _synth_d(n_days=1100)
    Lf, Lo = V.table(d, "HARJ", False, "full"), V.table(d, "HARJ", False, "2022–2025")
    tp = pd.to_datetime(d["key"]["tp"])
    assert len(Lo) == int((tp >= V.OOS_FROM).sum()) < len(Lf)
    assert pd.to_datetime(Lo["date"]).min() >= pd.Timestamp("2021-12-01")
    with pytest.raises(ValueError):
        V.table(d, "HARJ", False, "dev")


def test_holm3_known_answer_and_wrong_family_size_refused():
    ps = [0.001, 0.02, 0.2]
    assert V.holm3(ps) == pytest.approx(stats.holm(ps, 3))
    assert V.holm3(ps) == pytest.approx([0.003, 0.04, 0.2])
    with pytest.raises(V.Refusal):
        V.holm3(ps + [0.5])                                                            # m = 9 (R11) или иное — отказ


def test_real_rows_family_per_window_and_variant_and_holm_is_m3():
    O = V.compute()
    rows = O["rows"]
    assert len(rows) == 12
    for w in V.WINDOWS:
        for v in V.VARIANTS:
            part = [r for r in rows if r["window"] == w and r["variant"] == v]
            assert [r["model"] for r in part] == ["HAR-J", "XGBoost", "LightGBM"]
            assert [r["p_holm"] for r in part] == pytest.approx(list(stats.holm([r["p_dm"] for r in part], 3)))
    sig = {(r["window"], r["model"]): r for r in rows if r["variant"] == "с сигналом"}
    nos = {(r["window"], r["model"]): r for r in rows if r["variant"] == "без сигнала"}
    assert all(sig[k]["m17_hybrid"] < nos[k]["m17_hybrid"] for k in sig)              # сигнал снижает М17 гибрида


def test_check_is_green_and_reads_only():
    before = [(V.OUT / n).read_bytes() for n in ("K1S_VKL_H1.md", "K1S_VKL_H1.csv")]
    assert V.check() == []
    assert before == [(V.OUT / n).read_bytes() for n in ("K1S_VKL_H1.md", "K1S_VKL_H1.csv")]


def test_check_catches_changed_report(tmp_path):
    for n in ("K1S_VKL_H1.md", "K1S_VKL_H1.csv"):
        (tmp_path / n).write_bytes((V.OUT / n).read_bytes())
    t = (tmp_path / "K1S_VKL_H1.md").read_text(encoding="utf-8")
    (tmp_path / "K1S_VKL_H1.md").write_text(t.replace("| да |", "| нет |", 1), encoding="utf-8")
    assert any("K1S_VKL_H1.md" in b for b in V.check(tmp_path))


def test_write_refuses_overwrite_with_other_content(tmp_path):
    (tmp_path / "K1S_VKL_H1.md").write_text("иное", encoding="utf-8")
    with pytest.raises(V.Refusal):
        V.write(tmp_path)
    assert (tmp_path / "K1S_VKL_H1.md").read_text(encoding="utf-8") == "иное"


def test_unknown_flag_refuses_without_write():
    with pytest.raises(SystemExit):
        V.main(["--help"])
    with pytest.raises(SystemExit):
        V.main(["--check", "--write"])
