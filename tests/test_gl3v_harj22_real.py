"""harj22 на реальном ряду N1 (чтение): Ц0, выходы равны независимому пересчёту из ряда, `--check` не пишет, изоляция от обучения, границы из карточки."""
from __future__ import annotations

import ast
import csv
import hashlib
import shutil

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.harj22 import __main__ as cli, build, params, render, spec, src

GOAL_FULL = 0.8953304076912313  # карточка §0
OUT_NAMES = ["USTOYCHIVOST.md", "H22_BOOT.csv", "H22_TICKERS.csv", "H22_YEARS.csv", "H22_TOTALS.csv", "H22_WINDOWS.csv"]


@pytest.fixture(scope="module")
def D():
    return src.load()


def _snap(d):
    return {p.name: (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(d.iterdir())}


def test_c0_sha_m17_rows_years(D):
    assert abs(D["m17_full"] - GOAL_FULL) <= 1e-12 * GOAL_FULL
    assert len(D["full"]) == 39488 and D["full"]["ticker"].nunique() == 17
    assert sorted(D["full"]["year"].unique()) == list(range(2017, 2026))
    assert D["full"]["date"].max() < pd.Timestamp("2026-01-01") and D["full"]["year"].min() == 2017  # м3: ни 2016, ни 2026


def test_mutation_other_series_or_number_stops(monkeypatch):  # м6
    real = src.version
    monkeypatch.setattr(src, "version", lambda m: {**real(m), "m17_full_cal": 0.8921065169923})  # число J1b
    with pytest.raises(src.Stop):
        src.load()
    monkeypatch.setattr(src, "version", real)
    monkeypatch.setattr(src, "sha256", lambda p: "0" * 64)
    with pytest.raises(src.Stop):
        src.load()


def _independent(path):
    """Независимый пересчёт из сырого parquet без `common`: QLIKE = r − ln r − 1, rv > 0, средние руками."""
    d = pd.read_parquet(path, columns=["date", "ticker", "rv", "f"])
    d = d[d["rv"] > 0]
    r = d["rv"].to_numpy() / d["f"].to_numpy()
    d = d.assign(l=r - np.log(r) - 1.0, y=pd.to_datetime(d["date"]).dt.year)
    return d


def _read(name):
    with open(spec.OUT / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_outputs_equal_independent_recompute_from_series(D):
    d = _independent(next(spec.ROOT / k for k in D["shas"] if k.endswith("_full.parquet")))
    q = d.groupby("ticker")["l"].mean()
    tk = {r["ticker"]: r for r in _read("H22_TICKERS.csv")}
    assert len(tk) == 17 and all(abs(float(tk[t]["q_i"]) - q[t]) < 1e-12 for t in q.index)
    for t in q.index:
        assert abs(float(tk[t]["m17_without"]) - (q.sum() - q[t]) / 16) < 1e-12
    yrs = {r["year"]: r for r in _read("H22_YEARS.csv")}
    for y in range(2017, 2026):
        s = d[d["y"] == y]
        assert abs(float(yrs[str(y)]["pooled_by_year"]) - s["l"].mean()) < 1e-12
        assert abs(float(yrs[str(y)]["m17_by_ticker"]) - s.groupby("ticker")["l"].mean().mean()) < 1e-12
        rest = d[d["y"] != y]
        assert abs(float(yrs[str(y)]["m17_without_year"]) - rest.groupby("ticker")["l"].mean().mean()) < 1e-12
    pooled = d.groupby("y")["l"].mean()
    assert abs(float(yrs["mean_of_nine"]["pooled_by_year"]) - pooled.mean()) < 1e-12
    assert abs(float(yrs["m17_full"]["m17_by_ticker"]) - q.mean()) < 1e-12
    wn = {r["window"]: r for r in _read("H22_WINDOWS.csv")}
    for a, b in spec.WINDOWS5:
        s = d[d["y"].between(a, b)]
        assert abs(float(wn[f"{a}-{b}"]["m17"]) - s.groupby("ticker")["l"].mean().mean()) < 1e-12
    assert abs(float(wn["y2019_series"]["m17"]) - d[d["y"] == 2019].groupby("ticker")["l"].mean().mean()) < 1e-12


def test_boot_outputs_deterministic_and_main_row(D):
    boot = _read("H22_BOOT.csv")
    assert [r["label"] for r in boot][:1] == ["основной"]
    m = boot[0]
    assert (m["block"], m["seed"], m["B"], m["n_invalid"]) == ("44", "2811", "9999", "0")
    again = build.bootm.m17_star(D["full"], 22, spec.B_MAIN, spec.SEED)
    assert abs(float((again <= spec.GOAL).mean()) - float(m["share_le_goal"])) < 1e-15
    assert abs(float(np.percentile(again, 90)) - float(m["p90"])) < 1e-15


def test_check_writes_nothing_and_unknown_flag_refuses(capsys):  # м10
    before = _snap(spec.OUT)
    assert cli.main(["--check"]) == 0
    assert cli.main(["--help"]) == 2 and cli.main(["--chek"]) == 2 and cli.main([]) == 2
    assert _snap(spec.OUT) == before


def test_mutation_substituted_number_or_flipped_word_makes_check_red(tmp_path, monkeypatch):  # м11
    for n in OUT_NAMES:
        shutil.copy(spec.OUT / n, tmp_path / n)
    monkeypatch.setattr(spec, "OUT", tmp_path)
    assert cli.main(["--check"]) == 0
    t = (tmp_path / "USTOYCHIVOST.md").read_text(encoding="utf-8")
    (tmp_path / "USTOYCHIVOST.md").write_text(t.replace("не выполняется при", "выполняется при", 1), encoding="utf-8")
    assert cli.main(["--check"]) == 1
    (tmp_path / "USTOYCHIVOST.md").write_text(t, encoding="utf-8")
    c = (tmp_path / "H22_TICKERS.csv").read_text(encoding="utf-8")
    (tmp_path / "H22_TICKERS.csv").write_text(c.replace("AFLT,0.9", "AFLT,0.8", 1), encoding="utf-8")
    assert cli.main(["--check"]) == 1


def test_first_line_is_derived_from_numbers():
    ok = {"point": 0.85, "boots": [{"p10": 0.8, "p90": 0.88, "share_le": 0.99}], "case": "П1", "loto": pd.Series({"A": 0.85, "B": 0.86}),
          "without_year": pd.Series({2017: 0.86}), "windows": [{"from": 2017, "to": 2024, "m17": 0.87}]}
    assert render.first_line(ok).startswith("Вывод: цель 0,900 выполнена по точке") and "доля бутстрап-реплик с М17* ≤ 0,900 — 99,0 %" in render.first_line(ok)
    assert "выполняется при всех проверках" in render.lost_line(ok)
    bad = {**ok, "loto": pd.Series({"A": 0.85, "B": 0.95}), "case": "П2"}
    s = render.lost_line(bad)
    assert "не выполняется при" in s and "исключении одной бумаги (1 из 2: B)" in s and "бутстрапе" in s
    assert render.first_line({**ok, "point": 0.901}).startswith("Вывод: цель 0,900 не выполнена по точке")


def test_params_known_answer_and_estimates():
    p = params.describe(17)
    assert (p["params"], p["slopes"], p["intercepts"], p["k"]) == (20, 3, 17, 1)
    assert (len(p["anchors_dev"]), p["est_dev"], len(p["anchors_full"]), p["est_full"]) == (5, 100, 9, 180)
    assert (p["d"], p["w"], p["m"], p["jump"], p["calibration"]) == (False, True, True, True, False)


def test_t2019_row_is_read_not_computed():
    t = build.t2019()
    assert t["id"] == "T2019.HARJ.both.F13" and t["n"] == 4284 and abs(t["qlike_m17"] - 0.4235) < 1e-9


def test_no_training_no_registry_no_writes_outside_cli():
    base = spec.ROOT / "models_v2/gl3v/harj22"
    for p in base.glob("*.py"):
        tree = ast.parse(p.read_text(encoding="utf-8"))
        mods = [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)] + [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
        assert not [m for m in mods if any(x in m for x in ("upr8", "engine", ".fit", "wf", "reestr", "run"))], p.name
        if p.name != "__main__.py":
            attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
            assert not attrs & {"write_text", "write_bytes", "to_csv", "to_parquet", "mkdir"}, p.name
            opens = [a.value for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "open" for a in n.args[1:] if isinstance(a, ast.Constant)]
            assert not [m for m in opens if set(str(m)) & set("wax+")], p.name  # `rb` читает; запись только в __main__


def test_bounds_equal_card_text():  # м12, м14, м16
    t = spec.CARD.read_text(encoding="utf-8")
    for s in ("**0,900**", "seed `SEED` = **2811**", "**9999**", "2017–2024, 2018–2025", "2017–2023, 2018–2024, 2019–2025", "= **44** сессии", "2812 и 2813", "`B_NI` = 2000"):
        assert s in t, s
    assert (spec.GOAL, spec.SEED, spec.B_MAIN, spec.B_NI, spec.BLOCK_MAIN, spec.SEEDS) == (0.9, 2811, 9999, 2000, 44, (2811, 2812, 2813))
    assert spec.WINDOWS5 == ((2017, 2024), (2018, 2025), (2017, 2023), (2018, 2024), (2019, 2025))
    assert src.sha256(spec.CARD) in (spec.OUT / "USTOYCHIVOST.md").read_text(encoding="utf-8")
