"""Р7-FX4, (127): значимость на окне 2022–2025 рядом с full (`stat.r10_znach`): ключи окна (t⁺ ≥ 01.01.2022), М17 / Δ / DM-p на окне, Холм тем же семейством, столбцы отчёта.

Известные ответы — на синтетике (17 бумаг, потери заданы вручную); мутанты: окно 2022 включает 2021; окно по году даты, а не по t⁺; Холм с m = числу строк; подмена M17 full в окне.
Тест на реальных рядах только читает (`compute_oos` при `--write` берёт те же ряды).
"""
from __future__ import annotations

import copy
import csv
import io
import math

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.stat import final_stat as FS
from models_v2.gl3v.stat import r10_oos as O
from models_v2.gl3v.stat import r10_znach as R

TICKERS = [f"T{i:02d}" for i in range(17)]


def synth_pairs() -> pd.DataFrame:
    """Пары h = 1 на торговых днях 2021-12-20 … 2022-03-31 для 17 бумаг: tp — следующий рабочий день. Последний день 2021 (2021-12-31 — пятница) имеет tp = 2022-01-03."""
    days = pd.bdate_range("2021-12-20", "2022-03-31")
    rows = [{"date": d, "ticker": t, "y": 1.0, "tp": days[i + 1]} for i, d in enumerate(days[:-1]) for t in TICKERS]
    return pd.DataFrame(rows)


def synth_L(pairs: pd.DataFrame, a_in=1.0, delta=None) -> pd.DataFrame:
    """Таблица потерь: a — новая, b = a + delta(дата); вне окна 2022 (tp в 2021) потери a = 100 (если попадут в окно — М17 сильно сдвинется)."""
    L = pairs[["date", "ticker"]].copy()
    L["rv"] = 1.0
    L["year"] = L["date"].dt.year
    pre = pairs["tp"] < pd.Timestamp("2022-01-01")
    L["a"] = np.where(pre, 100.0, a_in)
    k = (L["date"].rank(method="dense").astype(int) % 2).to_numpy()  # чередование: D_t = 0,1 / 0,3, среднее 0,2
    L["b"] = L["a"] + (0.1 if delta is None else delta) + 0.2 * k
    return L


def test_oos_keys_by_target_date_not_by_forecast_year():
    p = synth_pairs()
    keys = O.oos_keys(p)
    got = set(keys.get_level_values(0).unique())
    assert pd.Timestamp("2021-12-31") in got and pd.Timestamp("2021-12-30") not in got  # хвост 2021 с t⁺ = 03.01.2022 входит, 30.12 (t⁺ = 31.12.2021) — нет
    assert min(got) == pd.Timestamp("2021-12-31")
    assert len(keys) == len(p[p["tp"] >= pd.Timestamp("2022-01-01")])
    bad = p.copy()
    bad.loc[bad.index[-5:], "y"] = 0.0
    assert len(O.oos_keys(bad)) == len(keys) - 5  # y ≤ 0 не входит


def test_oos_stat_known_answer_m17_delta_and_dm():
    """М17 окна = среднее a по строкам окна (a = 1); b = a + 0,1 + 0,2·k, k чередуется 0/1 по датам; Δ и DM — по независимому D_t."""
    p = synth_pairs()
    L = O.oos_window(synth_L(p), O.oos_keys(p))
    st = O.oos_stat(L, 1)
    assert st["m17_new"] == pytest.approx(1.0)
    D = L.assign(d=L["b"] - L["a"]).groupby("date")["d"].mean()  # у всех бумаг одинаковое число строк, D_t = (b − a)/n по бумагам → суммируем с весом 1/(17·n)
    n = L.groupby("ticker").size().iloc[0]
    D = (D / n)
    from models_v2.gl3v.stat import core

    exp = core.dm_from_d(D.to_numpy(), 1)  # D_t = Σ_i (b − a)/(17 n) по 17 бумагам с одинаковым (b − a) = (b − a)/n
    assert st["m17_base"] == pytest.approx(float((L["b"]).mean()))
    assert st["delta_pct"] == pytest.approx(100.0 * (1.0 - 1.0 / float(L["b"].mean())))
    assert st["T"] == len(D) and st["dm_hln"] == pytest.approx(exp["dm_hln"]) and st["p1"] == pytest.approx(exp["p1"])
    assert 0.0 < st["p1"] < 1e-3  # положительное среднее D при малом шуме — «гибрид лучше»


def test_mutation_window_2022_includes_2021_is_caught(monkeypatch):
    p = synth_pairs()
    L = synth_L(p)
    honest = O.oos_stat(O.oos_window(L, O.oos_keys(p)), 1)["m17_new"]
    assert honest == pytest.approx(1.0)
    monkeypatch.setattr(O, "OOS_FROM", pd.Timestamp("2021-01-01"))  # мутант: окно «2022» начинается в 2021
    mut = O.oos_stat(O.oos_window(L, O.oos_keys(p)), 1)["m17_new"]
    assert mut > 1.5 and mut != pytest.approx(honest)


def test_mutation_window_by_forecast_year_instead_of_target_date_is_caught():
    p = synth_pairs()
    L = synth_L(p)
    honest = O.oos_window(L, O.oos_keys(p))
    by_year = L[L["year"] >= 2022].reset_index(drop=True)  # мутант: окно по году даты прогноза — хвост 2021 (t⁺ ≥ 2022) теряется
    assert len(by_year) < len(honest)
    assert set(honest["date"]) - set(by_year["date"]) == {pd.Timestamp("2021-12-31")}


def test_holm_oos_declared_m_not_row_count_and_known_answer():
    rows = [{"family": "main", "p1": p} for p in (0.04, 0.001, 0.01)] + [{"family": "extended", "p1": 0.5}, {"family": "main"}]
    O.holm_oos(rows)
    m = FS.FAMILIES["main"]
    assert m == 9
    exp = [min(1.0, 7 * 0.04), 9 * 0.001, 8 * 0.01]  # порядок рангов: 0,001 (9), 0,01 (8), 0,04 (7); кумулятивный максимум: 0,009, 0,08, 0,28
    assert [r["p_holm"] for r in rows[:3]] == pytest.approx([0.28, 0.009, 0.08]) and exp == pytest.approx([0.28, 0.009, 0.08])
    assert rows[3]["p_holm"] == pytest.approx(min(1.0, 9 * 0.5)) and "p_holm" not in rows[4]
    mutant = [min(1.0, (3 - i) * p) for i, p in enumerate(sorted((0.04, 0.001, 0.01)))]  # мутант: m = число строк (3)
    assert mutant != pytest.approx(sorted(r["p_holm"] for r in rows[:3]))


def make_inp(oos_rows: list) -> dict:
    """Минимальный вход `text`: три семейства, окна dev и full, три горизонта; подписи и числа — условные."""
    def src(fam_hyps, base_of):
        out = []
        for w in ("dev", "full"):
            for h in ("1", "5", "22"):
                for k, hyp in enumerate(fam_hyps):
                    out.append({"data": "да", "window": w, "h": h, "hyp": hyp, "hybrid": "HG: канал", "base": base_of(hyp, h), "m17_new": "0.4", "m17_base": f"0.{5 + k}", "delta_pct": "5", "dm_hln": "2",
                                "p1": "0.01", "p_holm": "0.02", "p_boot_holm": "0.03", "status": "подтверждена по принятому критерию"})
        return out
    return {"ZH1": {"sha": "a" * 64, "rows": src(["H1.4", "H1.5", "H1.6"], lambda hyp, h: f"{hyp}: точная h{h}")},
            "ZH1R": {"sha": "b" * 64, "rows": src(["H1.4r", "H1.5r", "H1.6r"], lambda hyp, h: f"{hyp}: рекомендованная h{h}")},
            "ZH2": {"sha": "c" * 64, "rows": src(["ext:gjr", "ext:lstm", "ext:gru"], lambda hyp, h: f"{hyp} h{h}")},
            "OOS": {"sha": O.sha_rows(oos_rows), "rows": oos_rows}}


def oos_rows_for(inp_src: dict) -> list:
    fam = {"ZH1": "main", "ZH1R": "recommended", "ZH2": "extended"}
    out = []
    for k, f in fam.items():
        for r in inp_src[k]["rows"]:
            if r["window"] == "full":
                out.append({"family": f, "h": r["h"], "hyp": r["hyp"], "base": r["base"], "hybrid": r["hybrid"], "m17_full_new": float(r["m17_new"]), "data": "да",
                            "m17_new": 0.3, "m17_base": 0.35, "delta_pct": 14.286, "dm_hln": 2.5, "p1": 0.0123, "p_holm": 0.0456, "T": 100, "n_rows": 1700})
    return out


def test_text_has_oos_columns_next_to_full_and_dash_for_dev():
    base = make_inp([])
    oos = oos_rows_for(base)
    inp = make_inp(oos)
    md, cs = R.text(inp, "нет git")
    table = list(csv.reader(io.StringIO(cs)))
    assert table[0][-5:] == R.OOS_COLS and table[0] == R.ALL_COLS and len(R.ALL_COLS) == len(R.COLS) + 5
    full = [r for r in table[1:] if r[0] == "full"]
    dev = [r for r in table[1:] if r[0] == "dev"]
    assert full and dev and all(r[-5:] == ["0,3000", "0,3500", "14,286", "0,0123", "0,0456"] for r in full)
    assert all(r[-5:] == ["—"] * 5 for r in dev)
    assert "2022–2025" in md and "(127)" in md and "не отложенная выборка 2026" in md
    fl = [ln for ln in md.splitlines() if ln.startswith("| full |")]  # и таблица сильнейших, и «Все сравнения»
    assert len(fl) == 3 + len(full) and all(ln.split("|")[-6:-1] == [" 0,3000 ", " 0,3500 ", " 14,286 ", " 0,0123 ", " 0,0456 "] for ln in fl)


def test_consistency_catches_substituted_full_m17_and_base_label():
    base = make_inp([])
    oos = oos_rows_for(base)
    assert O.consistency(base, oos) == []
    bad = copy.deepcopy(oos)
    bad[0]["m17_full_new"] += 1e-3  # мутант: М17 full в расчёте окна не тот, что в источнике (другие версии)
    assert O.consistency(base, bad)
    bad = copy.deepcopy(oos)
    bad[1]["base"] = "другая версия"
    assert O.consistency(base, bad)
    assert O.consistency(base, oos[:-1])  # строка источника без строки окна


def test_real_windows_dev_and_oos_partition_full_keys():
    """Реальные пары h = 1, 5, 22: ключи dev (t⁺ ≤ 31.12.2021) и окна 2022–2025 (t⁺ ≥ 01.01.2022) не пересекаются и вместе дают все пары 2017–2025."""
    from models_v2.gl3v.common import data, m17_extra

    panel = data.load("full")
    for h in (1, 5, 22):
        p = data.pairs(panel, h)
        full = p[(p["y"] > 0) & (p["date"].dt.year.between(2017, 2025))]
        full_keys = set(zip(full["date"], full["ticker"]))
        dev = set(m17_extra.strict_keys(h))
        oos = set(O.oos_keys(p))
        assert not (dev & oos) and (dev | oos) == full_keys, h


def test_write_then_check_roundtrip_in_tmp_root_and_check_catches_edits(tmp_path):
    """`--write` в копии корня (источники FINAL_ZH* и снимок final_FIX.json скопированы) → `--check` зелёный; правка CSV или подмена строки окна в снимке — красный. Боевые файлы не пишутся."""
    import shutil
    import json

    for rel in [*R.SRC.values(), O.FINAL_SNAP]:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(R.ROOT / rel, tmp_path / rel)
    assert R.cmd_write(tmp_path) == 0 and R.cmd_check(tmp_path) == 0
    csv_p = tmp_path / R.OUT_CSV
    assert next(csv.reader(io.StringIO(csv_p.read_text(encoding="utf-8"))))[-5:] == R.OOS_COLS
    good = csv_p.read_text(encoding="utf-8")
    csv_p.write_text(good + "full,1\n", encoding="utf-8")
    assert R.cmd_check(tmp_path) == 1
    csv_p.write_text(good, encoding="utf-8")
    snap_p = tmp_path / R.SNAP
    d = json.loads(snap_p.read_text(encoding="utf-8"))
    d["OOS"]["rows"][0]["p1"] = 0.5  # мутант: число окна 2022–2025 подменено при нетронутом sha
    snap_p.write_text(json.dumps(d, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    assert R.cmd_check(tmp_path) == 1


def test_real_oos_rows_consistent_with_final_sources():
    """Расчёт окна 2022–2025 по снимку `final_FIX.json` сходится с full-строками `FINAL_ZH*` (версии, подписи, М17 full) и годы окна 2022–2025 покрыты у всех сравнений."""
    inp = R.Z.read_live(R.ROOT)
    oos = O.compute_oos(R.ROOT)
    assert O.consistency(inp, oos) == []
    assert len(oos) == 27 and all(r["data"] == "да" for r in oos)
    assert all(0.0 <= r["p1"] <= 1.0 and r["p_holm"] >= r["p1"] - 1e-12 and math.isfinite(r["delta_pct"]) for r in oos)
