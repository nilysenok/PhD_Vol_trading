"""Тесты материалов ИТ-Л1 (`docs/plany/xgb/tik/itog_x026/`): согласованность готовых файлов между собой, с `VYBOR_K11.csv`, с рядами K14 (независимый пересчёт из файлов потерь), открытость пар,
ширина таблиц, шапка и побитная повторяемость (`st37_run --check`). Файлы пишет `python3 -m models_v2.gl3v.xgbtik.st37_run --write`; в сеть тест не ходит."""
from __future__ import annotations

import csv
import io

import pandas as pd
import pytest

from models_v2.gl3v.xgbtik import st37_data as DT, st37_run as RUN, st37_tabl as T

OUT = RUN.OUT
MD = ("SRAVNENIE_K14.md", "VKLAD.md", "PO_GODAM.md", "TIKERY.md")
CSV = ("SRAVNENIE_K14.csv", "VKLAD.csv", "PO_GODAM.csv", "TIKERY.csv")


def table(name: str) -> pd.DataFrame:
    text = "\n".join(ln for ln in (OUT / name).read_text(encoding="utf-8").splitlines() if not ln.startswith("#"))
    return pd.read_csv(io.StringIO(text), sep=";")


@pytest.mark.parametrize("name", MD)
def test_width_and_header_md(name):
    text = (OUT / name).read_text(encoding="utf-8")
    assert T.too_wide(text) == []
    assert "потолок: выбор среди 1876" in text and "тест 2019–2025" in text
    for h, v in DT.vybor().items():
        assert f"h{h} `{v['stupen']} · {v['forma']}`" in text
    assert text.count("sha256") >= 1 and "VYBOR_K11.csv:" in text and "POTERI_full_h22.parquet:" in text


@pytest.mark.parametrize("name", CSV)
def test_header_csv(name):
    head = [ln for ln in (OUT / name).read_text(encoding="utf-8").splitlines() if ln.startswith("#")]
    assert any("потолок: выбор среди 1876" in ln for ln in head) and any("VYBOR_K11.csv:" in ln for ln in head)


def test_version_and_known_numbers_in_sravnenie():
    s = table("SRAVNENIE_K14.csv")
    v = DT.vybor()
    for h in DT.HS:
        a = s[(s["h"] == h) & (s["okno"] == "full")].iloc[0]
        assert round(a["m17_versiya"], 6) == v[h]["M17_full_A"] and round(a["m17_k14"], 6) == DT.K14_M17[h]
        t = s[(s["h"] == h) & (s["okno"] == "2019")].iloc[0]
        assert round(t["m17_versiya"], 6) == v[h]["M17_2019"]
        assert a["razn"] == pytest.approx(a["m17_versiya"] - a["m17_k14"])
        b = s[(s["h"] == h) & (s["okno"] == "fullB")].iloc[0]
        assert round(b["m17_versiya"], 6) == v[h]["M17_full_B"]


def test_tikery_mean_is_m17_and_k14_independent():
    t, s = table("TIKERY.csv"), table("SRAVNENIE_K14.csv")
    for h in DT.HS:
        x = t[t["h"] == h]
        assert len(x) == 17
        full = s[(s["h"] == h) & (s["okno"] == "full")].iloc[0]
        assert x["full_versiya"].mean() == pytest.approx(full["m17_versiya"], abs=1e-6)
        assert x["full_k14"].mean() == pytest.approx(full["m17_k14"], abs=1e-6)
        d = pd.read_parquet(DT.k14_path(h, "full"))  # независимо: потери файла, строки чтения А (v_m17)
        want = d[d["v_m17"]].groupby("ticker")["loss"].mean()
        got = x.set_index("bumaga")["full_k14"]
        assert (got - want).abs().max() < 1e-6
        assert x["t2019_versiya"].mean() == pytest.approx(DT.vybor()[h]["M17_2019"], abs=1e-6)


def test_vklad_steps_compose_and_levels_match():
    v, s = table("VKLAD.csv"), table("SRAVNENIE_K14.csv")
    for h in DT.HS:
        for w in ("full", "bez2022", "2019"):
            sh = v[(v["tip"] == "shag") & (v["h"] == h) & (v["okno"] == w)]
            s1 = sh[(sh["baza"] == "K14") & (sh["ryad"] == "опора")].iloc[0]["razn_pct"]
            s2 = sh[(sh["baza"] == "опора") & (sh["ryad"] == "версия")].iloc[0]["razn_pct"]
            tot = s[(s["h"] == h) & (s["okno"] == w)].iloc[0]["razn_pct"]
            assert (1 + s1 / 100) * (1 + s2 / 100) - 1 == pytest.approx(tot / 100, abs=1e-8)  # csv хранит 6 знаков процента
        lv = v[(v["tip"] == "uroven") & (v["h"] == h)]
        assert round(lv[(lv["ryad"] == "K14") & (lv["okno"] == "full")].iloc[0]["m17"], 6) == DT.K14_M17[h]
        assert round(lv[(lv["ryad"] == "версия") & (lv["okno"] == "dev")].iloc[0]["m17"], 6) == DT.vybor()[h]["M17_dev"]
        assert {"K14", "опора", "версия", "о+0,25б", "X-025", "ст.опора"} <= set(lv["ryad"])


def test_vklad_pairs_are_opened_in_popytki():
    """Каждая пара (ступень, форма) таблицы вклада открыта на full и 2019 в `POPYTKI.csv`: новых пар лист не открывал."""
    with open(DT.POPYTKI, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    assert len(rows) == 1876
    opened = {(r["stupen"], r["forma"]) for r in rows if "full" in r["okna_otkryty"] and "2019" in r["okna_otkryty"]}
    v = table("VKLAD.csv")
    pairs = {(r.stupen, r.forma) for r in v.itertuples() if isinstance(r.stupen, str) and isinstance(r.forma, str)}
    assert len(pairs) >= 9 and pairs <= opened, sorted(pairs - opened)
    for h, vr in DT.vybor().items():
        assert (vr["stupen"], vr["forma"]) in pairs


def test_godam_independent_k14_and_counts():
    g = table("PO_GODAM.csv")
    for h in DT.HS:
        x = g[g["h"] == h]
        assert list(x["god"]) == list(range(2017, 2026)) and (x["n_rows"] > 3500).all()
        d = pd.read_parquet(DT.k14_path(h, "full"))
        d = d[d["v_m17"]]
        for y in (2017, 2022, 2025):
            want = d[d["date"].dt.year == y].groupby("ticker")["loss"].mean().mean()
            assert x[x["god"] == y].iloc[0]["k14"] == pytest.approx(want, abs=1e-6)
    h1 = g[g["h"] == 1]
    assert h1[h1["versiya"] > h1["k14"]]["god"].tolist() == [2018, 2020]  # годы, где версия хуже K14 (по готовым числам; смена — повод смотреть таблицу)


def test_rerun_is_bitwise_same():
    """G7: пересчёт с нуля даёт побитно те же файлы (`st37_run --check`)."""
    assert RUN.check(RUN.build()) == 0
