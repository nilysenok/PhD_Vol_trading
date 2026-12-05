"""Лист В5-ITOG2: версии сессии LightGBM в таблицах итога — sha ряда, фильтр дат при чтении, сверка с воротами, сложность по журналу обучения."""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import pandas as pd
import pytest

from models_v2.gl3v.common import m17
from models_v2.gl3v.lgbm_itog import calc, load, refs, session, tables

HEX = "ab" * 32


def _series(tmp_path, dates):
    d = pd.DataFrame({"date": pd.to_datetime(dates), "ticker": "A", "rv": 1.0, "f": 1.0, "tp": pd.to_datetime(dates)})
    p = tmp_path / "s.parquet"
    d.to_parquet(p)
    return p, hashlib.sha256(p.read_bytes()).hexdigest()


def test_session_wrong_sha_refuses_before_reading_data(tmp_path, monkeypatch):
    p, sha = _series(tmp_path, ["2025-12-30"])
    monkeypatch.setattr(session.pd, "read_parquet", lambda *a, **k: pytest.fail("данные прочитаны до проверки sha"))
    with pytest.raises(ValueError, match="sha256 файла"):
        session.load_session(p.name, "0" * 64, tmp_path)
    monkeypatch.undo()
    (fr,), files = session.load_session(p.name, sha, tmp_path)
    assert len(fr) == 1 and files == [(p.name, sha, sha)]


def test_session_filter_never_loads_rows_from_2026_03_02_and_mutant_caught(tmp_path, monkeypatch):
    p, sha = _series(tmp_path, ["2025-12-30", "2026-03-01", "2026-03-02", "2026-04-10"])
    assert (pd.read_parquet(p)["date"] >= load.FORBIDDEN_FROM).any(), "в тестовом файле отложенные строки есть"
    (fr,), _ = session.load_session(p.name, sha, tmp_path)
    assert fr["date"].max() < load.FORBIDDEN_FROM and len(fr) == 1            # 2026-03-01 отсечён clip (> 2025-12-31), ≥ 03-02 не загружены
    real = pd.read_parquet
    monkeypatch.setattr(session.pd, "read_parquet", lambda *a, **k: real(*a, **{x: y for x, y in k.items() if x != "filters"}))  # мутант: чтение без фильтра
    with pytest.raises(ValueError, match="≥ 2026-03-02"):
        session.load_session(p.name, sha, tmp_path)


def test_expected_sha_requires_prefix_and_64_hex():
    assert session.expected_sha("sha256:" + HEX) == HEX
    for bad in ("", HEX, "sha256:" + HEX[:-1], "T3c5.F2f"):
        with pytest.raises(ValueError):
            session.expected_sha(bad)


def _rs(L, sha_file, sha_vorota, m17_ref, base_ref):
    """Синтетические `rs` для `sverka_session`: версия сессии и её база (h = 1)."""
    s = {"m17": calc.m17_period(L, (2019, 2020, 2022))}
    ver = {"ver": {"id": "H1-5.VOL", "src": "session"}, "h": 1, "sum": s, "dev_m17": 0.25, "L": L, "files": [("p", sha_file, sha_file)]}
    base = {"ver": {"id": tables.BASE_OF[1], "src": "fix"}, "h": 1, "sum": {"m17": base_ref}}
    ref = {"m17_full": m17_ref, "m17_dev": 0.25, "base_m17_full": base_ref, "rows": len(L), "dates": int(L["date"].nunique()), "series_sha256": sha_vorota}
    return ver, [ver, base], ref


def _syn_L():
    cnt, recs = {}, []
    for t, y, a, _ in m17._syn((2019, 2020, 2022)):
        j = cnt.setdefault((t, y), 0)
        cnt[(t, y)] += 1
        recs.append({"ticker": t, "year": y, "a": float(a), "date": pd.Timestamp(y, 1, 1) + pd.Timedelta(days=j), "rv": 1.0})
    return pd.DataFrame(recs)


@pytest.mark.parametrize("what,kw,bad", [("ок", {}, 0), ("М17 сдвинут", {"m17_shift": 2e-9}, 1), ("перепутан знак", {"m17_shift": -2e-9}, 1),
                                         ("чужой sha ряда", {"sha_vorota": "0" * 64}, 1), ("база не та", {"base_shift": 1e-6}, 1)])
def test_sverka_session_known_answer_and_mutants(monkeypatch, what, kw, bad):
    L = _syn_L()
    true = calc.m17_period(L, (2019, 2020, 2022))
    ver, rs, ref = _rs(L, HEX, kw.get("sha_vorota", HEX), true + kw.get("m17_shift", 0.0), 0.37)
    rs[1]["sum"]["m17"] = 0.37 + kw.get("base_shift", 0.0)
    monkeypatch.setattr(refs, "vorota", lambda cand: ref)
    out = tables.sverka_session(ver, rs)
    assert sum(1 for r in out if r[-1] != "ok") == bad, (what, out)


def test_versii_session_rows_have_sha_and_real_file_matches():
    rows = [v for v in tables.read_versions() if v["src"] in tables.SESSION]
    assert [v["id"] for v in rows] == ["H1-5.VOL", "H22-2.S3", "H22-11.ENS", "H22-18.ENSK1", "H1-5.OBA", "H5-7.SREZ", "H22-11.ENS.K", "H22-18.ENSK1.K"]   # В14-ITOG: + четыре итоговые
    for v in rows:
        sha = session.expected_sha(v["series_id"])
        p = load.REPO / v["path"]
        if p.exists():
            assert load.sha256(p) == sha
        assert refs.vorota(v["id"])["series_sha256"] == sha


def test_vol_complexity_row_follows_training_log():
    if not refs.VOL_JSON.exists():
        pytest.skip("нет журнала обучения H1-5.VOL")
    t = refs.vol_trees()
    row = refs.slozhnost()["H1-5.VOL"]
    assert t["models"] == 81 and (t["chain"], t["tr_es"], t["tr_final"]) == (27, 27, 27)
    assert row["trees"] == f"{t['trees_mean']:.1f}".replace(".", ",")
    assert f"{t['leaves_tr_final_mean']:.1f}".replace(".", ",") in row["leaves"] and "не записано" in row["leaves"] and row["inputs"] == "236"


def test_written_session_rows_equal_vorota_csv():
    p = tables.OUT / "ITOG_SUMMARY.csv"
    if not p.exists():
        pytest.skip("таблица ещё не собрана")
    got = {r["id"]: r for r in csv.DictReader(open(p, encoding="utf-8"))}
    for cand in ("H1-5.VOL", "H22-2.S3", "H22-11.ENS", "H22-18.ENSK1"):
        assert cand in got or cand in ("H1-5.VOL", "H22-2.S3"), f"{cand}: нет в записанной ITOG_SUMMARY.csv"
        if cand in got:
            ref = refs.vorota(cand)
            assert abs(float(got[cand]["m17_full"]) - ref["m17_full"]) <= 1e-9 and abs(float(got[cand]["m17_dev"]) - ref["m17_dev"]) <= 1e-9


def test_gate_status_and_numbers_follow_vorota_files():
    """Статус и номер открытия: пройдены только H1-5.VOL и H22-18.ENSK1 (цель ≤ 0,850 / 0,370 по файлу), номера 2 и 4 — из заголовков результатов ворот."""
    assert {c: refs.gate_status(c) for c in refs.GATE_NO} == {"H22-2.S3": "не пройдены", "H1-5.VOL": "пройдены", "H22-11.ENS": "не пройдены", "H22-18.ENSK1": "пройдены"}
    for c, n in refs.GATE_NO.items():
        head = (refs.VOROTA / c / "VOROTA_REZULTAT.md").read_text(encoding="utf-8").splitlines()[0]
        assert f"ворота № {n}" in head or c == "H1-5.VOL", (c, head)   # у H1-5.VOL номер — в OTCHET_V4_H1F.md («ворота № 2»)
    assert "ворота № 2" in (refs.VOROTA / "H1-5.VOL/OTCHET_V4_H1F.md").read_text(encoding="utf-8")
    for c in ("H22-11.ENS", "H22-18.ENSK1", "H22-2.S3"):   # статус = сравнение М17 full с целью по самим числам, не слова
        r = refs.vorota(c)
        assert (r["m17_full"] <= 0.85) == (refs.gate_status(c) == "пройдены")


def _mon_json(tmp_path, steps_by_seed):
    for s, steps in steps_by_seed.items():
        p = tmp_path / refs.MON_JSON.format(s)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(__import__("json").dumps({"steps": [{"year": y, "n_trees": n, "leaves": lv} for y, n, lv in steps]}), encoding="utf-8")


def test_mon_trees_known_answer_and_year_cut(tmp_path):
    base = [(2017, 100, 1000), (2025, 300, 3000)]
    _mon_json(tmp_path, {42: base + [(2026, 9999, 99999)], 43: base, 44: base})   # год 2026 в журнале есть — в счёт не входит
    t = refs.mon_trees(tmp_path)
    assert t["models"] == 6 and t["trees_mean"] == 200.0 and t["leaves_mean"] == 2000.0


def test_ens_complexity_rows_follow_f3_plus_mon_logs():
    sl = refs.slozhnost()
    f3, ens, k1 = sl["T3c3.F3"], sl["H22-11.ENS"], sl["H22-18.ENSK1"]
    num = lambda s: float(s.split(" (")[0].replace(" ", "").replace(",", "."))
    roots = [load.data_root(), Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v")]
    root = next((r for r in roots if (r / refs.MON_JSON.format(42)).exists()), None)
    if root is None:
        pytest.skip("нет журналов обучения MON full в корне данных")
    m = refs.mon_trees(root)
    assert m["models"] == 27
    fmt = lambda x: (f"{x:,.1f}".replace(",", " ") if x >= 1e4 else f"{x:.1f}").replace(".", ",")   # 95 571,5; 1392,3 (пробел — только от 10 000, как в прежних строках)
    assert ens["trees"].startswith(fmt(num(f3["trees"]) + m["trees_mean"])) and ens["leaves"].startswith(fmt(num(f3["leaves"]) + m["leaves_mean"]))
    assert f"MON {fmt(m['trees_mean'])}" in ens["trees"] and f"MON {fmt(m['leaves_mean'])}" in ens["leaves"]
    assert k1["trees"].startswith(ens["trees"].split(" (")[0]) and k1["leaves"].startswith(ens["leaves"].split(" (")[0])
    assert "K1 — 0 параметров" in k1["params"] and ens["inputs"] == "234" and "30 / 54" in ens["estimates"] and "30 / 54" in k1["estimates"]


def test_final_table_has_six_rows_with_gate_status_and_numbers():
    p = tables.OUT / "ITOG.md"
    if not p.exists():
        pytest.skip("таблица ещё не собрана")
    md = p.read_text(encoding="utf-8")
    sec = md.split("## 9. Итоговые версии сессии 04.12")[1].split("## 10.")[0]
    rows = [r for r in sec.splitlines() if r.startswith("| `")]
    ids = [r.split("`")[1] for r in rows]
    assert ids == ["H1-5.VOL", "UPR8.LG5.GF175", "H22-18.ENSK1", "H22-11.ENS", "H22-2.S3", "T3c3.F3"]
    by = {r.split("`")[1]: [c.strip() for c in r.strip("|").split("|")] for r in rows}
    assert by["H22-18.ENSK1"][4:6] == ["пройдены", "№ 4"] and by["H22-11.ENS"][4:6] == ["не пройдены", "№ 3"]
    assert by["H22-18.ENSK1"][3] == "0,8475" and by["H22-11.ENS"][3] == "0,8655" and by["H1-5.VOL"][8] == "0,2840"
