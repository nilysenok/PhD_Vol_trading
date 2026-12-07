"""В36-PRIL: материалы приложения. Числа сводной = записанным; сумма по бумагам / 17 = М17; строка 2026 года не в столбце 2017–2025 (мутант);
счётчик открытий = числу первичных записей (мутант «пропущена запись»); ширина таблиц; предел дат. Обучений нет, сеть не нужна."""
import json

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common.m17 import M17Refusal
from models_v2.gl3v.lgbm_nhpr import __main__ as main
from models_v2.gl3v.lgbm_nhpr import calc, data, popytki as pop, render, spec, tables

TICKERS = [f"T{i:02d}" for i in range(17)]


@pytest.fixture(scope="module")
def built():
    return main.build()


@pytest.fixture(scope="module")
def M():
    return data.load()


def synth(years=range(2017, 2027), big_2026=False):
    rows = [(pd.Timestamp(y, 3, 1), t, y, 0.1 + 0.01 * i + (5.0 if (big_2026 and y == 2026) else 0.0), pd.Timestamp(y, 3, 8))
            for y in years for i, t in enumerate(TICKERS)]
    return pd.DataFrame(rows, columns=["date", "ticker", "year", "a", "tp"]).assign(rv=1.0)


def test_dva_numbers_equal_recorded(built):
    d = built["DVA_PERIODA_DVA_CHTENIYA.csv"]
    a = d[(d["window"] == "2017–2025") & (d["reading"] == "A")].set_index("version")["m17"]
    for code, v in {"h1": 0.359757, "h5": 0.625507, "h22k": 0.823033, "h22": 0.848841}.items():
        assert abs(a[code] - v) < 5e-7
    t = d[(d["window"] == "тест 2019") & (d["reading"] == "A")].set_index("version")["m17"]
    for code, v in spec.KNOWN_T19.items():
        assert abs(t[code] - v) < 5e-7
    assert abs(t["h5T3"] - 0.377300) < 5e-7 and abs(t["h5"] - 0.371057) < 5e-7


def test_sum_over_tickers_over_17_equals_m17(built):
    b, d = built["PO_BUMAGAM.csv"], built["DVA_PERIODA_DVA_CHTENIYA.csv"]
    n = 0
    for (v, per, r), g in b[b["period"] != "тест 2019"].groupby(["version", "period", "reading"]):
        assert len(g) == 17
        want = d[(d["version"] == v) & (d["window"] == per) & (d["reading"] == r)]["m17"].iloc[0]
        assert g["new"].sum() / 17 == pytest.approx(want, abs=1e-12)
        n += 1
    assert n == 16
    for v, g in b[b["period"] == "тест 2019"].groupby("version"):
        assert g["new"].sum() / 17 == pytest.approx(d[(d["version"] == v) & (d["window"] == "тест 2019") & (d["reading"] == "A")]["m17"].iloc[0], abs=1e-12)


def test_2026_not_in_2017_2025_column(built):
    d = built["DVA_PERIODA_DVA_CHTENIYA.csv"]
    rows = lambda p: d[(d["window"] == p) & (d["reading"] == "A")].set_index("version")["n_rows"]  # noqa: E731
    extra = rows("2017 — 03.02.2026") - rows("2017–2025")
    assert extra.to_dict() == {"h1": 442, "h5": 374, "h22k": 85, "h22": 85}
    assert rows("2017–2025").to_dict() == {"h1": 39488, "h5": 39488, "h22k": 39488, "h22": 39488}


def test_mutant_2026_in_old_column_is_caught(monkeypatch, M):
    ok = tables.dva(M)
    tables.refuse_if_bad(ok, M)
    monkeypatch.setitem(spec.PERIODS, "2017–2025", (spec.Y_FULL + (2026,), spec.B_FULL))
    with pytest.raises(ValueError, match="число не равно записанному"):
        tables.refuse_if_bad(tables.dva(M), M)
    L = synth(big_2026=True)
    assert calc.m17(L, spec.Y_FULL, "A", spec.B_FULL) < calc.m17(L, spec.Y_FULL + (2026,), "A", spec.LIMIT)


def test_reading_b_drops_targets_after_end():
    L = synth(years=[2025]).assign(tp=lambda d: d["tp"].mask(d["ticker"] == "T00", pd.Timestamp("2026-01-10")))
    assert calc.m17(L, (2025,), "A", spec.B_FULL) == pytest.approx(0.18)
    assert calc.rows(L, (2025,), "B", spec.B_FULL)["ticker"].nunique() == 16
    with pytest.raises(M17Refusal):  # у бумаги нет строк в чтении Б: М17 не считается, подмены нет
        calc.m17(L, (2025,), "B", spec.B_FULL)
    assert np.isnan(calc.m17(L, (2026,), "A", spec.LIMIT))  # нет строк — NaN, подмены нет


def test_date_limit_and_missing_tp_refused():
    f = pd.DataFrame({"date": [pd.Timestamp("2026-02-04")], "ticker": ["A"], "rv": [1.0], "f": [1.0], "tp": [pd.Timestamp("2026-02-05")]})
    with pytest.raises(data.PrError):
        data.table([f], f)
    g = f.assign(date=pd.Timestamp("2026-01-05"))
    with pytest.raises(data.PrError, match="нет даты цели"):
        data.table([g], g.assign(date=pd.Timestamp("2026-01-06")))


def jsonl_count():
    return sum(1 for p in pop.BASE.rglob("OPENINGS*.jsonl") for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip())


def test_popytki_counts_equal_primary_records():
    c, O = pop.counts(), pop.openings()
    assert c["openings_records"] == len(O) == jsonl_count() == 7
    V = pop.vorota()
    assert c["full_total"] == int((V["kind"] == "full").sum()) == 14
    assert c["test_block"] == 8 and c["full_block"] == 4 and c["full_block_ref"] == 1
    assert c["steps"] == c["journal_steps"] == 81


def make_tree(tmp, n_records=3):
    (tmp / "a").mkdir()
    (tmp / "a/OPENINGS.jsonl").write_text("\n".join(json.dumps({"time": f"07.12.2026 1{i}:00:00", "what": f"X{i}", "m17_test": 0.1 * i}) for i in range(n_records)) + "\n", encoding="utf-8")
    (tmp / "a/GATE_STARTED.H22-NH.P.t19.lock").write_text(json.dumps({"cid": "H22-NH.P.t19", "sha": "0", "time": "07.12.2026 18:55:54"}), encoding="utf-8")
    (tmp / "a/H1-5.VOL.GATE_LOCK").write_text("ворота начаты 2026-12-04 12:29:02; код 0\n", encoding="utf-8")
    (tmp / "VOROTA.csv").write_text("candidate,status,code_sha256,date,note\nH1-5.VOL,разрешено,0,2026-12-04,x\nH22-NH.P.t19,разрешено,0,2026-12-07,y\n", encoding="utf-8")


def test_mutant_skipped_record_is_caught(tmp_path, monkeypatch):
    make_tree(tmp_path)
    monkeypatch.setattr(pop, "BASE", tmp_path)
    monkeypatch.setattr(spec, "VOROTA", tmp_path / "VOROTA.csv")
    L, O = pop.locks(), pop.openings()
    ok = pop.test_table(L, O)
    assert len(ok) == 3 + 1  # три записи + замок h22 без записи числа
    assert len(pop.test_table(L, O.iloc[1:])) != len(ok)  # пропущена запись → счётчик другой
    F = pop.full_table(pop.vorota(), L)
    assert len(F) == 1 and F["time"].iloc[0] == "2026-12-04 12:29:02"


def test_steps_refuse_without_journal_record(tmp_path, monkeypatch):
    z = tmp_path / "Z.md"
    z.write_text("## Л-034\n### Круг 2: ступеней dev — 9 + 4\n", encoding="utf-8")
    monkeypatch.setattr(spec, "ZHURNAL", z)
    with pytest.raises(ValueError, match="журнал"):
        pop.steps()


def test_h5_t3_equals_neighbor_losses_if_present(M):
    p = spec.RYADY / "LGBM_NH_POTERI_T2019_h5A.parquet"
    if not p.exists():
        pytest.skip("файла потерь соседнего листа ещё нет")
    d = pd.read_parquet(p)
    assert d["date"].dt.year.eq(2019).all()
    assert d[d["rv"] > 0].groupby("ticker")["loss"].mean().mean() == pytest.approx(calc.t19(M[("t19", "h5T3", "new")]), abs=1e-12)


def test_table_width(built):
    for name, x in built.items():
        if name.endswith(".md"):
            for ln in x.splitlines():
                assert not ln.startswith("|") or len(ln) <= spec.WIDTH, (name, ln)
    with pytest.raises(ValueError, match="шире"):
        render.md(["а"], [["я" * 70]])


def test_files_on_disk_equal_rebuild_and_readme(built):
    for name, x in built.items():
        got = (spec.DOC / name).read_text(encoding="utf-8")
        assert got == (x if isinstance(x, str) else main._csv(x)), name
    r = (spec.DOC / "README.md").read_text(encoding="utf-8")
    assert "после независимой проверки; тест 2019 закрыт" in r and r.count("  ") >= 20 and "## Хэши входов" in r
    assert "Сверка с ожиданием дирижёра: сходится" in built["POPYTKI.md"]
