"""T1-T: отчёт C1_DEV.md (`t1.report`): `--check` не зависит от чужих строк реестра (№ 178/212 б), CLI отказывает на неизвестном
флаге без записи (№ 212 в); числа отчёта берутся из таблиц. Реальные таблицы копируются в tmp; реестр — только tmp."""
from __future__ import annotations

import datetime
import shutil
import subprocess
import sys
import types

import pandas as pd
import pytest

from models_v2.gl3v.common import evalq, reestr
from tests.gl3v_t1_helpers import ROOT, real

DOCS_REAL = ROOT / "docs/otchety/gl3v/T1/C1"
SHA = "a" * 64


def _tables(h=1) -> pd.DataFrame:
    return pd.DataFrame({"h": [h], "series": ["K0"], "D1": [0.5], "D2": [0.4]})


@pytest.fixture
def rep(tmp_path, monkeypatch):
    """report с таблицами из копии, реестром в tmp (две пары T1) и дешёвой таблицей по годам (она к N не относится)."""
    R = real("report")
    docs = tmp_path / "docs"
    shutil.copytree(DOCS_REAL, docs)
    reg = tmp_path / "REESTR.csv"
    for i in (1, 2):
        reestr.register(f"T1-C1-Z{i}", "T1", "1", "dev", SHA, SHA, h=5, path=reg)
    monkeypatch.setattr(R, "DOCS", docs)
    monkeypatch.setattr(R, "years_table", _tables)
    monkeypatch.setattr(R, "reestr", types.SimpleNamespace(read=lambda: reestr.read(reg), n_program=lambda: reestr.n_program(reg)))
    (docs / "C1_DEV.md").write_text(R.build())
    R.reg_path = reg
    return R


def test_check_ok_on_fresh_report(rep):
    assert rep.check(), "честный отчёт (файл = генератор) отвергнут"


def test_check_catches_substituted_number_in_report(rep):
    f = rep.DOCS / "C1_DEV.md"
    txt = f.read_text()
    i = txt.index("| K1 |")
    f.write_text(txt[:i] + txt[i:].replace("+", "-", 1))
    assert not rep.check(), "подмена знака числа в отчёте не поймана"


def test_check_catches_changed_table(rep):
    t = pd.read_csv(rep.DOCS / "phaseA_stages.csv")
    t.loc[0, "Qa"] = t.loc[0, "Qa"] + 0.1
    t.to_csv(rep.DOCS / "phaseA_stages.csv", index=False)
    assert not rep.check(), "таблица изменена, отчёт не пересобран — проверка обязана падать"


def test_check_independent_of_other_teams_registry_rows(rep):
    for i in range(3):
        reestr.register(f"T2-C1-Q{i}", "T2", "1", "dev", SHA, SHA, h=22, path=rep.reg_path)
    assert rep.check(), "`t1.report --check` покраснел от строк реестра команды T2"


WRAP = '''import runpy, sys
from pathlib import Path
sys.path.insert(0, {root!r})
from models_v2.gl3v.t1 import cycle
cycle.DOCS = Path(sys.argv[1])
sys.argv = ["report"] + sys.argv[2:]
runpy.run_module("models_v2.gl3v.t1.report", run_name="__main__", alter_sys=False)
'''


def _cli(tmp, docs, *flags):
    w = tmp / "wrap.py"
    w.write_text(WRAP.format(root=str(ROOT)))
    return subprocess.run([sys.executable, str(w), str(docs), *flags], cwd=tmp, capture_output=True, text=True, timeout=120)


def test_cli_harness_write_then_check(tmp_path):
    """Контроль обвязки: запуск без флагов пишет C1_DEV.md в tmp-копию, `--check` на ней даёт код 0; реальный файл не тронут."""
    docs = tmp_path / "docs"
    shutil.copytree(DOCS_REAL, docs)
    before = (DOCS_REAL / "C1_DEV.md").stat().st_mtime_ns
    assert _cli(tmp_path, docs).returncode == 0
    assert _cli(tmp_path, docs, "--check").returncode == 0
    assert (DOCS_REAL / "C1_DEV.md").stat().st_mtime_ns == before, "тест тронул реальный отчёт"


@pytest.mark.parametrize("flag", ["--help", "--chek"])
def test_cli_unknown_flag_refuses_without_write(tmp_path, flag):
    docs = tmp_path / "docs"
    shutil.copytree(DOCS_REAL, docs)
    (docs / "C1_DEV.md").write_text("SENTINEL")
    r = _cli(tmp_path, docs, flag)
    assert (docs / "C1_DEV.md").read_text() == "SENTINEL", f"неизвестный флаг {flag} перезаписал отчёт"
    assert r.returncode != 0, "неизвестный флаг должен давать ненулевой код"


# ---- реальные ряды и таблицы (только чтение) ----------------------------------------------------------------------
def test_k0_dev_by_year_equals_a1_table():
    """G-К0c / М-2: годовые QLIKE К0 (dev) 2017–2020 = A1_qlike_by_year.csv до 6 знаков; 2021 — только обрезка t⁺."""
    E = real("engine")
    a1 = pd.read_csv(ROOT / "docs/otchety/gl3v/audit/A1_qlike_by_year.csv")
    a1 = a1[a1["model"] == "HAR-J"].set_index(["h", "year"])["qlike"]
    for h in (1, 5, 22):
        fr = pd.read_parquet(E.OUT / f"T1-C1-K0_h{h}.parquet")
        by = evalq.by_year(evalq.align({"k0": E.for_eval(fr)}), ["k0"])["k0"]
        for y in range(2017, 2021):
            assert abs(by[y] - a1[(h, y)]) < 5e-7, f"К0 dev h={h} {y}: {by[y]:.6f} ≠ A1 {a1[(h, y)]:.6f}"
        # 2021: другая выборка (обрезка t⁺ ≤ 2021-12-31 убирает последние h пар года) — разница не доказательство совпадения;
        # грубая граница ловит только порчу порядка величины (значения — в TEST_C1.md)
        assert abs(by[2021] - a1[(h, 2021)]) < 0.1


def test_dev_series_have_no_dates_from_2022():
    """G-К0d: ни одна дата и ни одна t⁺ рядов dev (кроме ворот K0F, режим diss) не ≥ 2022."""
    E = real("engine")
    files = [f for f in sorted(E.OUT.glob("T1-C1-*_h*.parquet")) if not f.name.startswith("T1-C1-K0F")]
    assert len(files) > 100
    for f in files:
        d = pd.read_parquet(f, columns=["date", "t_plus"])
        assert d["date"].max() < pd.Timestamp("2022-01-01") and d["t_plus"].max() < pd.Timestamp("2022-01-01"), f.name


def test_no_zero_rv_on_dev_panel():
    """М-12 / Д4: на dev нет RV ≤ 0 (подстановок 0); читаются только строки ≤ 2021-12-31."""
    from models_v2.gl3v.common import data
    d = pd.read_parquet(data.FEATURES_DISS, columns=["date", "ticker", "rv"], filters=[("date", "<=", datetime.date(2021, 12, 31))])
    d = d[d["ticker"].isin(data.TICKERS)]
    assert len(d) > 20000 and int((d["rv"] <= 0).sum()) == 0


def test_registry_before_calculation_for_every_series():
    """Реестр (реальный, только чтение): каждый ряд T1 имеет строку reg не позже записи файла; дублей пар нет."""
    assert real("check").reg()
