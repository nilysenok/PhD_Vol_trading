"""Р7-C12, K12-6: full цикла 12 — принятое на dev, регистрация до счёта, отказ перезаписи, dev-часть full = ряду dev побитно, N dev не зависит от full-строк, отчёт `--check` по своему выпуску FIX.
Реестр и каталоги — в tmp_path (боевой реестр не пишется); реальные файлы full только читаются."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c12 import full12 as F, ladder12 as LD, rep12, reg12 as RG, repf12
from tests.gl3v_t4c9_helpers import SHA, no_real_registry_writes  # noqa: F401

pytestmark = pytest.mark.usefixtures("no_real_registry_writes")


def test_pair_ids_follow_accepted_on_dev():
    assert F.pair_ids(1) == ("T4C12H1.F.full", "T4C12H1.C1k.full", "T4C12H1.C2k.full")
    assert F.pair_ids(5) == ("T4C12H5.F5s.full",)
    assert F.pair_ids(22) == ("T4C12H22.HS22s.full", "T4C12H22.HS22ss.full")


def test_not_accepted_refuses_before_any_write(monkeypatch, tmp_path):
    """Мутант: full считается для непринятого (отказ обязан быть до записи регистрации)."""
    monkeypatch.setattr(F.IO, "load", lambda h, out=F.T4: {"exact": "B0", "simple": "B0"})
    path = tmp_path / "R.csv"
    with pytest.raises(F.NotAccepted):
        F.register(1, path, dry=False)
    assert not path.exists()
    with pytest.raises(F.NotAccepted):
        F.guard(5, path)


def test_guard_refuses_unregistered_and_second_calc(monkeypatch, tmp_path):
    path = tmp_path / "R.csv"
    with pytest.raises(F.NotRegistered):
        F.guard(5, path)                                                       # не зарегистрировано до расчёта
    monkeypatch.setattr(F, "params_sha", lambda h, out=F.T4: "p" * 64)
    monkeypatch.setattr(F.RG, "code_sha", lambda: "c" * 64)
    reestr.register("T4C12H5.F5s.full", "T4", "C12", "full", "c" * 64, "p" * 64, "тест", path, h=5)
    F.guard(5, path)                                                           # честный путь
    reestr.record("T4C12H5.F5s.full", 0.1, path, h=5)
    with pytest.raises(F.NotRegistered):
        F.guard(5, path)                                                       # результат уже есть — повторный счёт отказан


def test_guard_refuses_changed_code_sha(monkeypatch, tmp_path):
    path = tmp_path / "R.csv"
    monkeypatch.setattr(F, "params_sha", lambda h, out=F.T4: "p" * 64)
    reestr.register("T4C12H5.F5s.full", "T4", "C12", "full", "x" * 64, "p" * 64, "тест", path, h=5)
    with pytest.raises(F.NotRegistered):
        F.guard(5, path)                                                       # мутант: код изменён после регистрации


def test_register_twice_refused(monkeypatch, tmp_path):
    path = tmp_path / "R.csv"
    monkeypatch.setattr(F, "params_sha", lambda h, out=F.T4: "p" * 64)
    F.register(5, path, dry=False)
    with pytest.raises(reestr.RegistryError):
        F.register(5, path, dry=False)


def test_write_series_refuses_overwrite_with_other_content(tmp_path):
    df = pd.DataFrame({"date": pd.to_datetime(["2020-01-02"]), "ticker": ["A"], "tp": pd.to_datetime(["2020-01-03"]), "y": [1.0], "lnf": [0.1], "lb0": [0.2]})
    p, meta = tmp_path / "s.parquet", {"id": "x"}
    assert F.write_series(p, df, meta) == "записан"
    assert F.write_series(p, df, meta).startswith("уже записан")
    with pytest.raises(FileExistsError):
        F.write_series(p, df.assign(lnf=0.1000001), meta)                      # иное содержимое — отказ
    with pytest.raises(FileExistsError):
        F.write_series(p, df, {"id": "y"})                                      # иная шапка — отказ


def test_write_json_refuses_overwrite(tmp_path):
    p = tmp_path / "c.json"
    assert F.write_json(p, {"a": 1.0}) == "записан"
    assert F.write_json(p, {"a": 1.0}).startswith("уже записан")
    with pytest.raises(FileExistsError):
        F.write_json(p, {"a": 2.0})


@pytest.mark.parametrize("h,name", [(1, "F"), (1, "C1k"), (5, "F5s"), (22, "HS22s"), (22, "HS22ss")])
def test_real_full_dev_part_equals_dev_series_bitwise_and_mutation_caught(h, name):
    df, meta = F.read_series(h, name)
    assert meta["id"] == f"T4C12H{h}.{name}.full" and F.check_dev_part(h, name, df) == []
    bad = F.check_dev_part(h, name, df.assign(lnf=np.where(df["date"].dt.year == 2019, df["lnf"] + 1e-12, df["lnf"])))
    assert bad and "lnf" in bad[0]                                              # мутант: сдвиг на 1e-12 на одном годе dev
    bad_b0 = F.check_dev_part(h, name, df.assign(lb0=df["lb0"] + 1e-12))
    assert bad_b0 and "lb0" in bad_b0[0]


def test_real_full_has_no_dates_from_2026_and_h1_four_rows_without_p5():
    for h, name in ((1, "F"), (5, "F5s"), (22, "HS22s")):
        df, _ = F.read_series(h, name)
        assert df["date"].max() <= pd.Timestamp("2025-12-31") and df["tp"].max() < pd.Timestamp("2026-03-02") and len(df) == 39488
        assert df["lnf"].notna().all() and df["lb0"].notna().all()


def test_n_dev_ignores_full_rows_class_178(tmp_path):
    """Мутант: full-пары попадают в N dev — N Холма менялся бы после full."""
    path = tmp_path / "R.csv"
    for h in LD.HS:
        for i in LD.registered(h):
            reestr.register(i, "T4", "C12", "dev", *SHA, "тест", path, h=h)
    n0 = RG.n_own(path)
    assert n0 == 13
    reestr.register("T4C12H5.F5s.full", "T4", "C12", "full", *SHA, "тест", path, h=5)
    assert RG.n_own(path) == n0 and rep12.n_cycle(path)["N"] == n0


def test_real_registry_has_full_pairs_before_results():
    rows = reestr.read()
    for h in LD.HS:
        for i in F.pair_ids(h):
            mine = [k for k, r in enumerate(rows) if r["id"] == i and r["h"] == str(h)]
            kinds = [rows[k]["kind"] for k in mine]
            assert kinds == ["reg", "res"] and rows[mine[0]]["scope"] == "full"


def test_full_report_check_reads_only_and_catches_substituted_number(monkeypatch):
    out = repf12.outputs(True)
    for name, txt in out.items():
        assert (repf12.DOC / name).read_text(encoding="utf-8") == txt          # отчёт = пересборка из рядов под выпуском FIX из шапки
    md = out["C12_FULL.md"]
    assert "0.3449" in md and md.replace("0.3449", "0.3450") != md              # подмена числа меняет текст — сверка с файлом её поймает
    assert repf12.DOC.joinpath("C12_FULL.md").read_text(encoding="utf-8").replace("0.3449", "0.3450") != out["C12_FULL.md"]


def test_full_report_does_not_read_live_fix_when_header_names_archive(monkeypatch):
    """Мутант: `--check` берёт живой FIX вместо выпуска из шапки (класс № 178/215/222)."""
    seen = []
    orig = repf12.FX.of_report
    monkeypatch.setattr(repf12.FX, "of_report", lambda p, check: (seen.append(check), orig(p, check))[1])
    repf12.outputs(True)
    assert seen == [True]
    paths, sha = orig(repf12.DOC / "C12_FULL.md", True)
    assert sha in (repf12.DOC / "C12_FULL.md").read_text(encoding="utf-8")
