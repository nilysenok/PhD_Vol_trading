"""K8-2 (Р6-ARH8): LIN h1 full — сверка dev-части с архивом C7 побитно, отказ повторной записи иным содержимым, `--check` ничего не пишет. Синтетика, диск — tmp_path."""
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4c8 import lin_full as LF

ts = pd.Timestamp
META = dict(id=LF.SER_ID, code_sha="c", inputs_sha="i")


def _frames():
    d = pd.to_datetime(["2021-12-29", "2021-12-30", "2022-01-04", "2022-01-05"] * 2)
    t = ["A"] * 4 + ["B"] * 4
    tp = pd.to_datetime(["2021-12-30", "2021-12-31", "2022-01-05", "2022-01-06"] * 2)
    df = pd.DataFrame(dict(date=d, ticker=t, tp=tp, y=1.0, lk=0.1, lnf=np.linspace(-1, 1, 8) + 1e-3))
    arch = df[df["tp"] <= LF.DEV_END][["date", "ticker", "lnf"]].reset_index(drop=True)
    rf = pd.DataFrame([dict(v="proc_r/1", D=ts("2021-12-01"), active=True, point="0.1", won=2, g1=-0.1, g2=np.nan, g3=0.2, level_dev=1e-16, n_dates=300, n_pairs=5000, params="{}"),
                       dict(v="proc_r/1", D=ts("2022-01-03"), active=True, point="0.01", won=3, g1=-0.1, g2=0.1, g3=0.2, level_dev=0.0, n_dates=320, n_pairs=5400, params="{}")])
    return df, arch, rf, rf[rf["D"] <= LF.DEV_END].copy()


def test_compare_dev_clean_and_ignores_post_dev_snapshots():
    df, arch, rf, arf = _frames()
    assert LF.compare_dev(df[["date", "ticker", "lnf"]], arch, rf, arf) == []


@pytest.mark.parametrize("what", ["lnf_1ulp", "rfit_value", "rfit_missing", "row_missing"])
def test_compare_dev_catches_substituted_dev_part(what):
    df, arch, rf, arf = _frames()
    new = df[["date", "ticker", "lnf"]].copy()
    if what == "lnf_1ulp":
        new.loc[1, "lnf"] = np.nextafter(new.loc[1, "lnf"], 9.0)      # допуска нет: 1 ulp — расхождение
    elif what == "rfit_value":
        rf = rf.copy()
        rf.loc[0, "won"] = 3
    elif what == "rfit_missing":
        rf = rf.iloc[1:]
    else:
        new = new.drop(index=0)
    bad = LF.compare_dev(new, arch, rf, arf)
    assert bad and (what != "lnf_1ulp" or "A" in bad[0] and "2021-12-30" in bad[0])


def test_write_refuses_substituted_dev_part_and_writes_nothing(tmp_path):
    df, arch, rf, arf = _frames()
    p = tmp_path / LF.FILE_NAME
    df2 = df.copy()
    df2.loc[0, "lnf"] += 1e-12
    with pytest.raises(LF.Refusal):
        LF.write_series(p, df2, rf, META, arch, arf)
    assert list(tmp_path.iterdir()) == []


def test_write_then_same_ok_then_other_content_refused(tmp_path):
    df, arch, rf, arf = _frames()
    p = tmp_path / LF.FILE_NAME
    assert LF.write_series(p, df, rf, META, arch, arf) == "записан"
    before = p.read_bytes()
    assert "уже записан" in LF.write_series(p, df, rf, META, arch, arf)
    df2 = df.copy()
    df2.loc[7, "lnf"] += 1.0                                          # post-dev строка: dev-сверка проходит, содержимое иное
    with pytest.raises(FileExistsError):
        LF.write_series(p, df2, rf, META, arch, arf)
    with pytest.raises(FileExistsError):
        LF.write_series(p, df, rf, dict(META, code_sha="other"), arch, arf)
    assert p.read_bytes() == before and [q.name for q in tmp_path.iterdir()] == [LF.FILE_NAME]


def test_check_is_read_only_and_catches_tamper(tmp_path):
    df, arch, rf, arf = _frames()
    p = tmp_path / LF.FILE_NAME
    LF.write_series(p, df, rf, META, arch, arf)
    snap = lambda: ({q.name: (q.stat().st_mtime_ns, q.read_bytes()) for q in tmp_path.iterdir()})  # noqa: E731
    s0 = snap()
    assert LF.check_file(p, arch, arf, META, df[["date", "ticker", "tp", "y"]]) == []
    assert LF.check_file(p, arch, arf, dict(META, inputs_sha="x"))                 # метаданные
    bad_arch = arch.copy()
    bad_arch.loc[2, "lnf"] += 1e-9
    assert LF.check_file(p, bad_arch, arf, META)                                    # подмена dev-части архива/файла
    assert LF.check_file(tmp_path / "net.parquet", arch, arf, META) == ["нет net.parquet"]
    assert snap() == s0                                                             # ничего не записано и не изменено
