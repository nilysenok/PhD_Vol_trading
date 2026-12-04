"""В2-H1A: CLI — неизвестный флаг/команда отказ до записи; самопроверка `--check` на синтетике; сторож путей."""
import pytest

from models_v2.gl3v.lgbm_h1a import __main__ as cli
from models_v2.gl3v.lgbm_h1a import check, guard, walk


@pytest.mark.parametrize("args", [["--nonsense"], ["--threads", "9"], ["--threads"], ["train", "BASE", "41"], ["train", "XYZ", "42"],
                                  ["control", "VOL", "20"], ["control", "RNG", "0"], ["batch", "all"], ["foo"], ["table", "--bad"], []])
def test_unknown_refused_without_writes(args, monkeypatch, tmp_path):
    monkeypatch.setattr(walk, "OUT", tmp_path)
    assert cli.main(args) == 2
    assert list(tmp_path.iterdir()) == []


def test_flags_split():
    assert cli.split_flags(["train", "BASE", "42", "--threads", "2"])[2] == 2
    assert cli.split_flags(["--threads", "4"]) is None  # потоков не больше 3
    assert cli.split_flags(["--data-root", "/x", "table"])[1].as_posix() == "/x"


def test_check_synthetic_known_answers_clean():
    assert check.synthetic_problems() == []


def test_control_config_names_and_lags_pair_up():
    assert cli.ctrl_cfg("VOL", 3) == "CVOL03" and cli.CTRL_SEED == 42
    assert cli.CFG["BASE"] == [] and set(cli.CFG["VOL"]).isdisjoint(cli.CFG["RNG"]) and cli.CFG["BOTH"] == cli.CFG["VOL"] + cli.CFG["RNG"]


def test_forbidden_paths_and_dev_bounds():
    for bad in ("data/fwd/x.parquet", "data/OTL/x", "a.full.parquet", "PROTOKOL_OTLOZH.md"):
        with pytest.raises(guard.DevError):
            guard.guard_path(bad)
    assert guard.BAR_CUT <= guard.FWD_FROM and guard.DEV_END.year == 2021
