"""E3T [OTK]/[CHK]: отказы до счёта (год 2027, версии пакетов, дыры в `nodes/*`) и «`nodes_at` ничего не пишет». Помощники отказов (`chk_*`) используются и мутантами (`test_dre2_nodes_mut.py`)."""
import ast
import importlib.metadata as im
from unittest import mock

import pandas as pd
import pytest

from dre2_helpers import ROOT, guard  # noqa: F401
from dre2_nodes_helpers import (CAL, IO, K23, ND, SRC, Stop, counters, freeze_file, nodes, nodes_dir_rows, patched, pit, refused, memo_k23)

T27 = pd.Timestamp("2027-01-04")


def chk_year_2027(mod):
    """t⁺ в 2027 г.: Refusal до любого счёта (build_* не вызваны)."""
    calls, ps = counters()
    with patched(ps), mock.patch.object(CAL, "issue_pair", lambda c, s, p: (pd.Timestamp(c), T27)):
        refused(mod.nodes_at, "2026-12-30", SRC, pit())
    assert calls == [], calls


def chk_year_check_direct(mod):
    """`check_years`: 2027 отказан, даже если И2 2027 «появился» (нет энкодера TCN-w5 2027); 2026-12-31 проходит."""
    refused(mod.check_years, T27)
    refused(mod.check_years, pd.Timestamp("2027-01-11"))
    mod.check_years(pd.Timestamp("2026-12-31"))
    i2 = dict(K23.load_i2())
    i2[2027] = i2[max(i2)]
    with mock.patch.object(K23, "load_i2", lambda: i2):
        refused(mod.check_years, T27)


def chk_versions(mod, tmp_path=None):
    """Версия пакета ≠ FREEZE_v2.json: Refusal до счёта."""
    calls, ps = counters()
    real = im.version
    with patched(ps), mock.patch.object(im, "version", lambda n: "9.9.9" if n == "numpy" else real(n)):
        refused(mod.nodes_at, "2026-11-10", SRC, pit())
    assert calls == [], calls


def hole_args(tmp_path, kind):
    """k23: nodes/ без 2026-11-06; cfg8: nodes/k23 полон, nodes/cfg8 без 2026-11-06 (arch_end 2026-11-04)."""
    full, gap = ["2026-11-05", "2026-11-06", "2026-11-09"], ["2026-11-05", "2026-11-09"]
    return nodes_dir_rows(tmp_path, gap, []) if kind == "k23" else nodes_dir_rows(tmp_path, full, gap)


def chk_hole(mod, tmp_path, kind):
    calls, ps = counters(("k23", "cfg8") if kind == "k23" else ("cfg8",))
    nd = hole_args(tmp_path, kind)
    with memo_k23(), patched(ps):
        msg = refused(mod.nodes_at, "2026-11-10", SRC, pit(), nodes_dir=nd, arch_end_d="2026-11-04")
    assert "2026-11-06" in msg and calls == [], (msg, calls)


def test_year_2027_refused_before_any_build():
    chk_year_2027(ND)


def test_check_years_direct_2027_encoder_and_2026_12_31_passes():
    chk_year_check_direct(ND)


def test_versions_mismatch_refused_before_any_build():
    chk_versions(ND)


def test_check_versions_direct_cases(tmp_path):
    ND.check_versions()   # боевое окружение = FREEZE_v2.json
    real = {"python": __import__("platform").python_version(), **{n: im.version(n) for n in ND.PKG}}
    ND.check_versions(freeze_file(tmp_path, real))
    for bad in ({**real, "torch": "0.0.1"}, {**real, "python": "3.0.0"}, {**real, "xgboost": "0"}, {**real, "pandas": "1"}, {}):
        refused(ND.check_versions, freeze_file(tmp_path, bad))


def test_hole_in_nodes_k23_refused_before_build_k23(tmp_path):
    chk_hole(ND, tmp_path, "k23")


def test_hole_in_nodes_cfg8_refused_before_build_cfg8(tmp_path):
    chk_hole(ND, tmp_path, "cfg8")


def test_no_nodes_dir_and_stale_arch_end_is_a_hole_refused(tmp_path):
    calls, ps = counters(("k23", "cfg8"))
    with memo_k23(), patched(ps):
        msg = refused(ND.nodes_at, "2026-11-10", SRC, pit(), nodes_dir=tmp_path / "нет", arch_end_d="2026-11-04")
    assert "2026-11-05" in msg and calls == []


def test_complete_nodes_rows_pass_no_hole(tmp_path):
    """Контроль обратного: полный `nodes/*` дыру не даёт (иначе отказ был бы безусловным)."""
    nd = nodes_dir_rows(tmp_path, ["2026-11-05", "2026-11-06", "2026-11-09"], ["2026-11-05", "2026-11-06", "2026-11-09"])
    n = nodes("2026-11-10", nodes_dir=nd, arch_end="2026-11-04")
    assert n.cfg8["d"].iloc[-1] == pd.Timestamp("2026-11-10") and len(n.k23) == len(nodes("2026-11-10").k23)


def _snap(nd):
    return IO.snapshot([nd, ROOT / "data/dre_fwd", ROOT / "data/fwd/models"])


def chk_writes_nothing(mod, tmp_path):
    nd = nodes_dir_rows(tmp_path / "n", ["2026-11-05", "2026-11-06", "2026-11-09"], ["2026-11-05", "2026-11-06", "2026-11-09"])
    before = _snap(nd)
    nodes("2026-11-10", mod=mod, nodes_dir=nd, arch_end="2026-11-04")
    assert _snap(nd) == before, "nodes_at изменил nodes_dir / data/dre_fwd / data/fwd/models"


def test_nodes_at_writes_nothing_snapshot(tmp_path):
    chk_writes_nothing(ND, tmp_path)


WRITERS = {"to_parquet", "to_csv", "write_text", "write_bytes", "open", "append_rows", "write_once", "save", "savez", "savez_compressed", "dump", "replace", "unlink",
           "mkdir", "rename", "touch", "copyfile", "copy2", "copytree", "move", "rmtree", "remove", "to_json", "to_pickle", "atomic_write"}


def test_ast_dre2_nodes_has_no_write_calls():
    tree = ast.parse((ROOT / "models_v2/s19/dre2_nodes.py").read_text(encoding="utf-8"))
    hit = [(n.lineno, getattr(n.func, "attr", getattr(n.func, "id", None))) for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", getattr(n.func, "id", None)) in WRITERS]
    assert hit == [], hit
