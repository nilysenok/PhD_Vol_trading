"""E5T / лист E4a, мутанты `dre2_mid` и `dre2_frame` (копии модулей в DRE2_MUT_DIR): w5_path без finally (№ 43/52), строка выпуска в пуле (№ 164), заглушка, θ, версия θ, gap, путь W5-G, временный файл."""
import contextlib
import functools
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dre2_helpers import ROOT, assert_caught, guard, refuses  # noqa: F401
from dre2_mid_helpers import data, month_start, run_issue, same
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as RW
from models_v2.s18 import wa_data as WD
from models_v2.s18 import wa_walk as WW
from models_v2.s19 import dre2_frame as FR
from models_v2.s19 import dre2_mid as M

N0 = None


def n_end():
    return data()["STARTS"][-1] + 3


def c_restore(m):
    orig = RL.W5G
    try:
        with contextlib.suppress(RuntimeError):
            with m.w5_path("/nonexistent/x.parquet"):
                raise RuntimeError("внутри")
        assert RL.W5G == orig, "r_loss.W5G не восстановлен после исключения (№ 43/52)"
    finally:
        RL.W5G = orig


def c_stub_refusal(m):
    f = data()["FEAT"]
    refuses(SystemExit, m.with_stub, f, f.index.max())


def c_stub_cp(m):
    f = data()["FEAT"]
    g = m.with_stub(f, f.index.max() + pd.Timedelta(days=1), 3.0)
    assert g.iloc[-1]["c"] == 1.5 and g.iloc[-1]["p"] == 1.5


@functools.lru_cache(None)
def _real_prep():
    from models_v2.s17.fwd_src import Src
    s = Src()
    return WD.prepare(s.bars("SBER", "2026-10-15"), s.index_days("2026-10-15"))


def c_theta_missing(m):
    th = M.theta_meta()
    refuses(SystemExit, m.state_from, _real_prep(), {"2026": th["2026"]}, (2026, 2027))


def c_theta_send(m):
    th = M.theta_meta()
    bad = {"2026": dict(th["2026"], s_end=th["2026"]["s_end"] + 1)}
    refuses(SystemExit, m.state_from, _real_prep(), bad, (2026,))


def c_theta_meta(m):
    ok, orig = dict(WD.read_meta(Path(WD.OUT))), WD.read_meta
    try:
        WD.read_meta = lambda p: {**ok, "code_sha256": "0" * 64}
        refuses(SystemExit, m.theta_meta)
    finally:
        WD.read_meta = orig


def c_gap(m):
    D = data()
    _, gap = m.w5_at(D["X"], D["PIT"], D["CANON"])
    ref = pd.read_csv(M.REF["gap"], comment="#")["gap_pit"].to_numpy(int)
    assert np.array_equal(ref[: len(gap)], gap[: len(ref)]), "gap не gap^PIT"


def _spy(m_assemble_owner, attr, seen):
    orig = getattr(m_assemble_owner, attr)
    setattr(m_assemble_owner, attr, lambda *a, **k: (seen.append(Path(RL.W5G)), orig(*a, **k))[1])
    return orig


def c_assemble_path(m):
    seen, o1, o2 = [], None, None
    o1, o2 = _spy(RW, "assemble", seen), _spy(WW, "assemble", seen)
    err = None
    try:
        run_issue(n_end(), 1.0, mid=m)
    except Exception as e:      # мутант с архивным W5-G на кадре иной длины падает внутри assemble — важнее, какой путь он успел прочитать
        err = e
    finally:
        RW.assemble, WW.assemble = o1, o2
    assert len(seen) >= 2 and all(p != RL.W5G and "harj_x1" not in str(p) for p in seen), "assemble читал архивный W5-G: %s" % seen
    if err is not None:
        raise err


def c_wa1_refusal(m):
    r = run_issue(n_end(), 1.0, mid=m)
    refuses(SystemExit, m.wa1_at, r["ctx"], r["state"], r["rck"], positions={r["a"]})


def c_tmp_removed(m):
    w5 = data()["W5"] if "W5" in data() else None
    w5 = pd.DataFrame({"a": [1.0]})
    d = None
    try:
        with m.w5_tmpfile(w5) as f:
            d = Path(f).parent
        assert not d.exists(), "временный каталог W5-G не удалён"
    finally:
        if d is not None:
            shutil.rmtree(d, ignore_errors=True)


def c_tmp_outside(tmp_path):
    def inner(m):
        root = tmp_path / "proj"
        (root / "data/dre_fwd").mkdir(parents=True, exist_ok=True)
        old, w5 = m.tempfile.TemporaryDirectory, pd.DataFrame({"a": [1.0]})
        m.ROOT_FAKE = root
        # мутант кладёт временный файл в `<ROOT>/data/dre_fwd`: ROOT подменён на tmp, вне которого боевой каталог не трогается
        orig_root = getattr(m, "ROOT", None)
        m.ROOT = root
        try:
            with m.w5_tmpfile(w5) as f:
                assert not Path(f).resolve().as_posix().startswith(root.resolve().as_posix()), "временный файл W5-G внутри проекта (data/dre_fwd)"
        finally:
            m.ROOT = orig_root
    return inner


def c_pool(m_frame):
    a = month_start("2026-10")
    r1, r7 = run_issue(a + 1, 1.0, frame_m=m_frame.frame_m), run_issue(a + 1, 7.0, frame_m=m_frame.frame_m)
    assert same(r1["rck"].drop(columns=["rv"]), r7["rck"].drop(columns=["rv"])), "строка выпуска влияет на rck (в пуле, № 164)"


CASES = [
    ("w5_path_no_finally", c_restore, "dre2_mid", [("    finally:\n        RL.W5G = old", "    finally:\n        pass")]),
    ("with_stub_any_t_plus", c_stub_refusal, "dre2_mid", [("if t <= feat.index.max():", "if False:")]),
    ("with_stub_c_p_not_half", c_stub_cp, "dre2_mid", [('row["c"], row["p"] = stub / 2.0, stub / 2.0', 'row["c"], row["p"] = stub, stub')]),
    ("theta_year_missing_ok", c_theta_missing, "dre2_mid", [('if str(Y) not in theta:', "if False:")]),
    ("theta_s_end_not_checked", c_theta_send, "dre2_mid", [('if theta[str(Y)]["s_end"] != s_end:', "if False:")]),
    ("theta_meta_version_ignored", c_theta_meta, "dre2_mid", [('if md.get("v") != WD.VERSION or md.get("code_sha256") != WD.code_sha():', "if False:")]),
    ("gap_real_instead_of_pit", c_gap, "dre2_mid", [('["gap_pit"].to_numpy(int)\n    return W5.walk', '["gap_real"].to_numpy(int)\n    return W5.walk')]),
    ("rck_assemble_archive_w5", c_assemble_path, "dre2_mid", [('        with w5_path(f):\n            return RW.assemble("rck", ctx, parts), ctx', '        with contextlib.nullcontext():\n            return RW.assemble("rck", ctx, parts), ctx')]),
    ("wa1_assemble_archive_w5", c_assemble_path, "dre2_mid", [("        with w5_path(f):\n            return WW.assemble(ctx, parts)", "        with contextlib.nullcontext():\n            return WW.assemble(ctx, parts)")]),
    ("wa1_without_w5_accepted", c_wa1_refusal, "dre2_mid", [("    if w5_file is None and w5 is None:", "    if False:")]),
    ("tmpdir_not_removed", c_tmp_removed, "dre2_mid", [('with tempfile.TemporaryDirectory(prefix="dre2_w5_") as d:', 'if True:\n        d = tempfile.mkdtemp(prefix="dre2_w5_")')]),
    ("issue_row_in_pool_t_plus_eq_d", c_pool, "dre2_frame", [('    x["per"] = C.period(x["t_plus"])', '    x.loc[iss, "t_plus"] = x.loc[iss, "d"]\n    x["per"] = C.period(x["t_plus"])')]),
]


@pytest.mark.parametrize("tag,check,mod,edits", CASES, ids=[c[0] for c in CASES])
def test_mid_mutant_is_caught(tag, check, mod, edits):
    assert_caught(check, mod, edits, tag)


def test_tmpfile_inside_project_dir_mutant_is_caught(tmp_path):
    n = iter(range(9))

    def run(m):
        d = tmp_path / ("t%d" % next(n))
        d.mkdir()
        c_tmp_outside(d)(m)
    assert_caught(run, "dre2_mid", [('with tempfile.TemporaryDirectory(prefix="dre2_w5_") as d:', 'with tempfile.TemporaryDirectory(prefix="dre2_w5_", dir=str(ROOT / "data/dre_fwd")) as d:')], "tmp_in_dre_fwd")
