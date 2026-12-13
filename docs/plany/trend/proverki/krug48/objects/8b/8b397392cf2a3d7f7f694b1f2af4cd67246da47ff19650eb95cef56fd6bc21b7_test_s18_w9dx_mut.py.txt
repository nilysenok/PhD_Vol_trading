"""W9-DX, тестировщик DX-T: мутанты `w9dx_tab.py`, `w9dx_doc.py`, `w9dx.py` — копии модуля в tmp_path с подложенной правкой (боевые файлы и каталог выходов не трогаются; `--check` мутанта идёт в копии выходов).
Каждый мутант обязан ронять свой killer (AssertionError / SystemExit); `test_honest` — те же killer на боевых модулях проходят. Якорь правки обязан встречаться ровно один раз."""
from __future__ import annotations

import hashlib
import importlib.util
import shutil

import pytest

import test_s18_w9dx_doc as DT
import test_s18_w9dx_syn as SY
from models_v2.s18 import w9dx as W
from models_v2.s18 import w9dx_doc as DOC
from models_v2.s18 import w9dx_tab as TB

REL = {"tab": "models_v2/s18/w9dx_tab.py", "doc": "models_v2/s18/w9dx_doc.py", "main": "models_v2/s18/w9dx.py"}


def load_mut(rel: str, edits: list, tmp, name: str):
    src = (W.ROOT / rel).read_text(encoding="utf-8")
    for old, new in edits:
        assert src.count(old) == 1, "якорь мутанта %s не найден ровно один раз: %r" % (name, old)
        src = src.replace(old, new)
    p = tmp / (name + ".py")
    p.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("mut_" + name, p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def snap(d) -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.glob("*"))}


def sandbox(m, tmp, L, tamper: bool):
    out = tmp / ("out_t" if tamper else "out")
    shutil.copytree(W.OUT, out)
    if tamper:
        f = out / "DX_TABLE.csv"
        f.write_text(f.read_text(encoding="utf-8").replace("W8-U1,", "W8-U1,9", 1), encoding="utf-8")
    m.OUT, m.REPORT, m.load = out, out / "REPORT.md", lambda: L
    return out


def k_check(m, tmp, S):
    """`--check` на копии: чистая копия — rc 0 и sha каталога не меняется; подмена числа в DX_TABLE — rc 1."""
    clean = sandbox(m, tmp, S["real"], False)
    b = snap(clean)
    assert m.main(["--check"]) == 0 and snap(clean) == b, "--check на чистой копии: rc ≠ 0 или каталог изменён"
    bad = sandbox(m, tmp, S["real"], True)
    assert m.main(["--check"]) == 1, "--check не заметил подмены числа в DX_TABLE"


KILL = {
    "years": lambda m, t, S: SY.chk_years(m, S["L"]), "ttable": lambda m, t, S: SY.chk_ttable(m, S["L"]), "month": lambda m, t, S: SY.chk_month(m, S["L"]),
    "ter": lambda m, t, S: SY.chk_ter(m, S["L"]), "clip": lambda m, t, S: SY.chk_clip(m, S["L"]), "nw": lambda m, t, S: SY.chk_nw(m), "pit": lambda m, t, S: SY.chk_pit(m),
    "state": lambda m, t, S: DT.chk_state(m, TB, S["L"]), "shape": lambda m, t, S: DT.chk_shape(m, S["L"]),
    "report": lambda m, t, S: DT.chk_report(m.render(S["out"], W.STATUS), S["out"]), "check": k_check,
}
TARGET = {"years": "tab", "ttable": "tab", "month": "tab", "ter": "tab", "clip": "tab", "nw": "tab", "pit": "tab", "state": "doc", "shape": "doc", "report": "doc", "check": "main"}
MUT = {
    "T1_dropped_date_year2026": ("years", [("float((lh[m] - lb[m]).sum()) / (n * float(lb.mean()))", "float((lh[m][1:] - lb[m][1:]).sum()) / (n * float(lb.mean()))")]),
    "T2_dropped_date_month": ("month", [("contrib_pp=100.0 * float(dl[sel].sum()) / (n * qb)", "contrib_pp=100.0 * float(dl[sel][1:].sum()) / (n * qb)")]),
    "T3_sign_delta_abs": ("ttable", [('delta_abs=r["qlike_h"] - r["qlike_b"]', 'delta_abs=r["qlike_b"] - r["qlike_h"]')]),
    "T4_sign_day": ("ttable", [("d, qb = ls[U] - ls[b], float(ls[b].mean())", "d, qb = ls[b] - ls[U], float(ls[b].mean())")]),
    "T5_sign_delta_abs_years": ("years", [('y["delta_abs"] = y["q_series"] - y["q_base"]', 'y["delta_abs"] = y["q_base"] - y["q_series"]')]),
    "T6_pit_whole_sample": ("pit", [("h = x[: t + 1][np.isfinite(x[: t + 1])]", "h = x[np.isfinite(x)]")]),
    "T7_pit_one_step_lookahead": ("pit", [("h = x[: t + 1][np.isfinite(x[: t + 1])]", "h = x[: t + 2][np.isfinite(x[: t + 2])]")]),
    "T9_p_direction_swapped_in_years": ("years", [("ls[r.base][mk[r.period]], ls[r.series][mk[r.period]]", "ls[r.series][mk[r.period]], ls[r.base][mk[r.period]]")]),
    "T10_wo_row_reversed": ("ttable", [('AT._row("wo", "M-0224", "", U, b, ls, tp, ~day)', 'AT._row("wo", "M-0224", "", b, U, ls, tp, ~day)')]),
    "T11_p_is_one_minus_p": ("ttable", [('p_dm=r["p_dm"]', 'p_dm=1.0 - r["p_dm"]')]),
    "T12_nw_lag_ignored": ("nw", [("float(g[k:] @ g[:-k]) for k in range(1, lag + 1))", "float(g[k:] @ g[:-k]) for k in range(1, 1))")]),
    "T13_clipq_inactive_in_without": ("clip", [('("без обрезки", act & ~fl)', '("без обрезки", ~fl)')]),
    "T14_clip_freq_inactive_counted": ("clip", [("a = (key == k) & act", "a = (key == k)")]),
    "T15_ter_sign_inverted": ("ter", [('np.where(m["delta_M"].fillna(0) < 0, 1, 2)', 'np.where(m["delta_M"].fillna(0) > 0, 1, 2)')]),
    "T16_ter_signed_not_abs": ("ter", [('retro_group(m.loc[a, "delta_M"].abs().to_numpy())', 'retro_group(m.loc[a, "delta_M"].to_numpy())')]),
    "T17_month_constancy_check_off": ("month", [("if bad[a].any():", "if False:")]),
    "D1_state_a_retro": ("state", [('sa = pit_group(np.log(L["FA"]))', 'sa = retro_group(np.log(L["FA"]), 3)')]),
    "D2_state_g_leak_current_rv": ("state", [("np.log(rv[k - 20:k].mean())", "np.log(rv[k - 19:k + 1].mean())")]),
    "D3_state_b_retro": ("state", [('sb = pit_group(m["delta_M"].abs().to_numpy(), 3, 12)[mi]', 'sb = retro_group(m["delta_M"].abs().to_numpy(), 3)[mi]')]),
    "D4_state_v_current_month": ("state", [('prev = np.r_[np.nan, (m["n_hclip"] / m["n_rows"].where(m["n_rows"] > 0)).to_numpy(float)[:-1]]', 'prev = (m["n_hclip"] / m["n_rows"].where(m["n_rows"] > 0)).to_numpy(float)')]),
    "D5_shape_pit_column_retro": ("shape", [('("PIT (≤ d)", pit_group(x, k))', '("PIT (≤ d)", retro_group(x, k))')]),
    "D6_shape_residual_sign": ("shape", [('np.log(L["rv"] / L["F"][U])', 'np.log(L["F"][U] / L["rv"])')]),
    "D8_report_number_substituted": ("report", [("п.п. Вклады лет c_y, п.п.:\\n\" % day", "п.п. Вклады лет c_y, п.п.:\\n\" % (day * 1.01)")]),
    "D9_report_note_dropped_section3": ("report", [("Пометка: **%s**. PIT", "Пометка: **%.0s**. PIT")]),
    "W1_check_writes_a_file": ("check", [("        ro = dir_sha(OUT) == before\n", "        (OUT / 'stray.txt').write_text('x')\n        ro = dir_sha(OUT) == before\n")]),
    "W2_check_ignores_stale_tables": ("check", [('bad = [k for k, df in out.items() if not (OUT / (k + ".csv")).exists() or IO.file_body(OUT / (k + ".csv")) != IO.body(df)]', "bad = []")]),
}


@pytest.fixture(scope="module")
def S():
    L = SY.make_L(2)
    return dict(L=L, out=W.build(L), real=W.load())


def mod(kind: str, edits: list, tmp, name: str):
    if not edits:
        return {"tab": TB, "doc": DOC, "main": W}[kind]
    return load_mut(REL[kind], edits, tmp, "m_" + name)


@pytest.mark.parametrize("kill", sorted(KILL))
def test_honest(kill, S, tmp_path):
    KILL[kill](mod(TARGET[kill], [], tmp_path, kill) if kill != "check" else load_mut(REL["main"], [], tmp_path, "honest"), tmp_path, S)


@pytest.mark.parametrize("mid", sorted(MUT))
def test_mutant_caught(mid, S, tmp_path):
    kill, edits = MUT[mid]
    m = mod(TARGET[kill], edits, tmp_path, mid)
    with pytest.raises((AssertionError, SystemExit)):
        KILL[kill](m, tmp_path, S)
