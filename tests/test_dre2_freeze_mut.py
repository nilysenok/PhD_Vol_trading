"""FRZT: мутанты `dre2_freeze` (копии в scratchpad/frzt): проверка проходит на боевом модуле и падает на копии."""
import tempfile
from pathlib import Path

import pytest

from dre2_freeze_helpers import ARTS, CLOSURE, EXCLUDED, FILES, H0, IO, NEED, OTK, R, rooted, strict, tmp_proj, trace  # noqa: F401
from dre2_helpers import assert_caught, guard, mutant, refuses  # noqa: F401
from test_dre2_freeze_trace import c_run_trace, c_trace

PKGS = {"python", "numpy", "pandas", "scipy", "torch", "xgboost", "lightgbm"}
EX = '    if p.exists():\n        raise IO.Refusal("заморозка уже записана, перезапись запрещена: %s" % p)\n'
NEED43 = ["data/regen/harj_hybrid_v7/stageA/tcn_w5_%d_s%d.npz" % (y, s) for y in range(2018, 2026) for s in range(5)] + [
    "data/regen/v2_sber_h1_deep_v1/b2/accepted.json", "data/regen/xgb_lgbm_full_v1/lightgbm/B/feat_registry.json", "docs/otchety/xgb_lgbm_full_v1/xgboost/X2_DECISION.json"]


@strict
def c_static(M):
    with tmp_proj() as root, rooted(M, root):
        got = M.static_closure([root / "models_v2/s19/a.py", root / OTK])
        assert got == CLOSURE, sorted(got ^ CLOSURE)


@strict
def c_build(M):
    with tmp_proj() as root, rooted(M, root):
        b = M.build(trace=trace(root), ref_path=None)
        assert set(b["files"]) == FILES and set(b["artifacts"]) == ARTS and b["excluded"] == EXCLUDED, (sorted(set(b["files"]) ^ FILES), sorted(set(b["artifacts"]) ^ ARTS), b["excluded"])
        assert set(M.build(trace=trace(root, drop=["data/art.bin"]), ref_path=None)["artifacts"]) == ARTS      # артефакт карты входит, даже если прогон его не открыл


@strict
def c_selfcheck(M):
    with tmp_proj() as root, rooted(M, root):
        F, A, kc, ka = set(FILES), set(ARTS), {"models_v2/s19/a.py", "lib/b.py"}, {"data/art.bin"}
        assert M.selfcheck(F, A, kc, ka, None) == []
        for args in ((F - {"lib/b.py"}, A, kc, ka, None), (F, A, kc | {"lib/orphan.py"}, ka, None), (F, A, kc, ka, {"lib/orphan.py"}), (F, A - ka, kc, ka, None),
                     (F, A - {NEED}, kc, ka, None), (F | {"lib/nope.py"}, A, kc, ka, None), (F, A | {"data/nope.bin"}, kc, ka, None)):
            assert M.selfcheck(*args), sorted(set(args[0]) ^ F)[:2]


@strict
def c_doc(M):
    with tmp_proj() as root, rooted(M, root):
        b = M.build(trace=trace(root), ref_path=None)
        doc = M.document(b)
        assert doc["v"] == "dre-freeze-r3" and set(doc["packages"]) == PKGS and doc["sha_code"] == R.closure_sha(doc["files"])
        assert doc["files"] == {q: IO.sha_file(root / q) for q in b["files"]} and doc["artifacts"] == {q: IO.sha_file(root / q) for q in b["artifacts"]}
        p = root / "out/F.json"
        M.write_once(p, doc)
        assert R.load_freeze(R.RunPaths(freeze=p, code_root=root)) == (doc["sha_code"], IO.sha_file(p))


@strict
def c_need(M):
    assert list(M.NEED_ART) == NEED43


@strict
def c_write(M):
    import json
    import os
    with tempfile.TemporaryDirectory() as td:
        d, doc, real, seen = Path(td), {"v": "x"}, os.link, {}
        f = d / "s/F.json"

        def spy(a, b):
            seen["dst_exists"], seen["tmp_complete"] = Path(b).exists(), json.loads(Path(a).read_text()) == doc
            return real(a, b)
        os.link = spy
        try:
            sha = M.write_once(f, doc)
        finally:
            os.link = real
        assert seen == {"dst_exists": False, "tmp_complete": True} and sha == IO.sha_file(f) and [p.name for p in f.parent.iterdir()] == ["F.json"]
        refuses(IO.Refusal, M.write_once, f, {"o": 1})
        assert IO.sha_file(f) == sha and [p.name for p in f.parent.iterdir()] == ["F.json"]
        g = d / "G.json"
        os.link = lambda a, b: (Path(b).write_text("race"), real(a, b))[1]
        try:
            refuses(IO.Refusal, M.write_once, g, doc)
        finally:
            os.link = real
        assert g.read_text() == "race" and [p.name for p in d.iterdir() if p.is_file()] == ["G.json"]


@strict
def c_cli(M):
    with tmp_proj() as root, rooted(M, root), tempfile.TemporaryDirectory() as td:
        ex, orig = Path(td) / "E.json", M.build
        ex.write_text("keep")

        def boom(ref_path=None):
            raise AssertionError("build вызван до отказа")
        M.build = boom
        try:
            refuses(IO.Refusal, M.main, ["--write", str(ex)])
        finally:
            M.build = orig
        assert ex.read_text() == "keep" and M.main([]) == 2


EXC = 'EXCL = ("data/fwd2/", "data/dre_fwd/", "docs/otchety/harj_struct/DRE/FREEZE_r3.json")'
OKL = "ok = lambda r: r not in written and not r.startswith(EXCL)"
MUTS = [
    ("walk_top_only", c_static, [("for n in ast.walk(tree):", "for n in tree.body:")]),
    ("literal_path", c_static, [('n.value.endswith(".py")', 'n.value.endswith(".pyx")')]),
    ("import_module", c_static, [('== "import_module"', '== "import_modulex"')]),
    ("relative", c_static, [("list(pkg[:len(pkg) - (n.level - 1)] if n.level else ())", "[]")]),
    ("from_submodule", c_static, [('mods.update(base + "." + a.name for a in n.names)', "pass")]),
    ("no_init", c_static, [('if (b / "__init__.py").is_file():', "if False:")]),
    ("no_static", c_build, [("files = static_closure([ROOT / p for p in s19 | {OTK}]) | s19", "files = s19")]),
    ("written_ok", c_build, [(OKL, "ok = lambda r: not r.startswith(EXCL)")]),
    ("excl_ignored", c_build, [(OKL, "ok = lambda r: r not in written")]),
    ("excl_fwd2", c_build, [(EXC, EXC.replace('"data/fwd2/", ', ""))]),
    ("excl_dre_fwd", c_build, [(EXC, EXC.replace('"data/dre_fwd/", ', ""))]),
    ("excl_freeze", c_build, [(EXC, EXC.replace(', "docs/otchety/harj_struct/DRE/FREEZE_r3.json"', ""))]),
    ("no_karta_arts", c_build, [("    arts |= ka\n", "    pass\n")]),
    ("py_in_arts", c_build, [('if not r.endswith(".py") and ok(r)}\n    ref', "if ok(r)}\n    ref")]),
    ("sc_karta", c_selfcheck, [('("замыкание карты", kc, files)', '("замыкание карты", set(), files)')]),
    ("sc_ref", c_selfcheck, [('("closure_mine проверяющего", ref, files)', '("closure_mine проверяющего", None, files)')]),
    ("sc_ka", c_selfcheck, [('("артефакты карты", ka, arts)', '("артефакты карты", set(), arts)')]),
    ("sc_need", c_selfcheck, [('("артефакты VERIFY_E", set(need), arts)', '("артефакты VERIFY_E", set(), arts)')]),
    ("sc_gone", c_selfcheck, [("gone = sorted(p for p in files | arts if not (ROOT / p).is_file())", "gone = []")]),
    ("doc_sha_code", c_doc, [('"sha_code": closure_sha(files)', '"sha_code": closure_sha({})')]),
    ("doc_v", c_doc, [('return {"v": "dre-freeze-r3"', 'return {"v": "dre-freeze-r2"')]),
    ("doc_packages", c_doc, [('"packages": packages(),', '"packages": {},')]),
    ("doc_art_sha", c_doc, [('"artifacts": {p: IO.sha_file(ROOT / p) for p in b["artifacts"]}', '"artifacts": {p: "0" * 64 for p in b["artifacts"]}')]),
    ("doc_file_sha", c_doc, [('files = {p: IO.sha_file(ROOT / p) for p in b["files"]}', 'files = {p: "0" * 64 for p in b["files"]}')]),
    ("pkg_no_python", c_doc, [('{"python": platform.python_version(), **{n: im.version(n) for n in PKGS}}', "{n: im.version(n) for n in PKGS}")]),
    ("pkg_no_torch", c_doc, [('PKGS = ("numpy", "pandas", "scipy", "torch", "xgboost", "lightgbm")', 'PKGS = ("numpy", "pandas", "scipy", "xgboost", "lightgbm")')]),
    ("need_range", c_need, [("for y in range(2018, 2026)", "for y in range(2018, 2025)")]),
    ("overwrite", c_write, [("os.link(tmp, p)", "os.replace(tmp, p)"), (EX, "")]),
    ("non_atomic", c_write, [("os.link(tmp, p)", 'p.write_text(tmp.read_text(encoding="utf-8"), encoding="utf-8")')]),
    ("tmp_left", c_write, [("        tmp.unlink()", "        pass")]),
    ("race_silent", c_write, [('raise IO.Refusal("заморозка уже записана, перезапись запрещена: %s" % p) from None', "pass")]),
    ("sha_wrong", c_write, [("    return IO.sha_file(p)", '    return "0" * 64')]),
    ("cli_check_late", c_cli, [("if a.write and Path(a.write).exists():", "if False:")]),
    ("trace_append", c_trace, [('any(c in mode for c in "wax+")', 'any(c in mode for c in "wx+")')]),
    ("trace_rdwr", c_trace, [("os.O_WRONLY | os.O_RDWR | os.O_CREAT", "os.O_WRONLY | os.O_CREAT")]),
    ("trace_no_modules", c_trace, [("    read |= {m.__file__", "    _ = {m.__file__")]),
    ("run_rc_ignored", c_run_trace, [('if tr["rc"]:', "if False:")]),
    ("run_child_fail_ignored", c_run_trace, [("if r.returncode or not tmp.exists():", "if not tmp.exists():")]),
]


@pytest.mark.parametrize("tag,check,edits", MUTS, ids=[m[0] for m in MUTS])
def test_mutant_is_caught(tag, check, edits):
    assert_caught(check, "dre2_freeze", edits, tag)


def test_exists_check_alone_is_equivalent_overwrite_still_refused_by_link():
    """Снятие одной `p.exists()` — эквивалентный мутант: жёсткая ссылка не перезаписывает (вторая линия защиты)."""
    with mutant("dre2_freeze", [(EX, "")], "exists_only") as M:
        c_write(M)


@pytest.mark.xfail(strict=True, reason="ограничение: путь из частей (`Path('lib') / 'g.py'`) и `__import__` статическое замыкание не видит; закрывает только трасса, если код исполнен в --check-arx")
def test_static_closure_misses_path_built_from_parts():
    from dre2_freeze_helpers import FZ
    with tmp_proj() as root, rooted(FZ, root):
        (root / "models_v2/s19/a.py").write_text("from pathlib import Path\nP = Path('lib') / 'g.py'\n__import__('lib.g')\n")
        assert "lib/g.py" in FZ.static_closure([root / "models_v2/s19/a.py"])
