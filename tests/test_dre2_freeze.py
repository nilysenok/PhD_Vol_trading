"""FRZT: тесты `dre2_freeze` (замыкание, состав, самопроверка, запись, читатель `load_freeze`) на синтетическом проекте и на боевом дереве (только чтение)."""
import json
import os
from pathlib import Path

import pytest

from dre2_freeze_helpers import ARTS, CLOSURE, EXCLUDED, FILES, FZ, H0, IO, KARTA_MD, NEED, OTK, R, ROOT, rooted, tmp_proj, trace  # noqa: F401
from dre2_helpers import guard, refuses  # noqa: F401


def frozen(root):
    b = FZ.build(trace=trace(root), ref_path=None)
    doc = FZ.document(b)
    p = Path(root) / "out/FREEZE_r3.json"
    FZ.write_once(p, doc)
    return b, doc, p


def load(root, p):
    return R.load_freeze(R.RunPaths(freeze=Path(p), code_root=Path(root)))


def reseal(d):
    d["sha_code"] = R.closure_sha(d["files"])
    return d


def test_static_closure_sees_function_literal_path_import_module_relative():
    with tmp_proj() as root, rooted(FZ, root):
        got = FZ.static_closure([root / "models_v2/s19/a.py", root / OTK])
        assert got == CLOSURE, sorted(got ^ CLOSURE)
        assert "lib/orphan.py" not in got and None not in got


def test_build_composition_exclusions_and_no_writes():
    with tmp_proj() as root, rooted(FZ, root):
        b = FZ.build(trace=trace(root), ref_path=None)
        assert set(b["files"]) == FILES, sorted(set(b["files"]) ^ FILES)
        assert set(b["artifacts"]) == ARTS, sorted(set(b["artifacts"]) ^ ARTS)
        assert b["excluded"] == EXCLUDED
        assert b["karta"] == (2, 1) and b["ref"] is None
        # открытое на запись (в т. ч. .py), scratchpad и системные пути не входят
        assert "lib/gen.py" not in b["files"] and "data/out.csv" not in b["artifacts"]
        assert not [p for p in b["files"] + b["artifacts"] if "scratchpad" in p or p.startswith("/") or p.startswith("data/fwd2")]


def test_scratchpad_and_written_files_not_included_even_if_read_and_written_in_s19():
    with tmp_proj() as root, rooted(FZ, root):
        (root / "data/w.bin").write_text("w")
        b = FZ.build(trace=trace(root, extra_read=[str(root / "data/w.bin")], extra_write=[str(root / "data/w.bin")]), ref_path=None)
        assert "data/w.bin" not in b["artifacts"]


@pytest.mark.parametrize("what", ["need", "ref", "karta_files", "karta_gone", "gone"])
def test_selfcheck_refuses_missing_file_from_reference_list(what):
    with tmp_proj() as root, rooted(FZ, root):
        kw = {"trace": trace(root), "ref_path": None}
        if what == "need":
            kw["trace"] = trace(root, drop=[NEED])
        elif what == "ref":
            ref = root / "closure_mine.txt"
            ref.write_text("%s lib/orphan.py\n" % H0)
            kw["ref_path"] = str(ref)
        elif what == "karta_files":
            (root / "karta.md").write_text(KARTA_MD.replace("%s lib/b.py\n" % H0, "%s lib/b.py\n%s lib/orphan.py\n" % (H0, H0)))
        elif what == "karta_gone":
            (root / "karta.md").write_text(KARTA_MD.replace("data/art.bin", "data/absent.bin"))
        else:
            (root / "lib/g.py").unlink()
        with pytest.raises(IO.Refusal) as e:
            FZ.build(**kw)
        assert "самопроверка" in str(e.value), what


def test_selfcheck_with_real_need_requires_encoders_and_x2():
    with tmp_proj() as root:
        with rooted(FZ, root, need=FZ.NEED_ART), pytest.raises(IO.Refusal) as e:
            FZ.build(trace=trace(root), ref_path=None)
        assert "tcn_w5_2018_s0.npz" in str(e.value) and "VERIFY_E ⊄ заморозки: 43" in str(e.value)     # 40 энкодеров + accepted + feat_registry + X2_DECISION


def test_honest_freeze_is_accepted_by_load_freeze_and_keys():
    with tmp_proj() as root, rooted(FZ, root):
        b, doc, p = frozen(root)
        assert doc["v"] == "dre-freeze-r3" and {"files", "artifacts", "packages", "sha_code"} <= set(doc)
        assert set(doc["packages"]) == {"python", *FZ.PKGS} and doc["sha_code"] == R.closure_sha(doc["files"])
        assert doc["files"] == {q: IO.sha_file(root / q) for q in b["files"]} and doc["artifacts"] == {q: IO.sha_file(root / q) for q in b["artifacts"]}
        assert load(root, p) == (doc["sha_code"], IO.sha_file(p))
        assert json.loads(p.read_text(encoding="utf-8")) == doc


TAMPER = {
    "sha_file": lambda d: d["files"].update({"lib/b.py": H0}),
    "sha_art": lambda d: d["artifacts"].update({"data/art.bin": H0}),
    "no_otkrytie": lambda d: d["files"].pop(OTK),
    "no_s19_module": lambda d: d["files"].pop("models_v2/s19/a.py"),
    "no_freeze_tool": lambda d: d["files"].pop("models_v2/s19/dre2_freeze.py"),
    "foreign_numpy": lambda d: d["packages"].update({"numpy": "0.0.1"}),
    "foreign_python": lambda d: d["packages"].update({"python": "2.7.18"}),
    "no_packages": lambda d: d.pop("packages"),
    "file_absent_on_disk": lambda d: d["files"].update({"lib/nope.py": H0}),
    "art_absent_on_disk": lambda d: d["artifacts"].update({"data/nope.bin": H0}),
}


@pytest.mark.parametrize("name", sorted(TAMPER))
def test_load_freeze_refuses_tampered_document(name):
    with tmp_proj() as root, rooted(FZ, root):
        _, doc, p = frozen(root)
        TAMPER[name](doc)
        q = Path(root) / "out/T.json"
        q.write_text(json.dumps(reseal(doc)), encoding="utf-8")        # sha_code согласован: сработать обязана именно подмена
        refuses(IO.Refusal, load, root, q)


def test_load_freeze_refuses_foreign_sha_code_and_missing_file():
    with tmp_proj() as root, rooted(FZ, root):
        _, doc, p = frozen(root)
        doc["sha_code"] = H0
        q = Path(root) / "out/T.json"
        q.write_text(json.dumps(doc), encoding="utf-8")
        refuses(IO.Refusal, load, root, q)
        refuses(IO.Refusal, load, root, Path(root) / "out/absent.json")


@pytest.mark.parametrize("name", ["file_bytes", "art_bytes", "file_deleted", "new_s19_module"])
def test_load_freeze_refuses_change_on_disk_after_freeze(name):
    with tmp_proj() as root, rooted(FZ, root):
        _, _, p = frozen(root)
        assert load(root, p)
        if name == "file_bytes":
            (root / "lib/b.py").write_text("B = 2\n")
        elif name == "art_bytes":
            (root / "data/art.bin").write_text("art2")
        elif name == "file_deleted":
            (root / "lib/c.py").unlink()
        else:
            (root / "models_v2/s19/new.py").write_text("N = 1\n")
        refuses(IO.Refusal, load, root, p)


def test_write_once_atomic_and_refuses_overwrite(tmp_path):
    f, doc = tmp_path / "sub/F.json", {"v": "x", "files": {}}
    seen, real = {}, os.link

    def spy(src, dst):
        seen["dst_exists"], seen["tmp_complete"] = Path(dst).exists(), json.loads(Path(src).read_text()) == doc
        return real(src, dst)
    os.link = spy
    try:
        sha = FZ.write_once(f, doc)
    finally:
        os.link = real
    assert seen == {"dst_exists": False, "tmp_complete": True} and sha == IO.sha_file(f)
    assert [p.name for p in f.parent.iterdir()] == ["F.json"]
    refuses(IO.Refusal, FZ.write_once, f, {"other": 1})
    assert IO.sha_file(f) == sha and [p.name for p in f.parent.iterdir()] == ["F.json"]
    g = tmp_path / "G.json"
    os.link = lambda s, d: (Path(d).write_text("race"), real(s, d))[1]      # путь занят между exists() и link()
    try:
        refuses(IO.Refusal, FZ.write_once, g, doc)
    finally:
        os.link = real
    assert g.read_text() == "race" and [p.name for p in tmp_path.iterdir() if p.is_file()] == ["G.json"]


def test_cli_write_refuses_existing_before_trace_plan_and_write_work(tmp_path, monkeypatch, capsys):
    called, real_build = [], FZ.build
    with tmp_proj() as root, rooted(FZ, root):
        monkeypatch.setattr(FZ, "build", lambda ref_path=None: called.append(1))
        ex = tmp_path / "E.json"
        ex.write_text("keep")
        refuses(IO.Refusal, FZ.main, ["--write", str(ex)])
        assert not called and ex.read_text() == "keep"
        assert FZ.main([]) == 2
        b = real_build(trace=trace(root), ref_path=None)
        monkeypatch.setattr(FZ, "build", lambda ref_path=None: b)
        before = sorted(p.name for p in tmp_path.iterdir())
        assert FZ.main(["--plan"]) == 0 and "самопроверка: ok" in capsys.readouterr().out
        assert sorted(p.name for p in tmp_path.iterdir()) == before
        out = tmp_path / "N.json"
        assert FZ.main(["--write", str(out)]) == 0 and load(root, out)


def test_real_tree_static_part_and_reference_files_exist():
    s19 = {FZ._rel(p) for p in (ROOT / "models_v2/s19").glob("*.py")}
    st = FZ.static_closure([ROOT / p for p in s19 | {OTK}])
    assert None not in st and s19 | {OTK} <= st and "models_v2/s19/dre2_freeze.py" in s19
    assert not [p for p in st if not (ROOT / p).is_file()]
    kc, ka = FZ.karta()
    assert kc and ka and not [p for p in kc | ka | set(FZ.NEED_ART) if not (ROOT / p).is_file()]
    assert len(FZ.NEED_ART) == 43 and not (ROOT / "docs/otchety/harj_struct/DRE/FREEZE_r3.json").exists()
