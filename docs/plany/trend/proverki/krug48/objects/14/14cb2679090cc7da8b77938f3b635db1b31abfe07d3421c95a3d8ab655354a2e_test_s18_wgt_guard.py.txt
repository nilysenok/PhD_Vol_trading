"""W13-GT, тестировщик: сам сторож боевых артефактов GT (mutations.md № 204 г). Боевые файлы не трогаются: мутанты — на tmp-копиях (пути `gt`/`out` подменены)."""
import shutil

import pytest

import s18_wgt_helpers as H


@pytest.fixture
def tree(tmp_path):
    gt, out = tmp_path / "GT", tmp_path / "W13" / "GT"
    gt.mkdir()
    for n in H.GUARDED:
        shutil.copy(H.REAL_GT / n, gt / n)
    return gt, out, H.snapshot(gt)


def test_honest_tree_clean_and_real_tree_unchanged():
    assert H.violations() == []
    assert H.snapshot() == H.SNAP == H.COMMITTED


def test_committed_equals_declared_prefixes():
    assert [H.COMMITTED[n][:8] for n in ("FREEZE.json", "ADMIT.json", "ADMIT.lock")] == ["37e4fa06", "89d37f2d", "2d1a142e"]


def test_copy_clean(tree):
    gt, out, snap = tree
    assert H.violations(gt, out, snap) == []


def test_mutant_admit_changed_caught(tree):
    gt, out, snap = tree
    (gt / "ADMIT.json").write_bytes((gt / "ADMIT.json").read_bytes() + b" ")
    bad = H.violations(gt, out, snap)
    assert bad and all("ADMIT.json" in b for b in bad)


def test_mutant_file_deleted_caught(tree):
    gt, out, snap = tree
    (gt / "ADMIT.lock").unlink()
    assert any("ADMIT.lock" in b for b in H.violations(gt, out, snap))


def test_mutant_file_created_caught(tree):
    gt, out, _ = tree
    (gt / "FREEZE.json").unlink()
    snap = H.snapshot(gt)               # снимок «до»: файла нет
    (gt / "FREEZE.json").write_text("{}", encoding="utf-8")
    assert any("FREEZE.json" in b for b in H.violations(gt, out, snap))


def test_mutant_out_dir_created_caught(tree):
    gt, out, snap = tree
    out.mkdir(parents=True)
    assert any("W13" in b for b in H.violations(gt, out, snap))


def test_replaced_before_run_caught_by_commit_sha(tree):
    gt, out, _ = tree
    (gt / "FREEZE.json").write_text("{}", encoding="utf-8")
    snap = H.snapshot(gt)               # снимок уже подменён — сверка с коммитом всё равно падает
    bad = H.violations(gt, out, snap)
    assert bad and all("закоммиченному" in b and "FREEZE.json" in b for b in bad)


def test_old_rule_files_absent_fails_on_current_tree():
    """Причина правки: прежнее правило «боевых файлов нет» на дереве после допуска краснеет."""
    old = [p for p in (H.REAL_GT / "FREEZE.json", H.REAL_GT / "ADMIT.json", H.REAL_GT / "ADMIT.lock", H.REAL_OUT) if p.exists()]
    assert len(old) == 3
