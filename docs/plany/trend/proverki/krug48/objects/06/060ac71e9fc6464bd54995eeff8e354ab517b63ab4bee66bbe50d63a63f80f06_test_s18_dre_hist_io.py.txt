"""Тестировщик HT, G6: `write` / `check` / CLI на tmp-корне (боевые выходы и CHECKPOINT не трогаются; `compute` подменён готовым `res`).
Мутанты: `--check` пишет, запись до проверки (частичная запись при отказе), повторная запись иным содержимым не отказывает, CHECKPOINT/ALL_TRIALS не охраняются."""
import pytest

import s18_dre_helpers as X

HM = X.HM
NAMES = ("DRE_HIST_T1.csv", "DRE_HIST_T2.csv", "DRE_HIST_T3.csv", "DRE_HIST.md")


@pytest.fixture
def env(tmp_path, monkeypatch):
    ps = X.fake_ps(tmp_path)
    res = X.build_res(tmp_path)
    monkeypatch.setattr(HM, "compute", lambda p=None: res)
    out = tmp_path / HM.OUT
    out.mkdir(parents=True)
    return ps, res, out, tmp_path


def guard(ps):
    return X.snap([ps.ckpt, ps.trials])


def test_write_creates_four_files_equal_texts_and_guards_untouched(env):
    ps, res, out, root = env
    g = guard(ps)
    HM.write(ps)
    assert sorted(p.name for p in out.iterdir()) == sorted(NAMES) and not list(out.glob("*.tmp"))
    for k, s in HM.texts(res).items():
        assert (out / k).read_text(encoding="utf-8") == s
    assert guard(ps) == g


def test_second_write_same_content_changes_nothing(env):
    ps, res, out, _ = env
    HM.write(ps)
    s = X.snap(out.iterdir())
    HM.write(ps)
    assert X.snap(out.iterdir()) == s


def test_rewrite_with_other_content_is_refused_before_any_write(env):
    ps, res, out, _ = env
    HM.write(ps)
    (out / "DRE_HIST_T3.csv").write_text("подмена\n", encoding="utf-8")
    (out / "DRE_HIST_T2.csv").unlink()
    (out / "DRE_HIST.md").unlink()
    before = X.snap(out.iterdir())
    with pytest.raises(SystemExit):
        HM.write(ps)
    assert X.snap(out.iterdir()) == before and not (out / "DRE_HIST_T2.csv").exists() and not (out / "DRE_HIST.md").exists()


def test_stale_file_listed_first_in_order_blocks_all(env):
    """Подменён ПЕРВЫЙ по порядку записи файл (T1): остальные отсутствуют — не должны появиться."""
    ps, res, out, _ = env
    (out / "DRE_HIST_T1.csv").write_text("иное\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        HM.write(ps)
    assert [p.name for p in out.iterdir()] == ["DRE_HIST_T1.csv"]


def test_compute_failure_means_no_write(env, monkeypatch):
    ps, res, out, _ = env

    def boom(p=None):
        raise SystemExit("сверка с W15: расхождение")
    monkeypatch.setattr(HM, "compute", boom)
    with pytest.raises(SystemExit):
        HM.write(ps)
    assert list(out.iterdir()) == []


def test_checkpoint_changed_during_compute_means_no_write(env, monkeypatch):
    ps, res, out, _ = env

    def sneaky(p=None):
        ps.ckpt.write_text('{"x": 1}', encoding="utf-8")
        return res
    monkeypatch.setattr(HM, "compute", sneaky)
    with pytest.raises(SystemExit):
        HM.write(ps)
    assert list(out.iterdir()) == []


def test_trials_changed_during_compute_means_no_write(env, monkeypatch):
    ps, res, out, _ = env

    def sneaky(p=None):
        ps.trials.write_text("id,n\ny,2\n", encoding="utf-8")
        return res
    monkeypatch.setattr(HM, "compute", sneaky)
    with pytest.raises(SystemExit):
        HM.write(ps)
    assert list(out.iterdir()) == []


def test_check_clean_after_write_and_reads_only(env):
    ps, res, out, root = env
    HM.write(ps)
    s, g = X.snap(out.iterdir()), guard(ps)
    assert HM.check(ps) == [] and X.snap(out.iterdir()) == s and guard(ps) == g


def test_check_reports_missing_and_does_not_create(env):
    ps, res, out, _ = env
    bad = HM.check(ps)
    assert len(bad) == 4 and all("файл ≠ пересчёту" in b for b in bad) and list(out.iterdir()) == []


@pytest.mark.parametrize("name", NAMES)
def test_check_catches_substituted_number_and_leaves_file_alone(env, name):
    ps, res, out, _ = env
    HM.write(ps)
    p = out / name
    p.write_text(p.read_text(encoding="utf-8").replace("1", "7", 1) if "1" in p.read_text(encoding="utf-8") else "x", encoding="utf-8")
    s = X.snap(out.iterdir())
    bad = HM.check(ps)
    assert len(bad) == 1 and bad[0].startswith(name) and X.snap(out.iterdir()) == s     # проверка не «чинит» файл


def test_check_catches_checkpoint_changed_during_recompute(env, monkeypatch):
    ps, res, out, _ = env
    HM.write(ps)

    def sneaky(p=None):
        ps.ckpt.write_text('{"x": 2}', encoding="utf-8")
        return res
    monkeypatch.setattr(HM, "compute", sneaky)
    assert any("CHECKPOINT/ALL_TRIALS изменились" in b for b in HM.check(ps))


def test_check_does_not_write_anywhere_on_failure_path(env, tmp_path):
    ps, res, out, root = env
    before = X.snap(p for p in root.rglob("*"))
    HM.check(ps)
    assert X.snap(p for p in root.rglob("*")) == before and sorted(p.name for p in root.rglob("*") if p.is_file() and p.suffix == ".tmp") == []


def test_cli_dispatch_rc_and_messages(env, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(HM, "write", lambda ps=None: calls.append("w") or env[1])
    monkeypatch.setattr(HM, "check", lambda ps=None: calls.append("c") or [])
    assert HM.main(["--check"]) == 0 and calls == ["c"] and "OK" in capsys.readouterr().out
    assert HM.main(["--write"]) == 0 and calls == ["c", "w"] and "записано" in capsys.readouterr().out
    monkeypatch.setattr(HM, "check", lambda ps=None: ["DRE_HIST_T1.csv: файл ≠ пересчёту"])
    assert HM.main(["--check"]) == 1 and "T1" in capsys.readouterr().out
    assert HM.main([]) == 2 and HM.main(["--write", "--check"]) == 2 and calls.count("w") == 1
