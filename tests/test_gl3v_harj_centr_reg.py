"""HARJ-CENTR, T10: `--reg` отказывает при незакоммиченной или изменённой карточке (временный git-репозиторий): `KARTOCHKA.md`, `SETKA.json`, `KLETKI.csv` обязаны быть в HEAD без изменений. Отказ — ДО записи: реестр пуст.
Успех пишет sha карточки, кода и параметров и ВСЕ пары (id, h) и (id.T2019, h); повтор — «уже выполнена»; изменение карточки после записи sha — отказ; частичная регистрация невозможна. Мутант: проверка git снята."""
from __future__ import annotations

from models_v2.gl3v.harj_centr import ct_reestr as RE, ct_reg as R, ct_spec as S
from tests.test_gl3v_harj_centr_kit import git, killed_assert, load_mutant, make_circle, must_raise

RG = "models_v2.gl3v.harj_centr.ct_reg"


def test_registers_every_pair_with_shas(tmp_path, monkeypatch):
    cells, d = make_circle(monkeypatch, tmp_path)
    out = R.cmd_reg(12)
    rows = RE.read()
    assert len(cells) == 2 and len(rows) == 2 * 3 * len(cells) and "зарегистрировано пар: 12" in out[0]
    assert {(r["id"], r["h"]) for r in rows} == {(i, str(h)) for i, h in S.pairs(cells)}
    assert all(r["kind"] == "reg" and r["card_sha"] == S.card_sha(12) and r["code_sha"] == S.code_sha() and len(r["params_sha"]) == 64 and r["krug"] == "12" for r in rows)
    assert (d / "KARTA.json").exists() and R.check(12, cells) == []
    assert R.cmd_reg(12) == ["регистрация уже выполнена"] and len(RE.read()) == len(rows)


def test_refused_when_card_not_committed(tmp_path, monkeypatch):
    make_circle(monkeypatch, tmp_path, commit=False)
    must_raise(SystemExit, R.cmd_reg, 12)
    assert RE.read() == []


def test_refused_when_card_only_staged(tmp_path, monkeypatch):
    make_circle(monkeypatch, tmp_path, commit=False)
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", ".")
    must_raise(SystemExit, R.cmd_reg, 12)
    assert RE.read() == []


def test_refused_when_card_changed_after_commit(tmp_path, monkeypatch):
    for name in ("KARTOCHKA.md", "SETKA.json", "KLETKI.csv"):
        _, d = make_circle(monkeypatch, tmp_path / name.replace(".", "_"))
        f = d / name
        f.write_text(f.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        must_raise(SystemExit, R.cmd_reg, 12)
        assert RE.read() == [], name


def test_refused_when_card_file_missing(tmp_path, monkeypatch):
    _, d = make_circle(monkeypatch, tmp_path)
    (d / "KARTOCHKA.md").unlink()
    must_raise(SystemExit, R.cmd_reg, 12)
    assert RE.read() == []


def test_card_changed_after_registration_is_refused(tmp_path, monkeypatch):
    cells, d = make_circle(monkeypatch, tmp_path)
    R.cmd_reg(12)
    (d / "KARTOCHKA.md").write_text((d / "KARTOCHKA.md").read_text(encoding="utf-8") + "\nправка\n", encoding="utf-8")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "edit")
    must_raise(SystemExit, R.cmd_reg, 12)  # закоммичено, но sha записанной карточки другой
    must_raise(SystemExit, R.need_registered, 12, cells)


def test_partial_registration_refused_without_writing(tmp_path, monkeypatch):
    cells, _ = make_circle(monkeypatch, tmp_path)
    RE.register(12, cells[:1], "x", "y")
    before = len(RE.read())
    must_raise(SystemExit, RE.register, 12, cells, S.card_sha(12), S.code_sha())
    assert len(RE.read()) == before


def test_counting_needs_registration(tmp_path, monkeypatch):
    cells, _ = make_circle(monkeypatch, tmp_path)
    must_raise(SystemExit, R.need_registered, 12, cells)
    R.cmd_reg(12)
    R.need_registered(12, cells)


def test_mutant_git_check_removed_is_caught(tmp_path, monkeypatch):
    m = load_mutant(RG, 'if git("status", "--porcelain", "--untracked-files=all", "--", rel).stdout.strip() or git("diff", "--quiet", "HEAD", "--", rel).returncode != 0:', "if False:", "nogit")
    _, d = make_circle(monkeypatch, tmp_path)
    f = d / "KARTOCHKA.md"
    f.write_text(f.read_text(encoding="utf-8") + "\nправка\n", encoding="utf-8")
    must_raise(SystemExit, R.need_committed, 12)
    assert killed_assert(must_raise, SystemExit, m.need_committed, 12)
