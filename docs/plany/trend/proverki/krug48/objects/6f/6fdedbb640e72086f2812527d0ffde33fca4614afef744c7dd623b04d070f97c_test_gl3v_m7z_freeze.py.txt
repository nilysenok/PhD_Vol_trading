"""Заморозка закрытых GJR, дневного GJR, LSTM и GRU по толкованию (14) (Р2-M7, `m7z/frz.py`): красное — только ряды и числа из рядов; код — предупреждение; params_sha реестра.

Тест в сеть не ходит. Проверки на копии дерева: `models_v2` и `docs/otchety/gl3v/M7` копируются, `data/` и `moex_volatility/` — ссылки только для чтения, кроме подменяемых рядов.
Автор тестов — автор листа Р2-M7 (независимую проверку делает Р2-V); мутации — копия исходника `frz.py` с одной подложенной ошибкой.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pandas as pd
import pytest

from models_v2.gl3v.m7z import frz

ROOT = Path(frz.__file__).resolve().parents[3]
DOCS = "docs/otchety/gl3v"
SRC = Path(frz.__file__).read_text(encoding="utf-8")


def _mirror(src: Path, dst: Path, real: tuple = ()) -> None:
    """dst — каталог со ссылками на содержимое src, кроме имён `real` (их создаёт вызывающий)."""
    dst.mkdir(parents=True, exist_ok=True)
    for p in src.iterdir():
        if p.name not in real:
            (dst / p.name).symlink_to(p)


@pytest.fixture(scope="module")
def tree(tmp_path_factory) -> Path:
    t = tmp_path_factory.mktemp("m7z_tree")
    shutil.copytree(ROOT / "models_v2", t / "models_v2", ignore=shutil.ignore_patterns("__pycache__"))
    (t / DOCS).mkdir(parents=True)
    shutil.copytree(ROOT / DOCS / "M7", t / DOCS / "M7")
    shutil.copy(ROOT / DOCS / "REESTR.csv", t / DOCS / "REESTR.csv")
    _mirror(ROOT / "data", t / "data", real=("regen",))
    _mirror(ROOT / "data/regen", t / "data/regen", real=("gl3v",))
    _mirror(ROOT / "data/regen/gl3v", t / "data/regen/gl3v", real=("M7",))
    _mirror(ROOT / "data/regen/gl3v/M7", t / "data/regen/gl3v/M7", real=tuple(p.name for p in (ROOT / "data/regen/gl3v/M7").glob("M7-GJR[ZD]*")))
    for p in (ROOT / "data/regen/gl3v/M7").glob("M7-GJR[ZD]*"):
        shutil.copy(p, t / "data/regen/gl3v/M7" / p.name)
    (t / "moex_volatility").symlink_to(ROOT / "moex_volatility")
    return t


def _run(t: Path, mod: str, *args: str):
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", f"models_v2.gl3v.m7z.{mod}", *args], cwd=t, capture_output=True, text=True,
                       env={**os.environ, "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"})
    return r.returncode, r.stdout + r.stderr[-1500:]


@pytest.fixture()
def restore(tree):
    """Подменённые в тесте файлы возвращаются к исходным после теста; ссылка на боевой файл заменяется копией (боевой файл не пишется никогда) и возвращается ссылкой."""
    saved: dict = {}

    def touch(rel: str, new: bytes) -> None:
        p = tree / rel
        saved.setdefault(rel, os.readlink(p) if p.is_symlink() else p.read_bytes())
        if p.is_symlink():
            p.unlink()
        p.write_bytes(new)
    yield touch
    for rel, s in saved.items():
        p = tree / rel
        if isinstance(s, str):
            p.unlink()
            p.symlink_to(s)
        else:
            p.write_bytes(s)


def _substitute_f(path: Path, k: float = 1.001) -> bytes:
    d = pd.read_parquet(path)
    d.loc[d.index[0], "f"] *= k
    out = path.with_suffix(".tmp.parquet")
    d.to_parquet(out, index=False)
    b = out.read_bytes()
    out.unlink()
    return b


@pytest.mark.parametrize("mod", ["gjr_close", "gjr_daily"])
def test_baseline_check_is_green_on_copy(tree, mod):
    rc, out = _run(tree, mod, "--check")
    assert rc == 0 and out.rstrip().splitlines()[-1].startswith("OK"), out


@pytest.mark.parametrize("mod,file", [("gjr_close", "models_v2/gl3v/common/m17.py"), ("gjr_close", "models_v2/gl3v/common/data.py"), ("gjr_close", "models_v2/gl3v/m7/spec.py"),
                                      ("gjr_daily", "models_v2/gl3v/common/m17.py"), ("gjr_daily", "models_v2/gl3v/m7z/gjr_close_fit.py")])
def test_comment_in_shared_code_is_a_warning_not_red(tree, restore, mod, file):
    restore(file, (tree / file).read_bytes() + "\n# комментарий после заморозки\n".encode())
    rc, out = _run(tree, mod, "--check")
    assert rc == 0, out
    assert "код изменён после заморозки" in out and file in out and out.rstrip().splitlines()[-1].startswith("OK")


@pytest.mark.parametrize("mod,series,report", [("gjr_close", "M7-GJRZ-full_h1.parquet", "GJR_ALL.csv"), ("gjr_daily", "M7-GJRD-full_h5.parquet", "GJR_DAILY_ALL.csv")])
def test_substituted_series_number_is_red(tree, restore, mod, series, report):
    rel = f"data/regen/gl3v/M7/{series}"
    restore(rel, _substitute_f(tree / rel))
    rc, out = _run(tree, mod, "--check")
    assert rc == 1 and f"ряд {series}: sha не совпал" in out and f"{report}: не совпал с пересборкой из рядов" in out, out


def test_nn_comment_in_common_m17_is_warning_and_substituted_lstm_number_is_red(tree, restore):
    """LSTM/GRU: пересчёт отчёта из рядов (≈15 с на запуск); комментарий в `common/m17.py` — предупреждение, подмена числа ряда — красное."""
    f = "models_v2/gl3v/common/m17.py"
    restore(f, (tree / f).read_bytes() + "\n# комментарий после заморозки\n".encode())
    rc, out = _run(tree, "nn_close", "--check")
    assert rc == 0 and "код изменён после заморозки" in out and f in out and out.rstrip().splitlines()[-1].startswith("OK"), out
    rel = "data/regen/gl3v/M7/M7-LSTM-dev_h1.parquet"
    before = frz.sha_of(ROOT / rel)
    restore(rel, _substitute_f(tree / rel))
    rc, out = _run(tree, "nn_close", "--check")
    assert rc == 1 and f"ряд {rel}: sha не совпал" in out and "NN_CLOSE_TAB.csv: не совпадает с пересборкой из рядов" in out, out
    assert frz.sha_of(ROOT / rel) == before, "боевой ряд не тронут"


def test_card_edit_after_registration_is_red_on_params_sha(tree, restore):
    restore(f"{DOCS}/M7/GJR_CLOSE.md", (tree / DOCS / "M7/GJR_CLOSE.md").read_bytes() + "\n## 6. дописано после регистрации\n".encode())
    rc, out = _run(tree, "gjr_close", "--check")
    assert rc == 1 and "params_sha реестра != текущему" in out and "M7z.GJRS.dev" in out, out


def test_daily_card_edit_after_registration_is_red_on_params_sha(tree, restore):
    restore(f"{DOCS}/M7/GJR_DAILY.md", (tree / DOCS / "M7/GJR_DAILY.md").read_bytes() + b"\n")
    rc, out = _run(tree, "gjr_daily", "--check")
    assert rc == 1 and "params_sha реестра != текущему" in out and "M7z.GJRD.full" in out, out


def test_registered_params_sha_equals_current_for_every_id_and_h():
    from models_v2.gl3v.common import reestr
    from models_v2.gl3v.m7z import gjr_close_run as R
    from models_v2.gl3v.m7z import gjrd_run as DR
    rows = [r for r in reestr.read() if r["kind"] == "reg"]
    for (kind, scope), sid in R.IDS.items():
        got = {r["h"]: r["params_sha"] for r in rows if r["id"] == sid}
        assert got == {str(h): R.params_sha(kind, scope) for h in (1, 5, 22)}, sid
    for scope, sid in DR.IDS.items():
        got = {r["h"]: r["params_sha"] for r in rows if r["id"] == sid}
        assert got == {str(h): DR.params_sha(scope) for h in (1, 5, 22)}, sid


def _fz(series=None, code=None, commit_blobs=None) -> dict:
    code = code if code is not None else {"models_v2/gl3v/m7z/frz.py": frz.sha_of(ROOT / "models_v2/gl3v/m7z/frz.py")}
    return {"v": frz.VERSION, "commit": "0" * 40, "code": code, "code_in_commit": commit_blobs if commit_blobs is not None else dict(code),
            "series": series if series is not None else {"a.parquet": "1", "b.parquet": "2"}, "inputs": {"k0": "x"}}


def _verify(mod, **kw):
    fz = _fz(code=kw.pop("code", None))
    return mod.verify(fz, kw.get("series_now", {"a.parquet": "1", "b.parquet": "2"}), kw.get("inputs_now"))


def test_verify_known_answer_red_only_for_series_and_warn_for_code_inputs():
    assert _verify(frz) == ([], [])
    red, warn = _verify(frz, series_now={"a.parquet": "1", "b.parquet": "CHANGED"})
    assert red == ["ряд b.parquet: sha не совпал или файла нет"] and warn == []
    red, _ = _verify(frz, series_now={"a.parquet": "1"})
    assert red == ["ряд b.parquet: sha не совпал или файла нет"]
    red, _ = _verify(frz, series_now={"a.parquet": "1", "b.parquet": "2", "c.parquet": "3"})
    assert red == ["новый ряд c.parquet вне заморозки"]
    red, warn = _verify(frz, code={"models_v2/gl3v/m7z/frz.py": "0" * 64}, inputs_now={"k0": "y"})
    assert red == [] and any("код изменён после заморозки" in w for w in warn) and any("входные ряды изменены" in w for w in warn)


def _mutant(old: str, new: str) -> types.ModuleType:
    assert SRC.count(old) == 1, old
    m = types.ModuleType("frz_mutant")
    m.__package__ = frz.__package__
    m.__file__ = frz.__file__
    exec(compile(SRC.replace(old, new), frz.__file__, "exec"), m.__dict__)
    return m


@pytest.mark.parametrize("old,new", [
    ('warn.append("код изменён после заморозки: файлы " + ", ".join(changed))', 'red.append("код изменён после заморозки: файлы " + ", ".join(changed))'),   # код краснит — запрет (14)
    ('red += [f"новый ряд {k} вне заморозки" for k in series_now if k not in fz["series"]]', 'red += []'),                                                    # новый ряд вне заморозки
    ('if series_now.get(k) != v]', 'if series_now.get(k, v) != v]'),                                                                                          # пропавший ряд не краснит
])
def test_mutants_of_verify_are_caught(old, new):
    m = _mutant(old, new)
    bad = []
    if _verify(m) != ([], []):
        bad.append("чистый случай")
    if _verify(m, series_now={"a.parquet": "1", "b.parquet": "2", "c.parquet": "3"})[0] != ["новый ряд c.parquet вне заморозки"]:
        bad.append("новый ряд")
    if _verify(m, series_now={"a.parquet": "1"})[0] != ["ряд b.parquet: sha не совпал или файла нет"]:
        bad.append("пропавший ряд")
    r, w = _verify(m, code={"models_v2/gl3v/m7z/frz.py": "0" * 64})
    if r != [] or not w:
        bad.append("изменённый код")
    assert bad, "мутант не пойман"


def test_write_never_overwrites_existing_freeze(tmp_path):
    p = tmp_path / "X_FREEZE.json"
    frz.write(p, {"a": 1})
    with pytest.raises(SystemExit, match="не перезаписывается"):
        frz.write(p, {"a": 2})
    assert frz.load(p) == {"a": 1}


def test_real_freeze_files_have_commit_code_sha_and_series():
    for name in ("GJR_FREEZE.json", "GJRD_FREEZE.json", "NN_FREEZE.json"):
        fz = frz.load(ROOT / DOCS / "M7" / name)
        assert fz["v"] == frz.VERSION and len(fz["commit"]) == 40 and fz["code_sha"] and fz["code"] and fz["series"], name
    for old in ("GJR_FREEZE_R1.json", "NN_FREEZE_R1.json", "GJR_FREEZE_M7c.json"):
        assert (ROOT / DOCS / "M7" / old).exists(), f"прежняя заморозка {old} должна остаться"
