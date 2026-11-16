"""W7/R (Ж-283, 5а): проверки тестировщика для `wr_walk` (W7-Q2L, `W7/R/GATES.md`): проверки `c_*` на честном коде (здесь) и мутанты (`test_s18_wr_mut.py`).
Известный ответ — реальный записанный ряд: `W7-Q2L.parquet` = `wq_walk.walk(D, "q2l")` побитно и = своя подгонка гребня МНК ln U (`test_s18_wq_ver.own_lnA`). Боевые каталоги только читаются:
`run`/`check` выполняются на копии (`OUT` → tmp_path), мутанты — копии файла `wr_walk.py` в tmp_path (`load_mut`). Ловятся только AssertionError / SystemExit (случайная ошибка — не засчёт)."""
from __future__ import annotations

import hashlib
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import test_s18_wq_ver as V
from models_v2.s18 import w1_reg as REG
from models_v2.s18 import wr_walk as WR

ROOT = V.ROOT
SAVED = WR.OUT / "W7-Q2L.parquet"          # боевой ряд — только чтение
WRF = "models_v2/s18/wr_walk.py"


def load_mut(rel: str, edits: list, tmp: Path, name: str):
    """Копия модуля с подложенными правками (каждая `old` встречается ровно один раз); дерево не правится."""
    src = (ROOT / rel).read_text(encoding="utf-8")
    for old, new in edits:
        assert src.count(old) == 1, "якорь мутанта %s не найден ровно один раз: %r" % (name, old)
        src = src.replace(old, new)
    p = tmp / (name + ".py")
    p.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("mut_" + name, p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def snap(*paths) -> dict:
    out = {}
    for p in map(Path, paths):
        for f in ([p] if p.is_file() else sorted(p.rglob("*")) if p.exists() else []):
            if f.is_file():
                out[str(f)] = hashlib.sha256(f.read_bytes()).hexdigest()
    return out


def refused(fn, *a):
    try:
        fn(*a)
    except SystemExit as e:
        return str(e)
    return None


def box(tmp: Path, with_series: bool = True, name: str = "out") -> Path:
    out = tmp / name
    out.mkdir()
    if with_series:
        shutil.copy(SAVED, out / SAVED.name)
    return out


def same_frame(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    return list(a.columns) == list(b.columns) and all(a[c].to_numpy().tobytes() == b[c].to_numpy().tobytes() for c in b.columns)


def noop_require(mp):
    mp.setattr(REG, "require", lambda *a, **k: None)


def c_ids(m, mp, tmp):
    assert (m.ID, m.VAR, Path(m.OUT)) == ("W7-Q2L", "q2l", ROOT / "data/regen/harj_struct/W7/R"), "id / вариант / каталог выхода"


def c_series(m, mp, tmp):
    """Известный ответ: build(D) = записанный ряд побитно (все колонки)."""
    assert same_frame(m.build(V.D()), pd.read_parquet(SAVED)), "build(D) ≠ записанный W7-Q2L побитно"


def c_require(m, mp, tmp):
    trials = tmp / "T.csv"
    trials.write_text("id,x\nA,1\n", encoding="utf-8")
    orig, loaded = REG.require, []
    mp.setattr(REG, "require", lambda team, cfg: orig(team, cfg, trials=trials))
    mp.setattr(m, "OUT", tmp / "o")
    mp.setattr(m, "_load", lambda: loaded.append(1) or (_ for _ in ()).throw(AssertionError("счёт начат без записи в реестре")))
    msg = refused(m.run)
    assert msg and "реестр" in msg and not loaded and not (tmp / "o").exists(), "run без регистрации обязан отказать до счёта и записи"


def c_no_overwrite(m, mp, tmp):
    out = box(tmp, False)
    (out / "W7-Q2L.parquet").write_bytes(b"OLD")
    noop_require(mp)
    mp.setattr(m, "OUT", out)
    msg = refused(m.run)
    assert msg and "уже есть" in msg and (out / "W7-Q2L.parquet").read_bytes() == b"OLD" and not (out / "_part").exists(), "существующий выход переписан"


def c_part(m, mp, tmp):
    out, paths, orig = box(tmp, False), [], pd.DataFrame.to_parquet
    noop_require(mp)
    mp.setattr(m, "OUT", out)
    mp.setattr(pd.DataFrame, "to_parquet", lambda self, p, *a, **k: (paths.append(Path(p)), orig(self, p, *a, **k))[1])
    m.run()
    assert paths and all(p.parent.name == "_part" for p in paths), "временный файл не в `_part/`: %s" % paths
    assert sorted(x.name for x in out.iterdir()) == ["W7-Q2L.parquet", "_part"] and not list((out / "_part").iterdir()), "остатки в каталоге выхода"
    assert same_frame(pd.read_parquet(out / "W7-Q2L.parquet"), pd.read_parquet(SAVED)), "ряд, записанный run, ≠ боевому"


def corrupt(k: str) -> pd.DataFrame:
    d = pd.read_parquet(SAVED)
    if k == "d":
        d["d"] = d["d"] + pd.Timedelta(days=1)
    elif k == "t_plus":
        d.loc[5, "t_plus"] += pd.Timedelta(days=1)
    elif k == "rv_ulp":
        d.loc[7, "rv"] = np.nextafter(d.loc[7, "rv"], 1e9)
    elif k == "short":
        d = d.iloc[:-1].reset_index(drop=True)
    else:
        d.loc[3, "F"] = {"F_nan": np.nan, "F_neg": -1.0, "F_zero": 0.0, "F_inf": np.inf}[k]
    return d


KINDS = ("d", "t_plus", "rv_ulp", "short", "F_nan", "F_neg", "F_zero", "F_inf")


def c_bad_frame(m, mp, tmp):
    assert not m._bad_frame(pd.read_parquet(SAVED)), "честный ряд отвергнут"
    for k in KINDS:
        assert m._bad_frame(corrupt(k)), "испорченный ряд (%s) не отвергнут" % k


def c_run_refuses_corrupt(m, mp, tmp):
    noop_require(mp)
    for k in ("d", "t_plus", "rv_ulp", "F_nan", "F_zero", "F_inf"):
        out = box(tmp, False, "o_" + k)
        mp.setattr(m, "OUT", out)
        mp.setattr(m, "_load", lambda: None)
        mp.setattr(m, "build", lambda D, pool=None, _k=k: corrupt(_k))
        msg = refused(m.run)
        assert msg and "запись отказана" in msg and not list(out.iterdir()), "run записал ряд с дефектом %s" % k


def guard_files(out: Path):
    return (out, REG.CKPT, REG.TRIALS, ROOT / "docs/otchety/harj_struct/W6_DX", ROOT / "docs/otchety/harj_struct/W7")


def c_check_ok_readonly(m, mp, tmp):
    out = box(tmp)
    mp.setattr(m, "OUT", out)
    before = snap(*guard_files(out))
    bad = m.check()
    assert not bad, "check на честном ряду вернул отказ: %s" % bad
    assert snap(*guard_files(out)) == before, "`--check` изменил файлы"


def c_check_bitwise(m, mp, tmp):
    """Ряд с расхождением в один ulp (F, lnA; первая, средняя, последняя строка) — отказ `check`; без расхождения — пусто."""
    for col, row in (("F", 0), ("F", 1000), ("F", 2197), ("lnA", 1500), ("F", 2000)):
        out = box(tmp, False, "c_%s_%d" % (col, row))
        df = pd.read_parquet(SAVED)
        i = row if col == "F" else int(np.flatnonzero(df["lnA"].to_numpy() != 0)[row % 100])
        v = df[col].to_numpy().copy()
        v[i] = np.nextafter(v[i], np.inf)
        df[col] = v
        df.to_parquet(out / "W7-Q2L.parquet", index=False)
        mp.setattr(m, "OUT", out)
        assert any("повторный walk" in b for b in m.check()), "расхождение в 1 ulp (%s, строка %d) не замечено" % (col, i)


def c_check_columns(m, mp, tmp):
    out = box(tmp, False)
    df = pd.read_parquet(SAVED)
    df[df.columns[::-1]].to_parquet(out / "W7-Q2L.parquet", index=False)
    mp.setattr(m, "OUT", out)
    assert any("повторный walk" in b for b in m.check()), "порядок колонок не сверен"


def c_known_answer_own_fit(m, mp, tmp):
    """Своя подгонка (гребень МНК ln U, λ_L = 0,25, без квадратов; z̃ по обучению, калибровка, обрезка) ≈ записанный F (1e-8): известный ответ, не код wr_walk."""
    D = V.D()
    lnA = V.own_lnA(D, D["rv"] / D["F0"], False, 0.25, np.inf, True)
    F = pd.read_parquet(SAVED)["F"].to_numpy(float)
    done = ~D["masks"]["main"][: len(F)]
    assert np.abs(np.log(F[done] / D["F0"][: len(F)][done]) - lnA[: len(F)][done]).max() < 1e-8, "ряд ≠ своей подгонке Q2L"
    assert np.array_equal(F[~done], D["F0"][: len(F)][~done]), "маска: F = F⁰"


HONEST = (c_ids, c_series, c_require, c_no_overwrite, c_part, c_bad_frame, c_run_refuses_corrupt, c_check_ok_readonly, c_check_bitwise, c_check_columns, c_known_answer_own_fit)


@pytest.mark.parametrize("fn", HONEST, ids=lambda f: f.__name__)
def test_honest(fn, monkeypatch, tmp_path):
    fn(WR, monkeypatch, tmp_path)


def test_saved_series_differs_from_q2_and_equals_f0_where_not_fitted():
    q2 = pd.read_parquet(WR.Q.OUT / "W6-Q2.parquet")
    q2l = pd.read_parquet(SAVED)
    free = q2l["masked"].to_numpy() | ~q2l["active"].to_numpy()
    assert np.array_equal(q2["F"].to_numpy()[free], q2l["F"].to_numpy()[free]), "до включения и в маске Q2L = Q2 = F⁰"
    assert np.abs(np.log(q2["F"].to_numpy() / q2l["F"].to_numpy())).max() > 0.01, "Q2L совпадает с Q2 (квадраты не выключены)"
    assert len(q2l) == 2198 and np.isfinite(q2l["F"]).all() and (q2l["F"] > 0).all()


def test_real_cli_check_reads_only_and_ok():
    before = snap(WR.OUT, REG.CKPT, REG.TRIALS, ROOT / "docs/otchety/harj_struct/W6_DX", ROOT / "docs/otchety/harj_struct/W7")
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s18.wr_walk", "--check"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.rstrip().endswith("OK") and "побитно: True" in r.stdout, r.stdout[-400:]
    assert snap(WR.OUT, REG.CKPT, REG.TRIALS, ROOT / "docs/otchety/harj_struct/W6_DX", ROOT / "docs/otchety/harj_struct/W7") == before, "`--check` изменил файлы"
