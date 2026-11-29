"""Инструмент заморозки горизонта `common/fix_h.py` (Р3-FXT): отказы, неперезапись, `--check` только читает, красное — только ряды и числа.

Тест в сеть не ходит и в боевой `docs/otchety/gl3v/FIX/` не пишет: дерево — временная копия `models_v2/gl3v` с git-репозиторием и синтетическими
FIX_READY, KAL_OSN, VERIFY, рядами. Мутанты — копия исходника в своём дереве с одной подложенной ошибкой (`pytest --basetemp=<scratchpad>` кладёт их туда).
"""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from models_v2.gl3v.common import fix_h, fix_h_src, fix_h_ver

REAL = Path(fix_h.__file__).resolve().parents[3]
D = "docs/otchety/gl3v"
READY = {"T1": "| версия | ряд | входов | вариант КЛ (выбор на dev) | М17 без калибровки | М17 с калибровкой |\n|---|---|---|---|---|---|\n"
                "| точная | `T1-FULL-FINAL` | 25 | KL1 | 0,7621 | 0,6354 |\n\n**Рекомендованная:** точная + КЛ1 — по (10).\n",
         "T2": "| версия | ряд | входов | вариант КЛ (выбор на dev) | М17 без калибровки | М17 с калибровкой |\n|---|---|---|---|---|---|\n"
                "| точная | `T2-FULL.r2` | 234 | KL4 | 0,8094 | 0,7327 |\n| простая | `T2U.Kv.r2` | 8 | KL1 | 0,7624 | 0,6321 |\n\n"
                "**Рекомендованная:** простая + KL1 — по (10).\n",
         "T3": "| версия | ряд | входов | вариант КЛ (выбор на dev) | М17 без калибровки | М17 с калибровкой |\n|---|---|---|---|---|---|\n"
                "| точная | `T3-FULL` | 234 | KL4 | 0,8468 | 0,7681 |\n\n**Рекомендованная:** точная + КЛ4.\n"}
KAL = [("HARJ", "t1_final", "KL1", 0.76), ("XGB", "t2", "KL4", 0.81), ("XGBU", "T2U.Kv.r2", "KL1", 0.76), ("LGB", "t3", "KL4", 0.85)]
VERIFY = ("| ячейка | вердикт |\n|---|---|\n| HAR-J FINAL h5 КЛ1 | воспроизведено |\n| XGBoost h5 КЛ4 | воспроизведено |\n"
          "| `T2U.Kv.r2` h5 + КЛ1 | воспроизведено, с замечанием |\n| LightGBM h5 КЛ4 | воспроизведено |\n")
RAW = ["T1/T1-FULL-FINAL_h5.parquet", "T2/T2-FULL.r2_h5_s42.parquet", "U/T2U.Kv.r2_h5_s42.parquet", "T3/T3-FULL.h5.s42.parquet"]


def _git(t: Path, *a: str) -> None:
    subprocess.run(["git", "-C", str(t), "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True)


def make_tree(t: Path, verify: str = VERIFY, mutate: dict | None = None) -> Path:
    shutil.copytree(REAL / "models_v2/gl3v", t / "models_v2/gl3v", ignore=shutil.ignore_patterns("__pycache__"))
    (t / "models_v2/__init__.py").write_text("")
    for k, s in READY.items():
        (t / D / k / "FIX").mkdir(parents=True)
        (t / D / k / "FIX/FIX_READY.md").write_text("## h = 5\n\n" + s, encoding="utf-8")
    (t / D / "KAL").mkdir(parents=True)
    hdr = "model,label,h,series,selected,M17_dev_KL0,M17_dev,D1_dev_KL0,D1_dev,M17_full_KL0,M17_full,D1_full_KL0,D1_full\n"
    (t / D / "KAL/KAL_OSN.csv").write_text(hdr + "".join(f"{m},x,5,{k},{kl},0.5,0.4,0.5,0.4,{v},{v - .1},{v},{v - .1}\n" for m, k, kl, v in KAL), encoding="utf-8")
    (t / D / "VERIFY_X.md").write_text(verify, encoding="utf-8")
    for p in RAW + [f"KAL/KAL.{m}.{kl}.{w}.h5.parquet" for m, _, kl, _ in KAL for w in ("dev", "full")]:
        f = t / "data/regen/gl3v" / p
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(p.encode())
    # Р5-FIXR7 (109): блок `hybrid` h5 обязателен — нужны три файла канала; parquet — копия действующего ряда (производный, 2017–2025), pkl — заглушки (sha)
    h5 = Path("data/regen/gl3v/T4")
    (t / h5).mkdir(parents=True, exist_ok=True)
    shutil.copy(REAL / h5 / "T4C7H5.ANC.full_h5.parquet", t / h5 / "T4C7H5.ANC.full_h5.parquet")
    for n in ("T4C7H5.full_h5_O.pkl", "T4C7H5.unit_h5_O.pkl"):
        (t / h5 / n).write_bytes(n.encode())
    # окно dev (`m17_extra.strict_keys`) в боевом коде строится по панели признаков (тяжёлые данные вне синтетического корня): в копии пары берутся из столбцов
    # date, ticker, tp самого ряда канала — те же фильтры (rv > 0, год ≥ 2017, t⁺ ≤ 31.12.2021), числа гибрида в этом тесте проверяются независимым пересчётом ниже
    mx = t / "models_v2/gl3v/common/m17_extra.py"
    old = 'p = data.pairs(data.load("dev"), h)'
    assert old in mx.read_text(encoding="utf-8")
    mx.write_text(mx.read_text(encoding="utf-8").replace(old, 'p = pd.read_parquet(data.ROOT / "data/regen/gl3v/T4/T4C7H5.ANC.full_h5.parquet").rename(columns={"rv": "y"})', 1), encoding="utf-8")
    for rel, (old, new) in (mutate or {}).items():
        f = t / rel
        assert old in f.read_text(encoding="utf-8"), f"мутация {rel}: нет фрагмента"
        f.write_text(f.read_text(encoding="utf-8").replace(old, new, 1), encoding="utf-8")
    _git(t, "init", "-q")
    _git(t, "add", "-A")
    _git(t, "commit", "-q", "-m", "t")
    return t


def run(t: Path, *args: str):
    r = subprocess.run([sys.executable, "-m", "models_v2.gl3v.common.fix_h", *args], cwd=t, capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", "PYTHONPATH": str(t)})
    return r.returncode, r.stdout + r.stderr


def snap(t: Path) -> dict:
    return {str(p.relative_to(t)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(t.rglob("*")) if p.is_file() and ".git/" not in str(p) and "__pycache__" not in str(p)}


MF = f"{D}/FIX/FIX_h5.json"


def test_freeze_check_roundtrip(tmp_path):
    t = make_tree(tmp_path)
    rc, out = run(t, "--plan", "5")
    assert rc == 0, out
    rc, out = run(t, "--freeze", "5", "HEAD")
    assert rc == 0 and (t / MF).exists(), out
    assert "заморозка h = 5: ряды и числа совпали" in run(t, "--check", "5")[1]


def test_series_substituted_is_red(tmp_path):
    t = make_tree(tmp_path)
    run(t, "--freeze", "5", "HEAD")
    (t / "data/regen/gl3v/U/T2U.Kv.r2_h5_s42.parquet").write_bytes(b"other")
    rc, out = run(t, "--check", "5")
    assert rc == 1 and "T2U.Kv.r2" in out


def test_numbers_changed_is_red(tmp_path):
    t = make_tree(tmp_path)
    run(t, "--freeze", "5", "HEAD")
    k = t / D / "KAL/KAL_OSN.csv"
    k.write_text(k.read_text().replace("0.75", "0.74"))
    rc, out = run(t, "--check", "5")
    assert rc == 1 and "числа" in out


def test_code_change_only_warns(tmp_path):
    t = make_tree(tmp_path)
    run(t, "--freeze", "5", "HEAD")
    f = t / "models_v2/gl3v/t2h/cal.py"
    f.write_text(f.read_text() + "\n# правка\n")
    rc, out = run(t, "--check", "5")
    assert rc == 0 and "ПРЕДУПРЕЖДЕНИЕ" in out and "код" in out


def test_no_verification_refuses_and_writes_nothing(tmp_path):
    t = make_tree(tmp_path, verify=VERIFY.replace("| `T2U.Kv.r2` h5 + КЛ1 | воспроизведено, с замечанием |\n", ""))
    rc, out = run(t, "--freeze", "5", "HEAD")
    assert rc == 2 and not (t / MF).exists() and "нет независимой проверки" in out


def test_not_reproduced_refuses(tmp_path):
    t = make_tree(tmp_path, verify=VERIFY.replace("`T2U.Kv.r2` h5 + КЛ1 | воспроизведено, с замечанием", "`T2U.Kv.r2` h5 + КЛ1 | не воспроизведено"))
    assert run(t, "--freeze", "5", "HEAD")[0] == 2 and not (t / MF).exists()


def test_verification_without_kl_does_not_cover_calibrated(tmp_path):
    t = make_tree(tmp_path, verify=VERIFY.replace("LightGBM h5 КЛ4", "LightGBM h5"))
    rc, out = run(t, "--freeze", "5", "HEAD")
    assert rc == 2 and "препятствие: T3" in out and "препятствие: T2" not in out and not (t / MF).exists()


def test_second_freeze_refused_and_manifest_untouched(tmp_path):
    t = make_tree(tmp_path)
    run(t, "--freeze", "5", "HEAD")
    before = (t / MF).read_bytes()
    rc, out = run(t, "--freeze", "5", "HEAD")
    assert rc == 2 and "не перезаписывается" in out and (t / MF).read_bytes() == before


def test_check_writes_nothing(tmp_path):
    t = make_tree(tmp_path)
    run(t, "--freeze", "5", "HEAD")
    before = snap(t)
    run(t, "--check", "5")
    run(t, "--plan", "5")
    assert snap(t) == before


def test_mutant_check_that_writes_is_caught(tmp_path):
    t = make_tree(tmp_path, mutate={"models_v2/gl3v/common/fix_h.py": ("    red, warn, now = [], [], plan(h)", "    Path(out).joinpath('x.tmp').write_text('x')\n    red, warn, now = [], [], plan(h)")})
    run(t, "--freeze", "5", "HEAD")
    before = snap(t)
    run(t, "--check", "5")
    assert snap(t) != before  # детектор `snap` видит запись мутанта


def test_mutant_overwrite_allowed_is_caught(tmp_path):
    t = make_tree(tmp_path, mutate={"models_v2/gl3v/common/fix_h.py": ("    if path.exists():\n        print", "    if False:\n        print")})
    run(t, "--freeze", "5", "HEAD")
    rc, out = run(t, "--freeze", "5", "HEAD")
    assert not (rc == 2 and "не перезаписывается" in out)


def test_mutant_kl_ignored_in_verification_is_caught(tmp_path):
    only_raw = VERIFY.replace("XGBoost h5 КЛ4", "XGBoost h5").replace("LightGBM h5 КЛ4", "LightGBM h5").replace("HAR-J FINAL h5 КЛ1", "HAR-J FINAL h5")
    honest = make_tree(tmp_path / "a", verify=only_raw)
    assert run(honest, "--freeze", "5", "HEAD")[0] == 2  # проверки без КЛ не покрывают калиброванные точные версии T1, T3
    bad = make_tree(tmp_path / "b", verify=only_raw, mutate={"models_v2/gl3v/common/fix_h_ver.py": ("    if (kl not in ks) if with_kl else bool(ks):\n        return False\n", "")})
    assert run(bad, "--freeze", "5", "HEAD")[0] == 0  # мутант пропускает; тест выше его бы поймал


def test_verdict_id_boundary_and_priority():
    rows = [("a", "XGBoost h5: `T2U.Kv.r2` + КЛ1", "воспроизведено", ""), ("b", "`T2U.Kv` h22", "не воспроизведено", "")]
    assert fix_h_ver.status(rows, "T2U.Kv", 5, "KL1", True) is None  # id `T2U.Kv` не равен `T2U.Kv.r2`
    assert fix_h_ver.status(rows, "T2U.Kv.r2", 5, "KL1", True)["status"] == "воспроизведено"
    assert fix_h_ver.status(rows, "T2U.Kv", 22, "KL0", False)["status"] == "не воспроизведено"
    assert fix_h_ver.verdict_of("**воспроизведено, замечание 1**") == "с замечаниями"
    assert fix_h_ver.verdict_of("воспроизведено; № 213 не влияет") == "воспроизведено"
    assert fix_h_ver.verdict_of("допустимо с оговоркой") is None


COLS = [("v", "`T3c5.U5` | 5 | КЛ1 | КЛ1 | 0,37 | да", "воспроизведено", ""), ("v", "`T3c5.U5` | 5 | КЛ4 (справочно) | — | 0,37 | да", "воспроизведено", "")]


def test_separate_columns_table_format_matches_all_three_fields():
    assert fix_h_ver.status(COLS, "T3c5.U5", 5, "KL1", True)["status"] == "воспроизведено"
    assert len(fix_h_ver.status(COLS, "T3c5.U5", 5, "KL1", True)["refs"]) == 1  # справочно не считается
    assert fix_h_ver.status(COLS, "T3c5.U5", 22, "KL1", True) is None  # h
    assert fix_h_ver.status(COLS, "T3c5.U5", 5, "KL4", True) is None  # КЛ
    assert fix_h_ver.status(COLS, "T3c5.U6", 5, "KL1", True) is None  # id
    assert fix_h_ver.status(COLS[:1], "T3c5.U5", 5, "KL0", False) is None  # КЛ1 не покрывает сырую
    assert fix_h_ver.status(COLS[1:], "T3c5.U5", 5, "KL1", True) is None


def test_mutant_kl_ignored_caught_on_columns_format():
    src = Path(fix_h_ver.__file__).read_text()
    mut = src.replace("    if (kl not in ks) if with_kl else bool(ks):\n        return False\n", "")
    assert mut != src
    ns = {"__name__": "mut_ver", "__package__": "models_v2.gl3v.common"}
    exec(compile(mut, "mut", "exec"), ns)
    assert ns["status"](COLS[:1], "T3c5.U5", 5, "KL0", False) is not None  # мутант пропускает
    assert fix_h_ver.status(COLS[:1], "T3c5.U5", 5, "KL0", False) is None  # честный ловит


def test_parse_ready_roles_and_recommendation():
    sec = fix_h_src.parse_ready("## h = 22\n\n" + READY["T2"].replace("KL4", "KL0"))[22]
    assert [(r["role"], r["series_id"], r["kl"]) for r in sec["rows"]] == [("exact", "T2-FULL.r2", "KL0"), ("simple", "T2U.Kv.r2", "KL1")]
    assert fix_h_src.rec_target(sec["rec"], sec["rows"])[0]["role"] == "simple"
    both = fix_h_src.parse_ready("## h = 1\n\n| версия | ряд |\n|---|---|\n| точная = простая | `X` |\n")[1]["rows"]
    assert [r["role"] for r in both] == ["exact", "simple"]


def _t3_h1(monkeypatch, d1_shift=0.0, no_check=False):
    """Версия T3c5.F2f h = 1 из реального дерева; `d1_shift` портит число D1 dev в таблице FIX_READY, `no_check` — мутант без сверки с рядом."""
    real = fix_h_src.parse_ready

    def parsed(text):
        res = real(text)
        for r in res.get(1, {"rows": []})["rows"]:
            r["d1_dev"] = None if r["d1_dev"] is None else r["d1_dev"] + d1_shift
        return res
    monkeypatch.setattr(fix_h_src, "parse_ready", parsed)
    if no_check:
        monkeypatch.setattr(fix_h.N, "mismatches", lambda v: [])
    return next(v for v in fix_h.plan(1)["teams"]["T3"]["versions"] if v["series_id"] == "T3c5.F2f")


def test_f2f_numbers_from_fix_ready_checked_against_series(monkeypatch):
    v = _t3_h1(monkeypatch)
    assert v["numbers_source"] == fix_h.N.SRC_READY and v["problems"] == []
    assert (v["numbers"]["m17_dev"], v["numbers"]["d1_full"]) == (0.2781, 0.3717)


def test_mutant_fix_ready_number_without_series_check_is_caught(monkeypatch):
    bad = _t3_h1(monkeypatch, d1_shift=0.01)
    assert any(x.startswith(fix_h.N.MISMATCH) and "d1_dev" in x for x in bad["problems"])  # честный: число не сходится с рядом — отказ
    mut = _t3_h1(monkeypatch, d1_shift=0.01, no_check=True)
    assert mut["problems"] == []  # мутант без сверки пропустил бы испорченное число


# --- Р5-TESTYR7: блок `hybrid` (канал h5 = T4C7H5.ANC, толкование (109)) ---
HYB = "data/regen/gl3v/T4/T4C7H5.ANC.full_h5.parquet"


def _frozen(tmp_path):
    t = make_tree(tmp_path)
    rc, out = run(t, "--freeze", "5", "HEAD")
    assert rc == 0, out
    return t, __import__("json").loads((t / MF).read_text(encoding="utf-8"))


def test_hybrid_block_numbers_equal_independent_recount(tmp_path):
    """Числа блока гибрида в манифесте = пересчёт из ряда своей формулой (М17 dev / full гибрида и резерва B0); id и роль канала — ANC."""
    import pandas as pd
    from gl3v_fixt7_indep import m17_of

    t, fz = _frozen(tmp_path)
    b, d = fz["hybrid"], pd.read_parquet(t / HYB)
    assert b["id"] == "T4C7H5.ANC" and b["role"] == "hybrid" and "hybrid" not in {v["role"] for v in fz["versions"]}
    for w in ("dev", "full"):
        assert b["numbers"][f"m17_{w}"] == pytest.approx(m17_of(d, "f", w), abs=1e-12), w
        assert b["numbers"][f"m17_{w}_b0"] == pytest.approx(m17_of(d, "f_B0", w), abs=1e-12), w  # резерв B0 — справочно, отдельное число
    assert b["numbers"]["m17_full"] != b["numbers"]["m17_full_b0"]  # мутант «канал указывает на резерв» дал бы равные числа


def test_hybrid_series_substituted_is_red(tmp_path):
    import pandas as pd
    t, _ = _frozen(tmp_path)
    d = pd.read_parquet(t / HYB)
    d["f"] = d["f"] * 1.01  # читаемый ряд с другим прогнозом: sha и число расходятся
    d.to_parquet(t / HYB, index=False)
    rc, out = run(t, "--check", "5")
    assert rc == 1 and "гибрид T4C7H5.ANC: ряд" in out


def test_hybrid_number_changed_is_red(tmp_path):
    """Число блока изменено при нетронутых рядах (мутант «число манифеста ≠ ряду») — красное с названием числа."""
    import json
    t, fz = _frozen(tmp_path)
    fz["hybrid"]["numbers"]["m17_full"] += 0.01
    (t / MF).write_text(json.dumps(fz, ensure_ascii=False, indent=1), encoding="utf-8")
    rc, out = run(t, "--check", "5")
    assert rc == 1 and "m17_full" in out


def test_manifest_without_hybrid_block_is_red_and_h1_has_none(tmp_path):
    import json
    t, fz = _frozen(tmp_path)
    del fz["hybrid"]
    (t / MF).write_text(json.dumps(fz, ensure_ascii=False, indent=1), encoding="utf-8")
    rc, out = run(t, "--check", "5")
    assert rc == 1 and "нет блока hybrid" in out
    assert fix_h.S7.block(1) is None and fix_h.S7.block(22) is None  # каналы h1, h22 манифест не меняет
