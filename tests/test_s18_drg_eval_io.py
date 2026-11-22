"""RG, T3, `drg_eval.py` (STAT_PLAN разд. 4, 9, 10): N только из `S.RG.registered`, ключ `S.RG.eval` до таблиц с p, запись и `--check`, подмена числа, отказ до записи.
Работа — на временном корне с подставными рядами RG (`s18_drg_eval_helpers.build_root`); боевые CHECKPOINT / ALL_TRIALS / выходы RG не создаются и не меняются (сторож-сверка ниже, № 204 г).
Мутанты — копии в scratchpad. Классы: № 103, 123, 158, 164, 174, 178, 182 б."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from s18_drg_eval_helpers import ROOT, fresh_root, master_res, master_root, mutant, paths, snapshot  # noqa: E402
from models_v2.s18 import drg_eval as EV  # noqa: E402

REAL = [ROOT / "docs/otchety/harj_x1/CHECKPOINT.json", ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv"]
REAL_RG = ROOT / "docs/otchety/harj_struct/DRE/RG"
GOOD_IDS = ["RG-e", "RG-r", "RG-s"]


def _real_state():
    return ({str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in REAL}, sorted(p.name for p in REAL_RG.glob("*")), (ROOT / "data/regen/harj_struct/DRE").exists())


@pytest.fixture(scope="module", autouse=True)
def guard_real_artifacts():
    """Боевые CHECKPOINT / ALL_TRIALS неизменны, выходов RG и рядов RG не появилось — сверка со снимком до и после (не требует отсутствия законных записей координатора, № 204 г)."""
    before = _real_state()
    yield
    assert _real_state() == before


def _cp(root: Path) -> dict:
    return json.loads(paths(root).ckpt.read_text(encoding="utf-8"))


def _put_cp(root: Path, cp: dict) -> None:
    paths(root).ckpt.write_text(json.dumps(cp, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")


def _raises(f) -> bool:
    try:
        f()
    except SystemExit:
        return True
    return False


# ---------- N программы — только из S.RG.registered (№ 103, 178) ----------

def test_N_is_n_of_own_key_not_rows_not_max_not_dr_key():
    res = master_res()
    cp = _cp(master_root())
    assert res["N"] == 1098 == cp["S.RG.registered"]["n"]
    assert max(v["n"] for k, v in cp.items() if k.endswith(".registered") and isinstance(v, dict) and "n" in v) >= 7000        # максимум по ключам ≠ 1098 в этом корне
    assert cp["S.W15.DR.registered"]["n"] == 1091 and res["N"] not in (8, 1091, 7000)
    m = res["main"]
    assert (m["n_holm"] == 1098).all() and np.array_equal(m["p_N"].to_numpy(float), np.minimum(1.0, 1098 * m["p_dm"].to_numpy(float)))
    assert "n = 1098" in m["family_b"].iloc[0] and m["family_a"].iloc[0] == "Холм внутри 8 строк пилота RG"


@pytest.mark.parametrize("new,label", [("N=len(T.ROWS)", "N = числу строк"), ("N=max(v[\"n\"] for k, v in cp.items() if k.startswith(\"S.\") and k.endswith(\".registered\"))", "максимум по ключам"),
                                       ("N=inp[\"N\"]", "N из ключа DR (1091)")])
def test_N_mutants_are_caught(new, label):
    mt = mutant("drg_eval", "N=reg[\"n\"]", new, tag=label)
    res = mt.compute(paths(master_root()))
    assert res["N"] != 1098 and not np.array_equal(res["main"]["p_N"].to_numpy(float), master_res()["main"]["p_N"].to_numpy(float)), label


def _bad_key(**kw):
    k = dict(n_base=1095, n=1098, n_wide_base=3927, n_wide=3953, rows=3, ids=list(GOOD_IDS))
    k.update(kw)
    return k


@pytest.mark.parametrize("key", [None, _bad_key(n=1091), _bad_key(ids=["RG-e", "RG-r"]), _bad_key(rows=2, n=1097), _bad_key(n_wide=3930), _bad_key(n="1098"), _bad_key(ids=["RG-e", "RG-r", "RG-x"])])
def test_registered_refusals_by_compute(tmp_path, key):
    root = fresh_root(tmp_path)
    cp = _cp(root)
    if key is None:
        del cp["S.RG.registered"]
    else:
        cp["S.RG.registered"] = key
    _put_cp(root, cp)
    assert _raises(lambda: EV.compute(paths(root)))


@pytest.mark.parametrize("old,new", [("if k[\"n\"] != k[\"n_base\"] + k[\"rows\"] or k[\"n_wide\"] < k[\"n_wide_base\"] + 2 * k[\"rows\"]:", "if False:"),
                                     ("if sorted(k[\"ids\"]) != sorted(IDS) or k[\"rows\"] != len(IDS):", "if False:")])
def test_registered_mutants_are_caught(old, new):
    mt = mutant("drg_eval", old, new)
    cp1, cp2 = {"S.RG.registered": _bad_key(n=1091)}, {"S.RG.registered": _bad_key(ids=["RG-e", "RG-r", "RG-x"])}
    assert _raises(lambda: EV.registered(cp1)) and _raises(lambda: EV.registered(cp2))
    assert not (_raises(lambda: mt.registered(cp1)) and _raises(lambda: mt.registered(cp2)))


def test_compute_refusals_admit_ties_and_series(tmp_path):
    root = fresh_root(tmp_path)
    ps = paths(root)
    adm = root / EV.REP / "ADMIT.json"
    adm.unlink()
    assert _raises(lambda: EV.compute(ps))
    adm.write_text(json.dumps(dict(v="drg-admit-1", admitted=True, fail={}), ensure_ascii=False), encoding="utf-8")
    cp = _cp(root)
    cp["S.RG.registered"]["admit_sha256"] = "0" * 64
    _put_cp(root, cp)
    assert _raises(lambda: EV.compute(ps))                                                      # sha ADMIT.json ≠ ключу регистрации
    cp["S.RG.registered"].pop("admit_sha256")
    _put_cp(root, cp)
    t4 = root / "docs/otchety/harj_struct/DRE/DX/DX_T4.csv"
    txt = t4.read_text(encoding="utf-8")
    df = pd.read_csv(t4, comment="#")
    row = df[(df["feature"] == "f") & (df["value"] == "RV_d верх")].iloc[0]
    t4.write_text(txt.replace(",%d," % int(row["n"]), ",%d," % (int(row["n"]) + 1), 1), encoding="utf-8")
    assert _raises(lambda: EV.compute(ps))                                                      # счёты метки ≠ DX_T4.csv
    t4.write_text(txt, encoding="utf-8")
    a = pd.read_parquet(root / EV.DATA / "RG-e.parquet")
    a.loc[5, "F"] = a.loc[5, "F"] * 1.0000001
    a.to_parquet(root / EV.DATA / "RG-e.parquet")
    assert _raises(lambda: EV.compute(ps))                                                      # строка ≠ источнику побитно


# ---------- запись: ключ S.RG.eval раньше таблиц с p ----------

def _order(mod, ps):
    """Порядок записей `write`: [(имя, есть ли ключ S.RG.eval в CHECKPOINT в этот момент)]."""
    log, orig = [], mod._put

    def rec(p, s):
        orig(p, s)
        log.append((Path(p).name, "S.RG.eval" in ps.ckpt.read_text(encoding="utf-8")))
    mod._put = rec
    try:
        mod.write(ps)
    finally:
        mod._put = orig
    return log


def test_write_puts_key_before_any_table_with_p_and_everything_else_bitwise(tmp_path):
    root = fresh_root(tmp_path)
    ps = paths(root)
    cp0, tr0 = _cp(root), hashlib.sha256(ps.trials.read_bytes()).hexdigest()
    log = _order(EV, ps)
    assert log[0] == ("CHECKPOINT.json", True) and {n for n, _ in log[1:]} == set(EV.OUT) | {EV.REPORT} and len(log) == 7
    assert all(has for _, has in log), log                                                       # ключ раньше любого файла с p
    cp1 = _cp(root)
    assert {k: v for k, v in cp1.items() if k != "S.RG.eval"} == cp0 and hashlib.sha256(ps.trials.read_bytes()).hexdigest() == tr0
    k, d = cp1["S.RG.eval"], root / EV.REP
    assert k["n_holm"] == 1098 and set(k["outputs_sha256"]) == set(EV.OUT) | {EV.REPORT}
    assert all(hashlib.sha256((d / n).read_bytes()).hexdigest() == s for n, s in k["outputs_sha256"].items())
    assert k["series_sha256"] == {i: hashlib.sha256((root / EV.DATA / (i + ".parquet")).read_bytes()).hexdigest() for i in GOOD_IDS}
    here = ROOT / "models_v2/s18"
    assert k["code_sha256"] == {n: hashlib.sha256((here / n).read_bytes()).hexdigest() for n in ("drg_eval.py", "drg_eval_t.py", "drg_doc.py")}
    s1 = snapshot(root)
    EV.write(ps)                                                                                 # повторная запись — без изменений (в том числе written_at)
    assert snapshot(root) == s1


def test_mutant_key_after_tables_is_caught(tmp_path):
    mt = mutant("drg_eval", "    if KEY_EVAL not in cp:\n        new = dict(cp)\n", "    for n, s in tx.items():\n        if not (d / n).exists():\n            _put(d / n, s)\n    if KEY_EVAL not in cp:\n        new = dict(cp)\n")
    root = fresh_root(tmp_path)
    log = _order(mt, paths(root))
    assert not all(has for _, has in log) and log[0][0] != "CHECKPOINT.json"


def test_write_refuses_before_any_write_when_file_has_other_content_or_ckpt_format_bad(tmp_path):
    root = fresh_root(tmp_path)
    ps, d = paths(root), root / EV.REP
    (d / "RG_MAIN.csv").write_text("# чужое содержимое\n", encoding="utf-8")
    s0 = snapshot(root)
    assert _raises(lambda: EV.write(ps))
    assert snapshot(root) == s0 and "S.RG.eval" not in _cp(root) and not (d / "RG_YEARS.csv").exists() and not list(d.glob("*.tmp"))       # запись до отказа (№ 174)
    (d / "RG_MAIN.csv").unlink()
    ps.ckpt.write_text(json.dumps(_cp(root)), encoding="utf-8")                                  # не indent 1 / sorted keys
    s1 = snapshot(root)
    assert _raises(lambda: EV.write(ps)) and snapshot(root) == s1


def test_mutant_write_without_refusal_is_caught(tmp_path):
    mt = mutant("drg_eval", "if stale or not d.is_dir():", "if False:")
    root = fresh_root(tmp_path)
    ps, d = paths(root), root / EV.REP
    (d / "RG_MAIN.csv").write_text("# чужое содержимое\n", encoding="utf-8")
    s0 = snapshot(root)
    ok = _raises(lambda: mt.write(ps)) and snapshot(root) == s0
    assert not ok                                                                                # мутант записал бы ключ и другие таблицы — тест отказа до записи его ловит


# ---------- check: только читает; подмена числа ----------

def _assert_check_clean(mod, root):
    ps, before = paths(root), snapshot(root)
    bad = mod.check(ps)
    assert bad == [], bad
    assert snapshot(root) == before, "проверка изменила файлы (№ 123)"


def test_check_after_write_is_clean_reads_only_and_before_write_flags_missing_key(tmp_path):
    root = fresh_root(tmp_path)
    ps, s0 = paths(root), snapshot(root)
    bad = EV.check(ps)
    assert any("нет ключа S.RG.eval" in b for b in bad) and snapshot(root) == s0                # ничего не пишет и до записи
    EV.write(ps)
    _assert_check_clean(EV, root)


def test_mutant_check_that_writes_is_caught(tmp_path):
    mt = mutant("drg_eval", "    tx = texts(res)\n    for n, s in tx.items():\n        p = d / n\n", "    tx = texts(res)\n    (ps.root / \"STRAY_CHECK.txt\").write_text(\"x\")\n    for n, s in tx.items():\n        p = d / n\n")
    root = fresh_root(tmp_path)
    EV.write(paths(root))
    with pytest.raises(AssertionError):
        _assert_check_clean(mt, root)


def test_check_catches_substituted_number_in_csv_report_and_key_sha(tmp_path):
    root = fresh_root(tmp_path)
    ps, d = paths(root), root / EV.REP
    res = EV.write(ps)
    r1 = res["main"].iloc[0]
    for name, old, new in (("RG_MAIN.csv", "%.12g" % r1["delta_pct"], "%.12g" % (r1["delta_pct"] + 1e-6)), ("RG_REPORT.md", "−0,376", "−0,377"),
                           ("RG_YEARS.csv", "%.12g" % res["years"]["delta_pct"].dropna().iloc[0], "%.12g" % (res["years"]["delta_pct"].dropna().iloc[0] + 1e-6))):
        f = d / name
        txt = f.read_text(encoding="utf-8")
        assert old in txt, (name, old)
        f.write_text(txt.replace(old, new, 1), encoding="utf-8")
        bad = EV.check(ps)
        assert any(name in b for b in bad), (name, bad)
        f.write_text(txt, encoding="utf-8")
        assert EV.check(ps) == []
    cp = _cp(root)
    cp["S.RG.eval"]["outputs_sha256"]["RG_MAIN.csv"] = "0" * 64
    _put_cp(root, cp)
    assert any("sha ≠ ключу" in b for b in EV.check(ps))


def test_mutant_check_without_comparison_is_caught(tmp_path):
    mt = mutant("drg_eval", "if not p.exists() or p.read_text(encoding=\"utf-8\") != s:", "if not p.exists():")
    root = fresh_root(tmp_path)
    ps, d = paths(root), root / EV.REP
    EV.write(ps)
    f = d / "RG_MAIN.csv"
    f.write_text(f.read_text(encoding="utf-8").replace("-1.2", "-1.3", 1), encoding="utf-8")
    cp = _cp(root)                                                                               # согласованная подмена: sha в ключе подогнан под файл (№ 182 б) — второй слой слеп
    cp["S.RG.eval"]["outputs_sha256"]["RG_MAIN.csv"] = hashlib.sha256(f.read_bytes()).hexdigest()
    _put_cp(root, cp)
    assert EV.check(ps) and not mt.check(ps)                                                     # честный check видит подмену пересчётом, мутант — нет


def test_series_changed_after_write_is_refused_by_key_sha_or_source(tmp_path):
    root = fresh_root(tmp_path)
    ps = paths(root)
    EV.write(ps)
    a = pd.read_parquet(root / EV.DATA / "RG-s.parquet")
    a.loc[400, "F"] = a.loc[400, "F"] * 1.0000001
    a.to_parquet(root / EV.DATA / "RG-s.parquet")
    assert _raises(lambda: EV.check(ps))
