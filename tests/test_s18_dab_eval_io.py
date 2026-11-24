"""AB, Т-В, `dab_eval` (STAT_PLAN разд. 4, 9, 10, 11): `registered` (N только из S.AB.registered), `compute` (ключ S.AB.eval и ADMIT до таблиц с p, sha рядов и кода, N не из ключей UE / DR / максимума),
`write` (все таблицы в памяти до первой записи, отказ до записи, CHECKPOINT / ALL_TRIALS не тронуты), `check` (только читает, согласованная подмена таблицы и ключа — № 182 б, № 123), CLI. Мутанты — копии
`dab_eval` в scratchpad. Корни — только во временном каталоге scratchpad `tv/`; боевых AB_* нет."""
import ast
import copy
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from s18_dab_eval_helpers import CAUGHT, IDS, MUT_DIR, N_AB, N_UE, ROOT, ctx, make_root, mutant, snap, tol  # noqa: E402
from s18_dab_helpers import guard  # noqa: E402,F401
from _pytest.outcomes import Failed  # noqa: E402
from models_v2.s18 import dab_eval as EV  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")
GOT = CAUGHT + (Failed, AttributeError, OSError)


def _dig(x) -> bytes:
    import hashlib

    import numpy as np
    import pandas as pd
    if isinstance(x, dict):
        return b"{" + b",".join(str(k).encode() + b":" + _dig(v) for k, v in sorted(x.items(), key=lambda kv: str(kv[0]))) + b"}"
    if isinstance(x, pd.DataFrame):
        return hashlib.sha1(pd.util.hash_pandas_object(x, index=True).to_numpy().tobytes() + str(list(x.columns)).encode()).digest()
    if isinstance(x, (np.ndarray, pd.Series, pd.Index)):
        a = np.asarray(x)
        return hashlib.sha1(a.tobytes() if a.dtype != object else repr(a.tolist()).encode()).digest() + str(a.dtype).encode()
    return repr(x).encode()


@pytest.fixture(autouse=True, scope="module")
def _pure_tables_cached():
    """Функции таблиц `dab_eval_t` чистые; в проверках `dab_eval` одни и те же входы считаются много раз — повтор берётся из кэша по sha входов (честный модуль не меняется; мутанты `dab_eval_t` здесь не проверяются)."""
    from models_v2.s18 import dab_eval_t as T
    names, old, store = ("main_rows", "bound_rows", "years", "act", "mult", "coef", "answers"), {}, {}
    for nm in names:
        f = old[nm] = getattr(T, nm)

        def wrap(*a, _f=f, _nm=nm):
            k = (_nm, b"|".join(_dig(x) for x in a))
            if k not in store:
                store[k] = _f(*a)
            return store[k].copy()
        setattr(T, nm, wrap)
    yield
    for nm, f in old.items():
        setattr(T, nm, f)
KEYS = (EV.KEY_REG, "S.UE.registered")
REG = dict(n_base=N_UE, n=N_AB, n_wide_base=3959, n_wide=3967, rows=4, ids=list(IDS))


@pytest.fixture(autouse=True)
def _tol():
    with tol():
        yield


def fresh(**kw):
    MUT_DIR.mkdir(parents=True, exist_ok=True)
    return make_root(ctx()["L"], Path(tempfile.mkdtemp(prefix="io_", dir=str(MUT_DIR))) / "root", **kw)


def outs(ps):
    return sorted(p.name for p in ps.doc.glob("*") if p.name.startswith("AB_"))


def raises(fn, frag):
    with pytest.raises(SystemExit, match=frag):
        fn()


def sc_registered(mod):
    assert mod.registered({mod.KEY_REG: REG})["n"] == N_AB
    raises(lambda: mod.registered({}), "нет S.AB.registered")
    raises(lambda: mod.registered({"S.UE.registered": dict(REG, n=N_UE)}), "нет S.AB.registered")                 # N ключа UE не подходит
    raises(lambda: mod.registered({"S.W15.DR.registered": dict(REG, n=1091)}), "нет S.AB.registered")
    raises(lambda: mod.registered({mod.KEY_REG: dict(REG, n=1104)}), "n ≠ n_base")
    raises(lambda: mod.registered({mod.KEY_REG: dict(REG, n=1106)}), "n ≠ n_base")
    raises(lambda: mod.registered({mod.KEY_REG: dict(REG, n_wide=3966)}), "n_wide")
    raises(lambda: mod.registered({mod.KEY_REG: dict(REG, ids=["UE-x", "UE-c", "UE-k", "UE-z"])}), "ids")
    raises(lambda: mod.registered({mod.KEY_REG: dict(REG, rows=3, n=1104, ids=["AB-j", "AB-a", "AB-b"])}), "ids")
    raises(lambda: mod.registered({mod.KEY_REG: dict(REG, n="1105")}), "нет S.AB.registered")
    assert mod.registered({mod.KEY_REG: dict(REG, n_wide=3970)})["n_wide"] == 3970                              # n_wide ≥ n_wide_base + 2·rows допускается


def test_registered_known():
    sc_registered(EV)


def sc_refusals(mod):
    ps, L = fresh(keyed=False)
    raises(lambda: mod.compute(ps, L), "нет ключа S.AB.eval")
    raises(lambda: mod.write(ps, L), "нет ключа S.AB.eval")
    assert [p.name for p in ps.doc.glob("*")] == ["ADMIT.json"]                                                  # таблицы с p не появились до ключа
    ps, L = fresh(admit=False)
    raises(lambda: mod.compute(ps, L), "нет ADMIT.json")
    ps, L = fresh()
    bad = copy.deepcopy(L)
    bad["shas"] = dict(bad["shas"], **{"AB-j": "x"})
    raises(lambda: mod.compute(ps, bad), "sha рядов AB")
    bad = copy.deepcopy(L)
    bad["cp"][EV.KEY_EVAL]["code_sha256"]["dab_eval_t.py"] = "x"
    raises(lambda: mod.compute(ps, bad), "sha кода")
    raises(lambda: mod.write(ps, bad), "sha кода")
    assert outs(ps) == []
    ps.passport.write_text('{"sha256": {"series": {"AB-j": "z"}}}', encoding="utf-8")                             # паспорт расходится с рядами
    raises(lambda: mod.compute(ps, L), "паспорт")


def test_refusals_before_any_write():
    sc_refusals(EV)


def sc_N(mod):
    ps, L = fresh()
    assert L["cp"]["S.UE.registered"]["n"] == N_UE and L["cp"]["S.W15.DR.registered"]["n"] == 1091 and L["cp"]["S.ZZ_T.registered"]["n"] == 7000
    res = mod.compute(ps, L)
    assert res["N"] == N_AB and (res["main"]["n_holm"] == N_AB).all() and (res["bound"]["N"] == N_AB).all()     # N — n ключа S.AB.registered
    assert res["reg"]["n"] == N_AB and "n = %d" % N_AB in res["main"]["family_b"].iloc[0]


def test_N_from_own_registration_key():
    sc_N(EV)


def sc_cycle(mod):
    ps, L = fresh(verify="воспроизведено")
    h0 = {p.name: p.read_bytes() for p in (ps.ckpt, ps.trials)}
    res = mod.write(ps, L)
    assert outs(ps) == sorted(list(EV.OUT) + [EV.REPORT]) and res["verify"] == "проверено независимо: воспроизведено"
    assert {p.name: p.read_bytes() for p in (ps.ckpt, ps.trials)} == h0                                         # CHECKPOINT / ALL_TRIALS не тронуты
    before = snap(ps.root)
    assert mod.check(ps, L) == [] and snap(ps.root) == before                                                   # --check читает и ничего не меняет
    mod.write(ps, L)                                                                                              # то же содержимое — не ошибка
    assert snap(ps.root) == before


def test_write_check_cycle_and_files_untouched():
    sc_cycle(EV)


def sc_stale(mod):
    ps, L = fresh()
    mod.write(ps, L)
    (ps.doc / "AB_MAIN.csv").write_text("x", encoding="utf-8")
    (ps.doc / "AB_BOUND.csv").unlink()
    raises(lambda: mod.write(ps, L), "иным содержимым")
    assert not (ps.doc / "AB_BOUND.csv").exists() and (ps.doc / "AB_MAIN.csv").read_text(encoding="utf-8") == "x"       # отказ до первой записи: недостающий файл не дописан
    assert any("AB_MAIN.csv" in b for b in mod.check(ps, L))


def test_write_refuses_stale_before_writing():
    sc_stale(EV)


def sc_check_detects(mod):
    ps, L = fresh()
    mod.write(ps, L)
    tx = EV.texts(mod.compute(ps, L))
    p = ps.doc / "AB_ACT.csv"
    p.write_text(tx["AB_ACT.csv"].replace("0.2", "0.3", 1), encoding="utf-8")                                    # подмена числа в CSV
    assert any("AB_ACT.csv" in b for b in mod.check(ps, L))
    p.write_text(tx["AB_ACT.csv"], encoding="utf-8")
    rep = tx[EV.REPORT]
    d1 = EV.T.fnum(mod.compute(ps, L)["main"].iloc[0]["delta_pct"])
    (ps.doc / EV.REPORT).write_text(rep.replace(d1, "9,999", 1), encoding="utf-8")                                 # подмена числа в отчёте
    b = mod.check(ps, L)
    assert any("AB_REPORT.md" in x for x in b) and any("пересборке" in x for x in b), b
    (ps.doc / EV.REPORT).write_text(rep, encoding="utf-8")
    assert mod.check(ps, L) == []
    # согласованная подмена таблицы и ключа (№ 182 б): sha подменённого файла записан в ключ — пересчёт всё равно ловит
    p.write_text(tx["AB_ACT.csv"].replace("0.2", "0.3", 1), encoding="utf-8")
    L2 = copy.deepcopy(L)
    L2["cp"][EV.KEY_EVAL]["outputs_sha256"] = {"AB_ACT.csv": EV.C.sha(p)}
    assert any("AB_ACT.csv" in b for b in mod.check(ps, L2))
    p.write_text(tx["AB_ACT.csv"], encoding="utf-8")
    L3 = copy.deepcopy(L)
    L3["cp"][EV.KEY_EVAL]["outputs_sha256"] = {"AB_ACT.csv": "0" * 64}                                             # sha в ключе не совпадает с файлом
    assert any("sha ≠ ключу" in b and "AB_ACT.csv" in b for b in mod.check(ps, L3))
    L4 = copy.deepcopy(L)
    L4["cp"][EV.KEY_EVAL]["outputs_sha256"] = {"AB_ACT.csv": EV.C.sha(p)}
    assert mod.check(ps, L4) == []


def test_check_catches_substitutions_and_consistent_forgery():
    sc_check_detects(EV)


def sc_check_readonly(mod):
    ps, L = fresh()
    before = snap(ps.root)
    b = mod.check(ps, L)
    assert len(b) == len(EV.OUT) + 1 and all("файл ≠ пересчёту" in x for x in b)                                    # файлов нет — замечания, но ничего не создано
    assert snap(ps.root) == before and outs(ps) == []


def test_check_does_not_write_even_when_files_missing():
    sc_check_readonly(EV)


def test_head_has_status_N_key_and_code_sha():
    ps, L = fresh()
    res = EV.compute(ps, L)
    tx = EV.texts(res)
    for n, (k, v) in EV.OUT.items():
        h = tx[n].split("\n")[:4]
        assert h[0].startswith("# %s · %s · статус: разведочный пилот" % (v, n)) and "независимой проверки гипотезы нет" in h[0]
        assert "dab_eval_t.py=" in h[1] and "N программы %d из ключа S.AB.registered" % N_AB in h[3] and "ключ S.AB.eval записан 2026-11-24 12:00:00" in h[3]
        assert "AB-j=sha_AB-j" in h[2] and "B = 10000" in h[3]
    assert tx["AB_MAIN.csv"].split("\n")[4].startswith("rid,")


def test_cli_entry_point_and_usage():
    src = ast.parse((ROOT / "models_v2/s18/dab_eval.py").read_text(encoding="utf-8"))
    guard_ = [n for n in src.body if isinstance(n, ast.If) and "__main__" in ast.dump(n.test)]
    assert len(guard_) == 1 and "main" in ast.dump(guard_[0])                                                       # точка входа под __main__ (№ 187)
    assert EV.main([]) == 2 and EV.main(["--x"]) == 2 and EV.main(["--write", "--check"]) == 2
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s18.dab_eval"], cwd=str(ROOT), env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"}, capture_output=True, text=True, timeout=300)
    assert r.returncode == 2 and "использование" in r.stdout


MUT = [
    ("registered: n ≠ n_base + rows не проверяется", "reg", [('if k["n"] != k["n_base"] + k["rows"] or k["n_wide"] < k["n_wide_base"] + 2 * k["rows"]:', 'if k["n_wide"] < k["n_wide_base"] + 2 * k["rows"]:')]),
    ("registered: n_wide не проверяется", "reg", [('if k["n"] != k["n_base"] + k["rows"] or k["n_wide"] < k["n_wide_base"] + 2 * k["rows"]:', 'if k["n"] != k["n_base"] + k["rows"]:')]),
    ("registered: ids не проверяются", "reg", [('if sorted(k["ids"]) != sorted(IDS) or k["rows"] != len(IDS):', "if False:")]),
    ("registered: ключ UE вместо AB", "reg", [("k = cp.get(KEY_REG)", 'k = cp.get("S.UE.registered") or cp.get(KEY_REG)')]),
    ("compute: ключ S.AB.eval не требуется (таблицы с p до ключа)", "refuse", [("    _key_bad(ps, L)\n    fr, tp", "    fr, tp")]),
    ("compute: sha рядов ≠ ключу допущен", "refuse", [('if ek.get("series_sha256") != L["shas"]:', "if False:")]),
    ("compute: sha кода не сверяется", "refuse", [('bad = [n for n, s in (ek.get("code_sha256") or {}).items() if code.get(n) != s]', "bad = []")]),
    ("compute: нет ключа допущен (isinstance снят)", "refuse", [("    if not isinstance(ek, dict):", "    if False:")]),
    ("compute: ADMIT не требуется", "refuse", [("    if not ps.admit.exists():", "    if False:")]),
    ("compute: паспорт AB_SERIES.json не сверяется", "refuse", [('if ps.passport.exists() and json.loads', "if False and json.loads")]),
    ("N из ключа UE", "N", [('WT.losses(L["rv"], F), L["N"], fr', 'WT.losses(L["rv"], F), L["cp"]["S.UE.registered"]["n"], fr')]),
    ("N = числу строк", "N", [('WT.losses(L["rv"], F), L["N"], fr', 'WT.losses(L["rv"], F), len(T.ROWS), fr')]),
    ("N = максимум по ключам (№ 178)", "N", [('WT.losses(L["rv"], F), L["N"], fr', 'WT.losses(L["rv"], F), max(v["n"] for k, v in L["cp"].items() if k.endswith(".registered")), fr')]),
    ("N = n_wide", "N", [('WT.losses(L["rv"], F), L["N"], fr', 'WT.losses(L["rv"], F), L["reg"]["n_wide"], fr')]),
    ("write: иное содержимое не отказывает", "stale", [("    if stale or not d.is_dir():", "    if False:")]),
    ("write: дописывает ALL_TRIALS", "cycle", [("    if _hashes(ps) != h0:\n        raise SystemExit(\"CHECKPOINT/ALL_TRIALS изменились во время записи\")\n    return res",
                                               "    ps.trials.write_text(ps.trials.read_text() + 'AB-j\\n')\n    return res")]),
    ("write: пишет ключ в CHECKPOINT", "cycle", [("    if _hashes(ps) != h0:\n        raise SystemExit(\"CHECKPOINT/ALL_TRIALS изменились во время записи\")\n    return res",
                                                  "    ps.ckpt.write_text(ps.ckpt.read_text() + ' ')\n    return res")]),
    ("check: создаёт недостающий файл", "ro", [("        if not p.exists() or p.read_text(encoding=\"utf-8\") != s:\n            bad.append", "        if not p.exists():\n            _put(p, s)\n        if not p.exists() or p.read_text(encoding=\"utf-8\") != s:\n            bad.append")]),
    ("check: содержимое не сверяется с пересчётом", "det", [('if not p.exists() or p.read_text(encoding="utf-8") != s:', "if not p.exists():")]),
    ("check: sha в ключе не сверяются", "det", [('bad += ["%s: sha ≠ ключу %s" % (n, KEY_EVAL) for n, s in osha.items() if (ps.doc / n).exists() and C.sha(ps.doc / n) != s]', "pass")]),
    ("check: отчёт не сверяется с таблицами", "det", [('    if (ps.doc / REPORT).exists():\n        bad += DOC.check', '    if False:\n        bad += DOC.check')]),
    ("head: N из n_base", "head", [('ser, res["N"], KEY_REG', 'ser, res["reg"]["n_base"], KEY_REG')]),
]


HONEST = set()


def run_scenario(mod, kind):
    if kind == "reg":
        sc_registered(mod)
    elif kind == "refuse":
        sc_refusals(mod)
    elif kind == "N":
        sc_N(mod)
    elif kind == "stale":
        sc_stale(mod)
    elif kind == "cycle":
        sc_cycle(mod)
    elif kind == "ro":
        sc_check_readonly(mod)
    elif kind == "det":
        sc_check_detects(mod)
    elif kind == "head":
        ps, L = fresh()
        res = mod.compute(ps, L)
        assert "N программы %d из ключа S.AB.registered" % N_AB in mod.head("AB_MAIN.csv", "ab-main-1", res)


@pytest.mark.parametrize("name,kind,pairs", MUT, ids=[m[0] for m in MUT])
def test_eval_mutants_caught(name, kind, pairs):
    if kind not in HONEST:
        run_scenario(EV, kind)                                                                                     # честный модуль проходит сценарий (один раз на вид)
        HONEST.add(kind)
    mt =mutant("dab_eval", pairs, tag=name)
    with pytest.raises(GOT):
        run_scenario(mt, kind)


def test_check_that_writes_new_file_is_caught_by_snapshot():
    """`check` создаёт файл в каталоге документов (мутант): независимый снимок корня до и после ловит; честный — нет."""
    mt = mutant("dab_eval", [("    res = compute(ps, L)\n    for n, s in texts(res).items():", "    res = compute(ps, L)\n    _put(ps.doc / 'AB_NOTE.txt', 'x')\n    for n, s in texts(res).items():")], tag="check_writes_note")
    ps, L = fresh()
    EV.write(ps, L)
    before = snap(ps.root)
    EV.check(ps, L)
    assert snap(ps.root) == before
    r = mt.check(ps, L)
    assert snap(ps.root) != before and any("не только читает" in x for x in r)                                      # мутант оставил след; собственная проверка его тоже видит
    assert (ps.doc / "AB_NOTE.txt").exists()
