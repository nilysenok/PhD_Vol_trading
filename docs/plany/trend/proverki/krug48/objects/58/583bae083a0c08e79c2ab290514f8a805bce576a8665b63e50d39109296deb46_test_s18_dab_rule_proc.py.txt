"""AB, Т-А2: процесс `dab_rule` — `require` (сторож регистрации, N из своего ключа), `run` (отказ до первой записи № 174, повторная запись иным содержимым — отказ, tmp + replace, паспорт) (CARD разд. 5, 9 «процесс», GATES_KA2 G2, G6).
`check`, rck, CLI — `test_s18_dab_rule_chk.py`. Запись — только на временной копии корня (`Paths(root)`) в scratchpad; боевые CHECKPOINT / ALL_TRIALS / `data/regen/**` — сторож по снимку. Игрушка (MIN_POOL = 20); реальная RV не читается."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import s18_dab_rule_helpers as X

from models_v2.s18 import dab_rule as R

guard = X.guard
pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")


def fresh():
    r = X.registered_root()
    return r, X.paths(r)


def set_key(p, **kw):
    X.edit_json(p["ck"], lambda d: d["S.AB.registered"].update(kw))


def drop_lines(p, prefix: str):
    p["tr"].write_text("".join(ln for ln in p["tr"].read_text(encoding="utf-8").splitlines(True) if not ln.startswith(prefix)), encoding="utf-8")


def truthy(p) -> None:
    p["admit"].write_text('{"v": "dab-admit-1", "admitted": "false"}', encoding="utf-8")
    set_key(p, admit_sha256=X.sha(p["admit"]))


REFUSALS = {
    "нет ADMIT.json": lambda p: p["admit"].unlink(),
    "admitted = false": lambda p: p["admit"].write_text('{"v": "dab-admit-1", "admitted": false}', encoding="utf-8"),
    "admitted — непустая строка": truthy,
    "ADMIT.json изменён после ключа": lambda p: p["admit"].write_text('{"v": "dab-admit-1", "admitted": true, "x": 1}', encoding="utf-8"),
    "нет ключа": lambda p: X.edit_json(p["ck"], lambda d: d.pop("S.AB.registered")),
    "n = 1101 (ключ UE)": lambda p: set_key(p, n=1101),
    "n = числу строк реестра": lambda p: set_key(p, n=len(p["tr"].read_text(encoding="utf-8").splitlines()) - 1),
    "n = максимум по ключам + 4": lambda p: set_key(p, n=2004),
    "reg_sha256 чужой": lambda p: set_key(p, reg_sha256="0" * 64),
    "REG.json изменён": lambda p: p["reg"].write_text(p["reg"].read_text(encoding="utf-8") + " ", encoding="utf-8"),
    "ids неполны": lambda p: set_key(p, ids=["AB-j", "AB-a", "AB-b"]),
    "AB-c нет в ALL_TRIALS": lambda p: drop_lines(p, "AB-c,"),
    "AB-строк в ALL_TRIALS нет": lambda p: drop_lines(p, "AB-"),
}


def scen_require(mod) -> None:
    r, p = fresh()
    k = mod.require(mod.Paths(r))
    assert k["n"] == 1105 and k["ids"] == list(R.IDS) and k["admit_sha256"] == X.sha(p["admit"]), "честная регистрация"
    r2, p2 = fresh()
    with p2["tr"].open("a", encoding="utf-8") as fh:
        fh.write("".join("ZZ%d,позже,ф,п,зарегистрирована,25.11.2026 10:00:00\n" % i for i in range(5)))
    assert mod.require(mod.Paths(r2))["n"] == 1105, "id по значению, не по позиции: строки после AB не мешают"
    for nm, edit in REFUSALS.items():
        rc, pc = fresh()
        edit(pc)
        X.refuses(lambda: mod.require(mod.Paths(rc)), nm)


def stub_load(called: list):
    def load(ps):
        called.append(1)
        raise SystemExit("stub: load")
    return load


def scen_run(mod) -> None:
    W = X.world()
    D, Ms, fr0 = W["D"], W["Ms"], W["fr"]
    r, p = fresh()
    with X.mp():
        res = mod.run(r, data=D, Ms=Ms)
    assert res["written"] == list(R.IDS) and res["n_months"] == 5 and all(v > 0 for v in res["n_ab"].values()), "первая запись"
    assert sorted(q.name for q in p["out"].iterdir()) == sorted(i + ".parquet" for i in R.IDS), "файлы выхода: четыре ряда"
    pas = mod.Paths(r).passport
    assert pas == p["doc"] / "AB_SERIES.json" and pas.exists() and not list(r.rglob("*.tmp")), "паспорт есть, tmp нет"
    js = json.loads(pas.read_text(encoding="utf-8"))
    assert js["v"] == "dab-series-1" and js["sha256"]["series"] == {i: X.sha(p["out"] / (i + ".parquet")) for i in R.IDS}, "паспорт: sha рядов"
    assert set(js["sha256"]["code"]) == {"dab_core.py", "dab_rule.py"} and js["sha256"]["code"]["dab_core.py"] == X.sha(X.S18 / "dab_core.py"), "паспорт: sha кода"
    for i in R.IDS:
        f = pd.read_parquet(p["out"] / (i + ".parquet"))
        assert f.equals(fr0[i]) and f["rv"].to_numpy().tobytes() == D["rv"].tobytes() and f["F"].to_numpy().tobytes() == fr0[i]["F"].to_numpy().tobytes(), "%s: файл = ряду, rv = rck" % i
    t0 = X.tree(r)
    with X.mp():
        again = mod.run(r, data=D, Ms=Ms)
    assert again["written"] == [] and X.tree(r) == t0, "повтор тем же содержимым: ничего не записано"
    r2, p2 = fresh()                                                             # иное содержимое существующего файла
    p2["out"].mkdir(parents=True)
    other = fr0["AB-b"].copy()
    other.loc[3, "F"] = other.loc[3, "F"] * 1.001
    other.to_parquet(p2["out"] / "AB-b.parquet", index=False)
    t1 = X.tree(r2)
    with X.mp():
        X.refuses(lambda: mod.run(r2, data=D, Ms=Ms), "AB-b.parquet иного содержимого")
    assert X.tree(r2) == t1 and not list(r2.rglob("*.tmp")), "отказ до записи: ни одного нового файла"
    r3, p3 = fresh()                                                             # подмена RG / W9 / d до счёта
    t3, n = X.tree(r3), len(D["RG"])
    for nm, D3 in (("RG", dict(D, RG=D["RG"] * np.where(np.arange(n) == 3, 1.0000001, 1.0))), ("W9", dict(D, W9=D["W9"] * 1.0000001)), ("d", dict(D, d=D["d"] + np.timedelta64(1, "D")))):
        with X.mp():
            X.refuses(lambda: mod.run(r3, data=D3, Ms=Ms), "подмена " + nm)
        assert X.tree(r3) == t3 and not p3["out"].exists(), "подмена %s: выход не создан" % nm
    r4 = X.mkroot()                                                              # нет регистрации: отказ до чтения rv
    called = []
    with X.patched(mod, load=stub_load(called)):
        t4 = X.tree(r4)
        X.refuses(lambda: mod.run(r4), "нет регистрации")
        assert called == [] and X.tree(r4) == t4, "require до load: чтение rv не началось"
        X.refuses(lambda: mod.run(r), "стоп-заглушка load")
        assert called == [1], "после регистрации load вызывается (проверка не вырождена)"


def test_require_honest():
    scen_require(R)


def test_run_honest():
    scen_run(R)


RQ = [
    ("req_n_not_checked", 'and k.get("n") == N_REG)', ")"),
    ("req_admit_truthy", 'ad.get("admitted") is not True', 'not ad.get("admitted")'),
    ("req_by_position", 'keep_default_na=False)["id"])', 'keep_default_na=False)["id"].iloc[-4:])'),
    ("req_missing_ids_ok", 'bad = ["нет в ALL_TRIALS.csv: %s" % miss] if miss else []', "bad = []"),
    ("req_admit_sha_ignored", 'elif isinstance(k, dict) and k.get("admit_sha256") != sha(ps.admit):', "elif False:"),
    ("req_reg_sha_ignored", 'k.get("reg_sha256") == sha(ps.reg) and ', ""),
]


@pytest.mark.parametrize("tag,old,new", RQ, ids=[m[0] for m in RQ])
def test_require_mutant_caught(tag, old, new):
    X.caught(scen_require, [(old, new)], tag)


RUN = [
    ("run_write_before_refuse", [('    if bad:\n        raise SystemExit("AB: " + "; ".join(bad) + " — запись отказана до первой записи")\n    new = _write(ps, fr, D)\n',
                                  '    new = _write(ps, fr, D)\n    if bad:\n        raise SystemExit("AB: " + "; ".join(bad) + " — запись отказана до первой записи")\n')]),
    ("run_same_always_true", [("return p.exists() and df.equals(pd.read_parquet(p))", "return True")]),
    ("run_other_content_not_refused", [("if ps.series[i].exists() and not _same(fr[i], ps.series[i])", "if False")]),
    ("run_load_before_require", [("    require(ps)\n    D = data if data is not None else load(ps)\n", "    D = data if data is not None else load(ps)\n    require(ps)\n")]),
    ("run_rewrites_existing", [("new = [i for i in IDS if not ps.series[i].exists()]", "new = list(IDS)")]),
    ("run_passport_code_core_dropped", [('for f in ("dab_core.py", "dab_rule.py")', 'for f in ("dab_rule.py",)')]),
]
# Эквивалентный мутант (не засчитывается): `run` без `ref=D` в `build` — подмену RG / W9 / DRe всё равно отказывает `series_bad(fr, D)`; разница только в том, что отказ после счёта, а не до.


@pytest.mark.parametrize("tag,pairs", RUN, ids=[m[0] for m in RUN])
def test_run_mutant_caught(tag, pairs):
    X.caught(scen_run, pairs, tag)
