"""AB, Т-А2: `dab_rule.check` — только читает (№ 123): снимок дерева до и после равен, ряды есть — пересчёт и равенство файлам, нет — синтетика; вложения; мутант «check пишет» (CARD разд. 9 «процесс», GATES_KA2 G3).
Запись — только на временной копии корня в scratchpad; игрушка (MIN_POOL = 20); реальная RV не читается."""
from __future__ import annotations

import pandas as pd
import pytest
import s18_dab_rule_helpers as X

from models_v2.s18 import dab_rule as R

guard = X.guard
pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")


def _nest_probe(mod) -> None:
    W = X.world()
    with X.mp():
        assert mod._nest_bad(W["Ms"], W["D"]) == [], "вложения честного пути"
        orig = mod.build
        ignore = lambda d, tp, rv, Ms, top=None, kinds=R.IDS, x_of=None, pool=None, ref=None: orig(d, tp, rv, Ms, top, kinds, None, None, ref)         # noqa: E731
        with X.patched(mod, build=ignore):
            assert len(mod._nest_bad(W["Ms"], W["D"])) >= 4, "build игнорирует x_of / pool — вложение обязано быть нарушено"


def scen_check(mod) -> None:
    W = X.world()
    D, Ms = W["D"], W["Ms"]
    r = X.registered_root()
    p = X.paths(r)
    t0 = X.tree(r)
    with X.mp():
        assert mod.check(r, data=D, Ms=Ms) == [] and X.tree(r) == t0, "без рядов: замечаний нет, дерево равно"
        mod.run(r, data=D, Ms=Ms)
        t1 = X.tree(r)
        assert mod.check(r, data=D, Ms=Ms) == [] and X.tree(r) == t1, "с рядами: замечаний нет, дерево равно"
        bad = mod.check(r, data=dict(D, ell=~D["ell"]), Ms=Ms)
        assert any("метка drg_rule.labels(Y) ≠ метке генератора" in b for b in bad), "метка генератора ≠ метке по Y"
        f = pd.read_parquet(p["out"] / "AB-a.parquet")
        f.loc[2, "F"] = f.loc[2, "F"] * 1.0000001
        f.to_parquet(p["out"] / "AB-a.parquet", index=False)
        t2 = X.tree(r)
        assert any("AB-a: файл ≠ пересчёту" in b for b in mod.check(r, data=D, Ms=Ms)) and X.tree(r) == t2, "подмена ряда замечена, не исправлена"
        (p["out"] / "AB-c.parquet").unlink()
        assert any("есть только ряды" in b for b in mod.check(r, data=D, Ms=Ms)), "неполный набор рядов"
    _nest_probe(mod)


def test_check_honest():
    scen_check(R)


WR = 'ps.trials.write_text(ps.trials.read_text(encoding="utf-8") + "x\\n", encoding="utf-8")\n'
CHK = [
    ("check_writes", [("    before, bad = _snap(ps), []\n", "    before, bad = _snap(ps), []\n    " + WR)]),
    ("check_file_not_compared", [("if have and not _same(a[i], ps.series[i])", "if False")]),
    ("check_label_not_compared", [('if "ell" in D and not _beq(GR.labels(D["d"], D["tp"], D["rv"])["top"], D["ell"]):', "if False:")]),
    ("check_partial_ignored", [("if have and len(have) < len(IDS):", "if False:")]),
    ("check_nest_always_ok", [('out += ["вложение %s: %s ≠ RG побитно" % (nm, i) for i in IDS if not _beq(fr[i]["F"].to_numpy(np.float64), D["RG"])]', "pass")]),
    ("check_snapshot_blind_and_writes", [("[ps.ckpt, ps.trials, ps.reg, ps.admit, ps.passport, ps.rgdoc, *ps.inp.values(), *ps.series.values()]", "[ps.reg]"),
                                         ("    before, bad = _snap(ps), []\n", "    before, bad = _snap(ps), []\n    " + WR)]),
]


@pytest.mark.parametrize("tag,pairs", CHK, ids=[m[0] for m in CHK])
def test_mutant_caught(tag, pairs):
    X.caught(scen_check, pairs, tag)
