"""AL-SYN-T, тестировщик: синтетика не читает реальную RV — AL-M7 (S_AL_SPEC разд. 4, 5.1, 8; GATES_AL Y.G3). Проверки: (1) AST-сканер `al_syn_chk.bad_refs` пуст на al_syn, al_tune, al_world, al_rule (плюс независимый скан импортов)
и ловит мутанты исходника al_syn (`am_walk.ctx`, `cm_layers.inputs`, `x1_w3_core.load`, `from … import ctx`); (2) растяжка на запрещённые функции во время `one` на заглушённом проходе: любой вызов — AssertionError, мутант al_syn с вызовом ловится;
(3) под сторожем `amd_guard` реальный `al_world.ctx("AM", Y)` не читает rv (`leaked() == []`) и кладёт в rv именно Y; мутант «rv не заменён» (`x["rv"] = 7`) ловится; (4) `al_syn_chk.check_iso` на заглушённом проходе чист и
ловит три мутанта: сторож снят из входа al_syn, rv окна не заменён, проверочный набор заменён настроечным. Ничего не пишется (класс № 145); состояние процесса возвращается (`sys.modules`, сторож, кэши миров — № 185)."""
import ast
import importlib

import numpy as np
import pytest

import test_s18_al_h as H
import test_s18_al_syn_h as SH
import test_s18_al_syn_state as ST

N = 2198
FORBID = (("models_v2.s18", "am_walk"), ("models_v2.s16", "x1_w3_core"), ("models_v2.s18", "cm_layers"))


@pytest.fixture(scope="module", autouse=True)
def _env():
    yield
    SH.reset()


@pytest.mark.parametrize("short", ["syn", "tune", "world", "rule"])
def test_ast_no_forbidden_references_in_honest_modules(short):
    chk = SH.C()
    src = H.real_source(short)
    assert chk.bad_refs(src) == []
    imported = set()
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.Import):
            imported |= {a.name.split(".")[-1] for a in n.names}
        if isinstance(n, ast.ImportFrom):
            imported |= {a.name for a in n.names} | {(n.module or "").split(".")[-1]}
    assert not imported & {"am_walk", "x1_w3_core", "cm_layers"}, imported


IMP = ("from models_v2.s18 import al_rule as AR", "from models_v2.s18 import al_rule as AR\n%s")
CALL = "return AR.walk2(AW.ctx(kind, y))"
MUT_SRC = {
    "am_walk.ctx": ("from models_v2.s18 import am_walk as W", "return AR.walk2(W.ctx(kind))"),
    "cm_layers.inputs": ("from models_v2.s18 import cm_layers as W", "return AR.walk2(W.inputs(kind))"),
    "x1_w3_core.load": ("from models_v2.s16 import x1_w3_core as W", "return AR.walk2(W.load(kind))"),
    "from-import": ("from models_v2.s18.am_walk import ctx as W", "return AR.walk2(W(kind))"),
}


@pytest.mark.parametrize("name", list(MUT_SRC))
def test_mutation_m7_forbidden_call_in_al_syn_source_is_caught_by_scanner(name):
    imp, call = MUT_SRC[name]
    src = H.edited(H.real_source("syn"), [(IMP[0], IMP[1] % imp, 1), (CALL, call, 1)])
    assert SH.C().bad_refs(src), "AL-M7 «%s» не пойман AST-сканером" % name


@pytest.mark.parametrize("name", list(MUT_SRC))
def test_mutation_m7_runtime_tripwire_catches_forbidden_call_during_one(monkeypatch, tmp_path, name):
    """Растяжка: запрещённые функции подменены на AssertionError; честный `one` проходит, мутант al_syn — падает."""
    import test_s18_al_syn_one as O
    for mod, fn in (("models_v2.s18.am_walk", "ctx"), ("models_v2.s16.x1_w3_core", "load"), ("models_v2.s18.cm_layers", "inputs")):
        m = importlib.import_module(mod)
        monkeypatch.setattr(m, fn, lambda *a, **k: (_ for _ in ()).throw(AssertionError("AL-M7: запрещённый вызов %s" % fn)))
    S = SH.S()
    O.stub(monkeypatch, S, "mem")
    S.one(("mem", 0))                                                                              # честный: не падает
    imp, call = MUT_SRC[name]
    mod = {"am_walk.ctx": "models_v2.s18.am_walk", "cm_layers.inputs": "models_v2.s18.cm_layers", "x1_w3_core.load": "models_v2.s16.x1_w3_core", "from-import": "models_v2.s18.am_walk"}[name]
    imp = imp.replace(" as W", " as W") if name != "from-import" else "from %s import ctx as W" % mod
    with H.mutant("syn", [(IMP[0], IMP[1] % imp, 1), (CALL, call, 1)], tmp_path) as M:
        O.stub(monkeypatch, M, "mem")
        with pytest.raises(AssertionError, match="AL-M7"):
            M.one(("mem", 0))


def test_ctx_under_guard_puts_y_into_rv_and_reads_no_rv():
    from models_v2.s18 import al_world, amd_guard
    from models_v2.s18 import amd_world
    al_world._c.clear()
    amd_world._c.clear()                                   # кэши пусты: чтения parquet пойдут через сторож
    amd_guard.install()
    amd_guard.reset()
    y = np.linspace(1.0, 2.0, N)
    c = al_world.ctx("AM", y)
    assert np.array_equal(c.x["rv"].to_numpy(float), y)
    assert amd_guard.leaked() == [] and amd_guard.READ_LOG, "сторож стоит и чтения идут через него (контроль силы)"


def test_guard_refuses_explicit_rv_request():
    """Сторож — не декорация: явный запрос rv из parquet окна отклоняется (SystemExit), иначе синтетика могла бы тихо читать реальную RV."""
    import pandas as pd
    from models_v2.s18 import amd_guard, amd_world
    amd_guard.install()
    with pytest.raises(SystemExit):
        pd.read_parquet(amd_world.ROOT / amd_world.X1[0], columns=["d", "rv"])


def test_mutation_m7_rv_not_replaced_is_caught(tmp_path):
    from models_v2.s18 import amd_guard
    amd_guard.install()
    with H.mutant("world", [('x["rv"] = y ', 'x["rv"] = np.full(N, 7.0) ', 1)], tmp_path) as W:
        c = W.ctx("AM", np.full(N, 2.0))
        assert not np.all(c.x["rv"].to_numpy(float) == 2.0), "мутант: rv окна = 7, а не Y (синтетика над не тем рядом)"


def prep_iso(monkeypatch):
    from models_v2.s18 import amd_guard
    amd_guard.install()
    amd_guard.reset()
    S, chk = SH.S(), SH.C()
    ST.stub_world(monkeypatch, S)
    return S, chk


def test_check_iso_honest_clean_on_stubbed_pass(monkeypatch):
    S, chk = prep_iso(monkeypatch)
    assert chk.check_iso() == []


def test_mutation_m7_check_iso_catches_guard_removed_rv_not_replaced_and_valid_set_swapped(monkeypatch, tmp_path):
    S, chk = prep_iso(monkeypatch)
    for d in "abc":
        (tmp_path / d).mkdir()
    with H.mutant("syn", [("G.install()     # первой строкой входа, до любого чтения parquet", "pass", 1)], tmp_path / "a") as M:
        monkeypatch.setattr(chk, "S", M)
        assert any("сторож" in b for b in chk.check_iso())
    monkeypatch.setattr(chk, "S", S)
    with H.mutant("world", [('x["rv"] = y ', 'x["rv"] = np.full(N, 7.0) ', 1)], tmp_path / "b") as W:
        monkeypatch.setattr(chk, "AW", W)
        assert any("rv окна не заменён" in b for b in chk.check_iso())
    monkeypatch.setattr(chk, "AW", H.real("world"))
    with H.mutant("syn", [('AW.y_of(scen, "valid", r)', 'AW.y_of(scen, "tune", r)', 1)], tmp_path / "c") as M:
        ST.stub_world(monkeypatch, M)
        monkeypatch.setattr(chk, "S", M)
        assert any("шпион" in b for b in chk.check_iso())
