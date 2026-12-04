"""xgbtik st9: `st9_otchet --otkryt --formy` открывает только названные пары (ступень × форма); сводка (`--svodka`) с восемью формами и кругами 1 и 2;
ступень T13_0 — справка: в полной таблице с пометкой, в выбор картин А и Б не входит. Известный ответ — независимый перебор по синтетическим ячейкам;
мутанты (копия пакета): T13_0 в выборе (картина А и картина Б), `--formy` открыл лишнюю форму / не ограничил список форм."""
from __future__ import annotations

import types

import pytest
import test_gl3v_xgbtik_helpers as H
import test_gl3v_xgbtik_otchet_helpers as O
from test_gl3v_xgbtik_otchet2_svodka import DA, Q, make, pc, table  # noqa: F401
from test_gl3v_xgbtik_st9_forms import eight, stages  # noqa: F401  (фикстуры)

from models_v2.gl3v.xgbtik import consts, otchet_popytki as P0, otchet_run as R0, otchet_svodka as S0, st9_forms, st9_otchet

CTXCLS = types.SimpleNamespace(Ctx=P0.Ctx)  # класс контекста до подмены P0.Ctx в тесте (monkeypatch держит подмену до конца теста)
HS = (1, 5, 22)
SC = {"T1": lambda h: 1.5, "T3a": lambda h: 1.4, "T13_0": lambda h: 1.0}  # у T13_0 мера 0 уже у exp: без фильтра она выбрана
N_IN = {"T1": 234, "T3a": 23, "T13_0": 23}
OLD4 = ("exp", "T2a", "T2b", "T2p")
C3 = ("T2c30", "T2c35", "T2c40")
OPENED = [("T1", f) for f in OLD4] + [("T13_0", f) for f in OLD4] + [("T1", f) for f in C3] + [("T3a", f) for f in C3]


@pytest.fixture(scope="module")
def cells(tmp_path_factory):
    root = tmp_path_factory.mktemp("cells9")
    with pytest.MonkeyPatch.context() as mp:  # T13_0 регистрируется только на время записи ячеек
        mp.setitem(consts.STAGES, "T13_0", ("OWN", False, None))
        for s, sc in SC.items():
            O.make_stage(root, s, sc=sc)
    return root


@pytest.fixture
def shifts(monkeypatch):
    monkeypatch.setitem(O.SHIFT, "T2p", 0.25 * O.S2TR)
    for name, c in zip(C3, (0.30, 0.35, 0.40)):
        monkeypatch.setitem(O.SHIFT, name, c * O.S2TR)


def run_flow(tmp_path, cells_dir, monkeypatch, pkg=None):
    """Круг 1: T1 и T13_0 — прежние четыре формы; круг 2: T1 и T3a — только формы Т2с. Возвращает (ctx, T, коды возврата)."""
    ctx, T = make(CTXCLS, tmp_path, cells_dir)
    mods = (P0, st9_otchet) if pkg is None else (H.mod(pkg, "otchet_popytki"), H.mod(pkg, "st9_otchet"))
    monkeypatch.setattr(mods[0], "Ctx", lambda: ctx)
    codes = [mods[1].main(["--otkryt", "--stupeni", "T1,T13_0", "--formy", ",".join(OLD4), "--krug", "1", "--da", DA]),
             mods[1].main(["--otkryt", "--stupeni", "T1,T3a", "--formy", ",".join(C3), "--krug", "2", "--da", DA])]
    return ctx, T, codes


def pairs_of(ctx):
    return [(r["stupen"], r["forma"]) for r in P0.read_table(ctx.popytki)]


def test_formy_opens_only_named_pairs(tmp_path, cells, stages, shifts, monkeypatch):
    ctx, T, codes = run_flow(tmp_path, cells, monkeypatch)
    assert codes == [0, 0] and pairs_of(ctx) == OPENED
    assert [r["popytka"] for r in P0.read_table(ctx.popytki)] == [str(i) for i in range(1, 15)]
    assert not ctx.prosmotry.exists()  # ни одного повторного просмотра: остальные пары не трогались
    k1 = sorted((r["stupen"], r["forma"]) for r in table(ctx.krug_dir(1) / "STUPENI.csv"))
    k2 = sorted((r["stupen"], r["forma"]) for r in table(ctx.krug_dir(2) / "STUPENI.csv"))
    assert k1 == sorted(OPENED[:8]) and k2 == sorted(OPENED)  # у T3a в круге 2 только Т2с
    before = ctx.popytki.read_bytes()
    assert st9_otchet.main(["--otkryt", "--stupeni", "T3a", "--formy", "T2c35", "--krug", "2", "--da", DA]) == 0  # повтор: пара уже есть
    assert ctx.popytki.read_bytes() == before  # новых попыток нет; файл не переписан
    assert [(r["stupen"], r["forma"], r["primechanie"]) for r in table(ctx.prosmotry)] == [("T3a", "T2c35", "повторный просмотр")]


def b_of(T, s, f, hs=HS):
    return max(max(0.0, O.m17(O.brute(SC[s](h), f, "full" if w == "full" else "2019")) / T[(w, h)] - 1.0) for h in hs for w in ("full", "test2019"))


def expected_picks(T, with_ref):
    """Независимый расчёт картин А и Б по всем открытым парам (с T13_0 или без неё)."""
    pairs = [p for p in OPENED if with_ref or p[0] != "T13_0"]
    dev = lambda s, f, h: O.m17(O.brute(SC[s](h), f, "dev"))  # noqa: E731

    def group(m):
        lo = min(m.values())
        return [k for k in pairs if round(m[k] - lo, 12) < 0.001]

    g = group({k: b_of(T, *k) for k in pairs})
    rank = lambda k: sum(1 + sum(dev(*o, h) < dev(*k, h) for o in g) for h in HS) / 3  # noqa: E731
    a = min(g, key=lambda k: (rank(k), N_IN[k[0]], k))
    b = {h: min(group({k: b_of(T, *k, hs=(h,)) for k in pairs}), key=lambda k: (dev(*k, h), N_IN[k[0]], k)) for h in HS}
    return a, b


def picks_from(ctx):
    rows = table(ctx.doc / "svodka/VYBOR.csv")
    return ([(r["stupen"], r["forma"]) for r in rows if r["kartina"] == "A"][0], {int(r["h"]): (r["stupen"], r["forma"]) for r in rows if r["kartina"] == "B"})


def test_svodka_eight_forms_t13_0_is_reference(tmp_path, cells, stages, shifts, monkeypatch):
    ctx, T, _ = run_flow(tmp_path, cells, monkeypatch)
    a_ref, b_ref = expected_picks(T, True)
    a, b = expected_picks(T, False)
    assert a_ref[0] == "T13_0" and all(v[0] == "T13_0" for v in b_ref.values()) and (a, b) != (a_ref, b_ref)  # сценарий различает: T13_0 — лучшая по мере
    pop = ctx.popytki.read_bytes()
    assert st9_otchet.main(["--svodka"]) == 0 and ctx.popytki.read_bytes() == pop  # попыток нет
    assert picks_from(ctx) == (a, b) and all(s != "T13_0" for s, _ in [picks_from(ctx)[0], *picks_from(ctx)[1].values()])
    pars = table(ctx.doc / "svodka/VSE_PARY.csv")
    assert {(r["stupen"], r["forma"]) for r in pars} == set(OPENED)  # полная таблица: все пары круга 1 и 2, включая T13_0 и формы Т2с
    assert all(r["B_pct"] == pc(b_of(T, r["stupen"], r["forma"])) for r in pars)  # мера каждой пары (в том числе Т2с) — независимый перебор
    notes = {(r["stupen"], r["forma"]): r["primechanie"] for r in pars}
    assert {v for (s, _), v in notes.items() if s == "T13_0"} == {"справка: опора без деревьев"} and {v for (s, _), v in notes.items() if s != "T13_0"} == {""}
    md = (ctx.doc / "OTCHET_TIK.md").read_text(encoding="utf-8")
    assert "справка: опора без деревьев" in md and "в выбор картин А и Б не входит" in md and "T2c35" in md
    assert table(ctx.krug_dir(1) / "STUPENI.csv")[0]["B_pct"] and len(table(ctx.krug_dir(2) / "STUPENI.csv")) == 14  # графы X-012 в кругах 1 и 2
    assert st9_otchet.main(["--svodka", "--check"]) == 0  # сверка с записанным


def test_formy_refusals_write_nothing(tmp_path, cells, stages, shifts, monkeypatch, capsys):
    ctx, _ = make(P0, tmp_path, cells)
    monkeypatch.setattr(P0, "Ctx", lambda: ctx)
    base = ["--stupeni", "T1", "--krug", "1", "--da", DA]
    for argv, text in [(["--otkryt", "--formy", "T2c99"] + base, "T2c99"), (["--otkryt", "--formy", ""] + base, "неизвестные формы"),
                       (["--otkryt", "--formy"] + base, "без списка"), (["--check", "--formy", "T2c30", "--krug", "1"], "только с --otkryt"),
                       (["--otkryt", "--formy", "T2v"] + base, "остатки Т2в ступени T1")]:  # у синтетической T1 остатков Т2в нет
        assert st9_otchet.main(argv) == 2 and text in capsys.readouterr().out
    assert not ctx.popytki.exists() and not ctx.prosmotry.exists() and not ctx.krug_dir(1).exists()


def opened(tmp_path, cells, monkeypatch, pkg=None):
    """Открыть круги 1 и 2 в данном пакете (None — настоящий); вернуть (коды, пары POPYTKI, число строк PROSMOTRY)."""
    ctx, _, codes = run_flow(tmp_path, cells, monkeypatch, pkg)
    return codes, pairs_of(ctx), len(table(ctx.prosmotry)) if ctx.prosmotry.exists() else 0


def test_formy_mutants_caught(tmp_path, cells, stages, shifts, monkeypatch):
    ok = opened(tmp_path / "ok", cells, monkeypatch)
    assert ok == ([0, 0], OPENED, 0)
    for i, (old, new) in enumerate([
            ("tuple(f for f in st9_forms.FORMS8 if f in names)", 'tuple(f for f in st9_forms.FORMS8 if f in names or f == "T2p")'),  # --formy открыл лишнюю форму
            ("P.FORMS = formy", "pass")]):  # --formy не ограничил список форм (откроются все восемь; у синтетической T1 нет остатков Т2в — отказ)
        bad = opened(tmp_path / f"mut{i}", cells, monkeypatch, H.mutant(tmp_path / f"m{i}", "st9_otchet.py", old, new))
        assert bad != ok, (i, old[:40])


def test_selection_mutants_caught(tmp_path, cells, stages, shifts, monkeypatch):
    """T13_0 в выбор картин: отсечка по справке убрана целиком / только в картине Б / только в картине А — выбор меняется на T13_0."""
    ctx, T, _ = run_flow(tmp_path, cells, monkeypatch)
    _, R = S0.state(ctx, Q)
    from models_v2.gl3v.xgbtik import otchet_metrika as M0, otchet_tablicy as T0
    Tg, cs = M0.load_targets(ctx.tseli), T0.cands(R)
    pick = lambda mod: (mod.pick_a(cs, Tg).key, {h: c.key for h, c in mod.pick_b(cs, Tg).items()})  # noqa: E731
    from models_v2.gl3v.xgbtik import otchet_odnost as O0
    ok = pick(O0)
    assert ok[0][0] != "T13_0" and all(k[0] != "T13_0" for k in ok[1].values())
    cut = "    cands = [c for c in cands if c.key[0] not in SPRAVKA]\n    pool = [c for c in cands if not c.pooled]\n"
    for i, (old, new) in enumerate([('SPRAVKA = ("T13_0",)', "SPRAVKA = ()"), (cut + "    out = {}", "    pool = [c for c in cands if not c.pooled]\n    out = {}"),
                                    (cut + "    if not pool", "    pool = [c for c in cands if not c.pooled]\n    if not pool")]):
        bad = pick(H.mod(H.mutant(tmp_path / f"m{i}", "otchet_odnost.py", old, new), "otchet_odnost"))
        assert bad != ok and "T13_0" in [bad[0][0]] + [k[0] for k in bad[1].values()], i
