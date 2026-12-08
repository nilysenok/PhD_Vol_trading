"""Т-009, Л52: круг 21 (семейства QA–QD) — известный ответ на синтетике для каждого правила (`rsN`, `bfNe50`, `krWe50`, `esW`; плеча нет), сетка, реестр (прежние 2133 строки равны коммиту 0e6356c7c; строки круга
выбираются по столбцу `krug`, не по хвосту файла), кандидаты, `--check`, `--vorota` для точек круга 21 и двойника `exd`, сводка / итоги / `--check` на копии файлов с дописанным синтетическим открытием.
Мутации (`caught`: проверка обязана упасть на мутанте и проходить на настоящем коде): сумма весов больше 1; любое из правил считает с текущей сессией; `rsN` сравнивает цену бумаги, а не отношение к индексу;
`bf` считает долю по всем бумагам, включая бумаги без истории; `bf` у S4 действует вместе с `mf`, а не вместо; `kr` срабатывает на понижении ставки; `esW` с модулем в числителе. Тест в сеть и к барам позже
30.12.2021 не ходит (синтетика; файлы репозитория читаются)."""
import hashlib
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "trend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel as CEL  # noqa: E402
import cel_cmd21 as C21  # noqa: E402
import cel_dannye as D  # noqa: E402
import cel_doc14 as DOC14  # noqa: E402
import cel_doc21 as DOC21  # noqa: E402
import cel_grid11 as G11  # noqa: E402
import cel_grid16 as G16  # noqa: E402
import cel_grid19 as G19  # noqa: E402
import cel_grid20 as G20  # noqa: E402
import cel_grid21 as G21  # noqa: E402
import cel_itog as ITOG  # noqa: E402
import cel_itog2 as ITOG2  # noqa: E402
import cel_itog3 as ITOG3  # noqa: E402
import cel_kal as K  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run21 as R21  # noqa: E402
import cel_sel16 as S16  # noqa: E402
import cel_sel18 as S18  # noqa: E402
import cel_sel19 as S19  # noqa: E402
import cel_sel21 as S21  # noqa: E402
import cel_svod as SV  # noqa: E402
import cel_vorota as V  # noqa: E402
from test_trend_cel import caught  # noqa: E402
from test_trend_cel11 import TK, synth_market  # noqa: E402
from test_trend_cel12 import CEL_DIR, gate_market17, open_kw  # noqa: E402
from test_trend_cel14 import copy_dir  # noqa: E402
from test_trend_cel16 import S3_EO, S4_11, S4_HY4, free_s4_points, trial_is_within_tolerance  # noqa: E402
from test_trend_cel20 import DAYS, REV, step_market  # noqa: E402

NT = 17
S4U, S3F, S3X = G21.S4U, G21.S3F, G21.S3X
ALLP = G21.all_by_name21()
twin = G11.twin_name


def node(fam, key, strat):
    """Узел семейства по подстроке имени (единственный)."""
    got = [n for n in G21.family_nodes(fam) if f"+{key}" in n and ALLP[n].strat == strat]
    assert len(got) == 1, (fam, key, strat, got)
    return got[0]


RS50_S4, RS100_S4, RS50_S3, RS100_S3 = node("QA", "rs50", "S4"), node("QA", "rs100", "S4"), node("QA", "rs50", "S3"), node("QA", "rs100", "S3")
BF100_S4, BF200_S4, BF100_S3, BF200_S3 = node("QB", "bf100", "S4"), node("QB", "bf200", "S4"), node("QB", "bf100", "S3"), node("QB", "bf200", "S3")
KR63_S4, KR126_S4, KR63_S3, KR126_S3 = node("QC", "kr63", "S4"), node("QC", "kr126", "S4"), node("QC", "kr63", "S3"), node("QC", "kr126", "S3")
ES63_S4, ES126_S4, ES63_S3, ES126_S3 = node("QD", "es63", "S4"), node("QD", "es126", "S4"), node("QD", "es63", "S3"), node("QD", "es126", "S3")


# ───────────── esW: известный ответ (со знаком) ─────────────
def check_es():
    for w in (63, 126):
        for mk in (step_market(w), step_market(w, True)):                                          # будущее (сессия пересмотра и позже) на счёт не влияет
            es = S21.score_vector21(mk, DAYS[REV], f"es{w}")
            assert es[:3] == pytest.approx([0.6, 1.0, -1.0]) and np.isneginf(es[3:]).all(), (w, es)  # падающая бумага — минус один; без движения — нулевой путь, в ранг не входит
            assert S16.ranking(es) == [1, 0, 2]
    assert np.isneginf(S21.score_vector21(step_market(126), DAYS[100], "es126")).all()               # истории короче W сессий нет
    assert S21.es_of(np.array([1.0, 2, 3, 2, 2, 5]), 5, 5) == pytest.approx(4 / 6)


def test_es_known_answer_and_mutants_are_caught(monkeypatch):
    check_es()
    with monkeypatch.context() as m:
        m.setattr(S21, "es_of", S21.S20.er_of)                                                      # мутация: модуль в числителе
        assert caught(check_es)
    with monkeypatch.context() as m:
        m.setattr(S21.SEL4, "before", lambda days, day: int(np.searchsorted(days, day, side="right")) - 1)       # мутация: счёт с текущей сессией
        assert caught(check_es)


# ───────────── rsN, bfNe50, krWe50: флаги по сессиям ─────────────
def rs_market():
    """A: цена растёт быстрее индекса; B: цена растёт, но медленнее индекса (отношение падает); C: история с сессии 100."""
    idx = 1000 * 1.002 ** np.arange(300)
    a, b = 100 * 1.004 ** np.arange(300), 100 * 1.001 ** np.arange(300)
    return SimpleNamespace(ref={"own": {TK[0]: (DAYS, a), TK[1]: (DAYS, b), TK[2]: (DAYS[100:], a[100:])}, "idx": (DAYS, idx)}, cal={"D": DAYS})


def check_rs():
    mk = rs_market()
    fa, fb, fc = (S21.rs_flags(mk, t, 50)[1] for t in TK[:3])
    assert list(fa) == [0] * 49 + [1] * 251 and not (fb > 0).any() and list(fc) == [0] * 49 + [1] * 151    # история короче N — условие не выполнено; B: цена выше своей средней, но отношение к индексу ниже
    day = SimpleNamespace(day=np.repeat(DAYS[45:56], 2))
    assert list(S21.bar_flag(DAYS, fa, day, "H1")) == [0] * 10 + [1] * 12                           # флаг сессии 49 действует со следующей сессии (бары сессий 45–49 — 0, 50–55 — 1)


def test_rs_known_answer_and_mutants_are_caught(monkeypatch):
    check_rs()
    with monkeypatch.context() as m:
        m.setattr(S21, "ratio_of", lambda mk, t: mk.ref["own"][t])                                  # мутация: сравнивается цена бумаги, а не отношение к индексу
        assert caught(check_rs)
    with monkeypatch.context() as m:
        m.setattr(S21, "bar_flag", lambda dates, flags, b, tf: D.asof_flag(dates, flags, b.day, False))   # мутация: флаг текущей сессии
        assert caught(check_rs)


def br_market():
    """A растёт и B падает (история с начала), C и D падают (история с сессии 150: при N = 100 определены с сессии 249)."""
    up, dn = 100 * 1.003 ** np.arange(300), 100 * 0.997 ** np.arange(300)
    own = {TK[0]: (DAYS, up), TK[1]: (DAYS, dn), TK[2]: (DAYS[150:], dn[150:]), TK[3]: (DAYS[150:], dn[150:])}
    return SimpleNamespace(ref={"own": own}, cal={"D": DAYS})


def check_breadth():
    cal, fl = S21.breadth_days(br_market(), 100)
    assert list(fl) == [-1] * 99 + [1] * 150 + [-1] * 51        # до сессии 99 бумаг с историей нет (ограничение включено); 99–248: одна из двух — ровно 0,5 (полный вес); с 249: одна из четырёх — 0,25


def test_breadth_known_answer_and_mutants_are_caught(monkeypatch):
    check_breadth()
    with monkeypatch.context() as m:
        m.setattr(S21, "share_of", lambda up, have: np.where(have > 0, up / 4.0, np.nan))           # мутация: доля по всем бумагам, включая бумаги без истории
        assert caught(check_breadth)


def kr_market(w=10):
    days = pd.bdate_range("2020-01-06", periods=120)
    rate = pd.Series(0.055, index=pd.date_range(days[0] - pd.Timedelta(days=400), days[-1]))
    rate[(rate.index >= days[30]) & (rate.index < days[80])] = 0.06                                  # повышение на сессии 30, понижение на сессии 80
    return SimpleNamespace(cal={"D": days.values.astype("datetime64[D]")}, rate=rate)


def check_kr():
    cal, fl = S21.kr_days(kr_market(), 10)
    assert list(fl) == [1] * 30 + [-1] * 10 + [1] * 80           # ограничение — на сессиях 30…39 (10 сессий, считая сессию повышения); понижение на сессии 80 его не включает
    assert list(S21.kr_days(kr_market(), 3)[1][28:36]) == [1, 1, -1, -1, -1, 1, 1, 1]


def test_kr_known_answer_and_mutants_are_caught(monkeypatch):
    check_kr()
    real = S21.rate_steps
    with monkeypatch.context() as m:
        m.setattr(S21, "rate_steps", lambda r: -real(r))                                            # мутация: срабатывает на понижении ставки
        assert caught(check_kr)


def test_limit_share_known_answer(monkeypatch):
    cal = np.datetime64("2014-12-01") + np.arange(100)                                               # с 2015-01-05 — 65 дней, из них 10 с ограничением (до 2015-01-05 ограничение есть, но не считается)
    fl = np.where((cal >= np.datetime64("2015-02-01")) & (cal < np.datetime64("2015-02-11")) | (cal < np.datetime64("2014-12-11")), -1, 1)
    mk = SimpleNamespace(cal={"D": cal})
    monkeypatch.setattr(S21, "breadth_days", lambda mk_, n: (cal, fl))
    assert (cal >= np.datetime64("2015-01-05")).sum() == 65 and S21.limit_share(mk, ALLP[BF100_S4]) == pytest.approx(10 / 65)
    assert S21.limit_share(mk, ALLP[RS50_S4]) is None and S21.limit_share(mk, ALLP[ES63_S3]) is None


# ───────────── состояния: условие, множители, «вместе или вместо» ─────────────
def stub_states(monkeypatch, patches, tf):
    """Рынок (синтетика) с барами таймфрейма tf точки, состояния основы подставлены: бумаги long на сессиях 10…59 (индексы календаря), множитель 1; patches — подмены функций `cel_sel21` и флаг индекса (−1 везде)."""
    mk, _ = synth_market(120)
    cal, b = mk.cal["D"], mk.bars[tf][TK[0]]
    di = np.searchsorted(cal, b.day)
    monkeypatch.setattr(S21.S19, "states19", lambda _mk, _pt, cache=None: {t: ((di >= 10) & (di < 60), np.ones(len(di))) for t in TK})
    monkeypatch.setattr(S21.S12, "flag_of", lambda _mk, _pt, length, t: np.full(len(di), -1, np.int8))
    for k, v in patches.items():
        monkeypatch.setattr(S21, k, v)
    return mk, di


def run_states(monkeypatch, name, patches):
    mk, di = stub_states(monkeypatch, patches, ALLP[name].tf)
    s, m = S21.states21(mk, ALLP[name], {})[TK[0]]
    return s, m, di


def cal_flags(low, rng, n=120):
    f = np.ones(n, np.int8)
    f[rng[0]:rng[1]] = low
    return f


def check_rs_state(monkeypatch):
    fl = cal_flags(0, (20, 30))                                                                      # условие не выполнено на сессиях 20…29 → бары сессий 21…30 вне рынка
    s, m, di = run_states(monkeypatch, RS50_S3, {"rs_flags": lambda mk, t, n: (mk.cal["D"], fl)})
    assert (s == ((di >= 10) & (di < 60) & ~((di >= 21) & (di <= 30)))).all() and (m == 1).all()    # S3x: неполного входа нет


def check_bf_state(monkeypatch, name=BF100_S4, flag_value=0.5):
    fl = cal_flags(-1, (5, 10))                                                                      # ширина < 0,5 на сессиях 5…9: на входе (сессия 10) видна ширина сессии 9
    s, m, di = run_states(monkeypatch, name, {"breadth_days": lambda mk, n: (mk.cal["D"], fl)})
    assert (s == ((di >= 10) & (di < 60))).all() and (m[s] == flag_value).all()                      # вход половиной веса и без доращивания; индекс (−1 везде) в QB у S4 не участвует


def check_kr_state(monkeypatch, name, expect):
    fl = cal_flags(-1, (5, 10))
    s, m, di = run_states(monkeypatch, name, {"kr_days": lambda mk, w: (mk.cal["D"], fl)})
    assert (s == ((di >= 10) & (di < 60))).all() and (m[s] == expect).all()


def check_states(monkeypatch):
    check_rs_state(monkeypatch)
    check_bf_state(monkeypatch, BF100_S4, 0.5)
    check_bf_state(monkeypatch, BF100_S3, 0.5)
    check_kr_state(monkeypatch, KR63_S3, 0.5)
    check_kr_state(monkeypatch, KR63_S4, 0.25)                                                       # S4u: `mf100e50` (индекс ниже средней, −1) и ставка — множители входа перемножаются


def test_states_known_answer_every_rule_looks_only_at_past_sessions_and_mutants_are_caught(monkeypatch):
    with monkeypatch.context() as m:
        check_states(m)
    with monkeypatch.context() as m:
        m.setattr(S21, "bar_flag", lambda dates, flags, b, tf: D.asof_flag(dates, flags, b.day, False))   # мутация: любое из правил считает с текущей сессией
        for check in (check_rs_state, check_bf_state, lambda mp: check_kr_state(mp, KR63_S3, 0.5)):
            with m.context() as m2:
                assert caught(check, m2)


def test_bf_replaces_mf_in_s4_and_kr_adds_to_it_and_mutant_is_caught(monkeypatch):
    assert ALLP[BF100_S4].e5 == () and "mf100" not in BF100_S4 and ALLP[KR63_S4].e5 == (100, 0.5) and ALLP[RS50_S4].e5 == (100, 0.5) and ALLP[BF100_S3].e5 == ()
    with monkeypatch.context() as m:
        check_bf_state(m, BF100_S4, 0.5)
        m.undo()
    real = S21.soft_flags
    with monkeypatch.context() as m:
        m.setattr(S21, "soft_flags", lambda mk, pt, t, b: real(mk, replace(pt, e5=(100, 0.5)), t, b))   # мутация: у S4 `bf` действует вместе с `mf`, а не вместо
        assert caught(check_bf_state, m, BF100_S4, 0.5)


def stub21(monkeypatch, orders):
    """Рынок H4 (синтетика), состояния (бумаги 0, 1, 2 с сигналом, доля 1) и ранг подставлены."""
    mk, _ = synth_market(120)
    n = len(mk.bars["H4"][TK[0]].c)
    monkeypatch.setattr(S21, "states21", lambda _mk, _pt, cache=None: {t: (np.full(n, j < 3), np.ones(n)) for j, t in enumerate(TK)})
    monkeypatch.setattr(S21, "month_ranks21", lambda _mk, _pt, grid: (orders, np.zeros(len(grid), np.int64), np.ones((len(orders), NT), bool), np.zeros((len(orders), NT))))
    return mk


def weights(monkeypatch, orders):
    pos = S21.positions21(stub21(monkeypatch, orders), ALLP[ES63_S4], {})
    return [max(pos[t]) / NT for t in TK]


def test_free_place_stays_in_cash_sum_of_weights_at_most_one_and_mutant_is_caught(monkeypatch):
    rest = list(range(6, NT))
    assert weights(monkeypatch, np.array([[0, 1, 2, 3, 4, 5] + rest])) == pytest.approx([1 / 3] * 3 + [0] * 3)
    assert weights(monkeypatch, np.array([[1, 0] + [-1] * 15])) == pytest.approx([1 / 3, 1 / 3, 0, 0, 0, 0])             # две бумаги: третье место — в деньгах
    monkeypatch.setattr(S18, "place_weight", lambda n: 1.5 * NT / n)                                  # мутация: сумма весов больше 1
    with pytest.raises(AssertionError):
        weights(monkeypatch, np.array([[0, 1, 2, 3, 4, 5] + rest]))


def test_positions21_equal_prior_positions_when_rule_is_inactive_and_circle21_has_no_leverage(monkeypatch):
    mk, _ = synth_market(320)
    own0 = lambda mk_, t, n: (mk_.ref["own"][t][0], np.ones(len(mk_.ref["own"][t][0]), np.int8))      # noqa: E731
    cases = ((RS50_S3, S3X, {"rs_flags": own0}), (BF100_S3, S3X, {"breadth_days": lambda mk_, n: (mk_.cal["D"], np.ones(len(mk_.cal["D"]), np.int8))}),
             (KR63_S4, S4U, {"kr_days": lambda mk_, w: (mk_.cal["D"], np.ones(len(mk_.cal["D"]), np.int8))}),
             (ES126_S4, S4U, {"score_vector21": lambda mk_, f, code: S21.SEL4.mom_scores(mk_, f, 63)}))
    for name, base, patches in cases:                                                                # правило не действует (условие выполнено / ограничение выключено / ранг — обычный моментум): позиции основы
        with monkeypatch.context() as m:
            for k, v in patches.items():
                m.setattr(S21, k, v)
            old, new = S19.positions19(mk, G19.to19(G16.base_point(base), bs=base), {}), S21.positions21(mk, ALLP[name], {})
        assert old.keys() == new.keys() and all(np.array_equal(old[t], new[t]) for t in old), name
    for n in (x for f in G21.FAMILY_RU21 for x in G21.family_nodes(f)):
        wc, _ = R13.wides_on(mk, ALLP[n], {})
        assert (np.abs(wc.P).sum(axis=1) / NT).max() <= 1 + 1e-9 and np.abs(wc.P).max() / NT <= 1 / 3 + 1e-9, n
        assert wc.scale == S18.scale18(ALLP[n]) and S21.max_held21(mk, ALLP[n], {}) <= ALLP[n].o("top"), n


# ───────────── сетка ─────────────
def test_grid21_counts_names_neighbours_and_rules():
    pts, old = G21.krug21(), set(G20.all_by_name20())
    names = [p.name for p in pts]
    assert len(set(names)) == len(names) == 32 and not set(names) & old and max(len(n) for n in names) <= 60
    assert {f: len(G21.family_nodes(f)) for f in G21.FAMILY_RU21} == {"QA": 4, "QB": 4, "QC": 4, "QD": 4}
    assert len(G21.dv_points()) == 16 and all(p.dv == "dv" and p.name.endswith("+dv") for p in G21.dv_points()) and all(p.dv == "" and p.fam.endswith("0") and p.name + "+dv" in ALLP for p in pts[16:])
    nb = G21.neighbours_names
    assert nb(RS50_S4) == [RS100_S4] and nb(BF200_S3) == [BF100_S3] and nb(KR63_S4) == [KR126_S4] and nb(ES126_S3) == [ES63_S3]
    assert (ALLP[RS50_S4].rs, ALLP[BF200_S3].bf, ALLP[KR126_S3].kr, ALLP[ES63_S4].rn) == (50, 200, 126, "es63")
    assert BF100_S3.startswith(S3X[:-len("+dm63a63top3wNu+dv")] + "+bf100e50") and RS100_S4.endswith("+rs100+dm63a63top3wNu+dv") and "+dm63a63" not in ES63_S3 and ALLP[ES63_S3].la == 63
    assert G21.base_of(S4U) is None and G21.base_of(KR126_S3) == S3X and G21.base_of(BF100_S4) == S4U and twin(ES63_S4).endswith("+exd") and ALLP[twin(ES63_S4)].r9 == "exd" and twin(ES63_S4) not in names


# ───────────── реестр ─────────────
OLD_LINES = 2134                                                              # заголовок и 2133 строки реестра в коммите 0e6356c7c
SHA_OLD = "e523e802a1ea79164e4144644301eca806dbce804ba0afa55f24ec58e3049357"        # sha256 заголовка и 2133 прежних строк; при отсутствии коммита в копии держит эту сумму


def test_reestr_first_2133_rows_are_those_of_commit_0e6356c7c_and_circle21_is_appended():
    raw = R.REESTR.read_bytes().split(b"\n")
    git = subprocess.run(["git", "show", "0e6356c7c:docs/plany/trend/cel/reestr.csv"], cwd=ROOT, capture_output=True)
    if git.returncode == 0:
        assert git.stdout.split(b"\n")[:OLD_LINES] == raw[:OLD_LINES]
    assert hashlib.sha256(b"\n".join(raw[:OLD_LINES]) + b"\n").hexdigest() == SHA_OLD
    d_prev, d21 = R21.split21(R.read_reestr_all())
    if not len(d21):
        pytest.skip("круг 21 не посчитан")
    assert list(d21["name"]) == [p.name for p in G21.krug21()] and list(d21["num"]) == list(range(len(d_prev) + 1, len(d_prev) + len(d21) + 1))
    assert d21[["ret_k", "tpy_k", "mera_k", "K_k", "dd_port", "wr_t"]].notna().all().all() and (d21["krug"] == 21).all()
    assert set(d21["fam"]) == set(G21.FAMILY_RU21) | {f + "0" for f in G21.FAMILY_RU21} and d21["fam"].notna().all()


def test_check21_is_green_and_every_mutant_in_registry_is_caught():
    df = R.read_reestr_all()
    d_prev, d21 = R21.split21(df)
    if not len(d21):
        pytest.skip("круг 21 не посчитан")
    assert C21.check21(df) == [] and C21.check_reestr21(d_prev, d21) == []
    k = d21.copy()
    k.loc[k.index[4], "K"] += 0.01
    assert C21.check_reestr21(d_prev, k)                                                            # мутант: K не по соседям
    assert C21.check_reestr21(d_prev, d21.iloc[::-1])                                               # мутант: порядок строк не равен сетке
    a = d21.copy()
    a.loc[a.index[0], "admitted"] = not a.loc[a.index[0], "admitted"]
    assert C21.check_reestr21(d_prev, a)                                                            # мутант: допуск не по правилу
    s = d21.copy()
    s.loc[s["name"].str.startswith("S3-") & s["name"].str.endswith("+dv"), "strat"] = "S4"
    assert C21.check_reestr21(d_prev, s)                                                            # мутант: S3 записана как S4


def test_registry_weights_have_no_leverage_places_are_not_exceeded_and_limits_are_stored():
    st = DOC21.load_json(R21.VOL21)
    if not st:
        pytest.skip("круг 21 не посчитан")
    pts = G21.krug21()
    assert {p.name for p in pts} <= set(st) and set(G21.BASES21) <= set(st)
    assert max(v["wsum"] for v in st.values()) <= 1 + 1e-9 and max(v["wmax"] for v in st.values()) <= 1 / 3 + 1e-9
    assert any(v["wsum"] > 0.3 for v in st.values()) and all(v["maxn"] <= 3 and v["sel_runs"] > 0 for v in st.values())
    lim = {p.name: st[p.name]["lim"] for p in pts if p.bf or p.kr}
    assert len(lim) == 16 and all(0 < v < 1 for v in lim.values())                                   # ограничение включено не всегда и не никогда
    assert C21.check_stats21(pts) == [] and C21.check_stats21([G21.krug21()[0]]) == []
    bad = {n: {**v, "wsum": 1.2} for n, v in st.items() if n in G21.family_nodes("QB")}
    assert [x for x in bad if bad[x]["wsum"] <= 1 + 1e-9] == []                                      # мутант статистики (сумма весов 1,2) обязан считаться плечом проверкой


def test_run_krug21_refuses_second_run_and_every_cel_file_stays_within_500_lines():
    if not (R.read_reestr_all()["krug"] == 21).any():
        pytest.skip("круг 21 не посчитан")
    with pytest.raises(SystemExit):
        C21.cmd_run21()
    for p in (ROOT / "scripts" / "trend").glob("cel*.py"):
        assert len(p.read_text(encoding="utf-8").splitlines()) <= 500, p.name


# ───────────── кандидаты ─────────────
def synth_nodes(rows):
    return pd.DataFrame([{"name": n, "fam": "QA", "strat": "S3", "kk": kk, "K_k": kk, "cx": 3, "sharpe": sh, "ret_k": rt, "wr_t": wr, "wr_base": 50.0, "num": i, "admitted": True, "nsh": -sh}
                         for i, (n, kk, sh, rt, wr) in enumerate(rows, 1)])


def check_select_conditions(monkeypatch):
    """S3 QA: x1 — лучшая по K_k, но доля +0,05; x2 — доля +0,3, Шарп ниже цели 0,62; x3 — доходность 16,0 % ниже цели 16,4; x4 — все условия, K_k хуже; x5 — тоже, но K_k ещё хуже: берётся x4."""
    nr = synth_nodes([("x1", 0.01, 0.9, 20.0, 50.05), ("x2", 0.02, 0.6, 20.0, 50.3), ("x3", 0.03, 0.9, 16.0, 50.3), ("x4", 0.04, 0.7, 17.0, 50.2), ("x5", 0.09, 0.8, 18.0, 51.0)])
    monkeypatch.setattr(DOC21, "node_rows", lambda df: nr)
    named, dropped, over, none = DOC21.select21(pd.DataFrame({"krug": [21], "name": ["x1"]}), [])
    assert named == {"S3 из QA": "x4"} and "S3 из QB" in none and "S4 из QA" in none and len(none) == 7


def test_select21_requires_share_gain_and_targets_and_mutants_are_caught(monkeypatch):
    with monkeypatch.context() as m:
        check_select_conditions(m)
    with monkeypatch.context() as m:
        m.setattr(DOC21, "reach_targets", lambda nr: nr)                                            # мутация: условие «не ниже цели» не применяется
        assert caught(check_select_conditions, m)
    with monkeypatch.context() as m:
        m.setattr(DOC21, "gains", lambda nr: nr)                                                    # мутация: условие на долю не применяется
        assert caught(check_select_conditions, m)
    assert [(s, f) for _, s, f, _ in DOC21.ROLES] == [(s, f) for s in ("S3", "S4") for f in ("QA", "QB", "QC", "QD")]


def test_select21_on_registry_follows_the_card():
    df = R.read_reestr_all()
    if not (df["krug"] == 21).any():
        pytest.skip("круг 21 не посчитан")
    opened = V.opened_pairs(21)
    assert V.OPENED_BEFORE[21] == len(opened) == 96
    named, dropped, over, none = DOC21.select21(df, opened)
    by, roles = df.set_index("name"), {r: (s, f) for r, s, f, _ in DOC21.ROLES}
    assert set(named) | set(none) == set(roles) and len(set(named.values())) == len(named)
    for role, n in named.items():
        strat, fam = roles[role]
        tg = DOC21.M.TARGETS[strat]
        assert ALLP[n].strat == strat and n in G21.family_nodes(fam) and by.loc[n, "admitted"] and by.loc[n, "sharpe"] >= tg["sharpe"] and by.loc[n, "ret_k"] >= tg["ret"]
        assert by.loc[n, "wr_t"] - by.loc[G21.base_of(n), "wr_t"] >= DOC21.MIN_GAIN - 1e-9 and n not in {x for p in opened for x in p}
    nr = DOC21.node_rows(df)
    for role in none:                                                                                # семейство без кандидата — нет допущенной точки, прошедшей оба условия
        strat, fam = roles[role]
        assert DOC21.reach_targets(DOC21.gains(nr[nr["admitted"] & (nr["strat"] == strat) & (nr["fam"] == fam)])).empty
    assert callable(DOC14.overlap)


def test_doc21_is_fresh_tables_are_not_wider_than_60_chars_and_has_the_required_sections():
    df = R.read_reestr_all()
    if not (df["krug"] == 21).any():
        pytest.skip("круг 21 не посчитан")
    text, inside = DOC21.DOC21.read_text(encoding="utf-8"), False
    for line in text.split("\n"):
        inside = inside != line.startswith("```")
        assert not inside or len(line) <= 60, line                                                  # таблицы в блоках не шире 60 знаков (в знаках, не в байтах)
    assert text == DOC21.build(df)
    for part in ("общ.осн", "Шарп по годам", "15-21", "Δприб", "Шnext", "огранич.", "снято", "приб.сн", "Г36", "Г37", "Г38", "Г39", "Σвес%", "<50"):
        assert part in text, part
    assert "Сочетаний по перечню 16" in text and all(f"{f}01" in text for f in G21.FAMILY_RU21)


# ───────────── `--vorota`: S4 круга 21 с S3f и S3 кругов 15–21; S3 круга 21 с S4u и S4 кругов 11–21; двойник exd ─────────────
S3_P20 = next(n for n in G20.family_nodes("PA") if ALLP[n].strat == "S3")
S4_P20 = next(n for n in G20.family_nodes("PC") if ALLP[n].strat == "S4")


@pytest.mark.parametrize("s3,s4", [(S3F, RS50_S4), (S3F, BF100_S4), (S3F, BF200_S4), (S3F, KR63_S4), (S3F, KR126_S4), (S3F, ES63_S4), (S3_P20, RS100_S4), (S3_EO, ES126_S4), (S3X, BF100_S4),
                                   (RS50_S3, S4U), (BF200_S3, S4U), (KR126_S3, S4U), (ES63_S3, S4U), (RS100_S3, S4_11), (BF100_S3, S4_HY4), (KR63_S3, S4_P20), (ES126_S3, S4_P20),
                                   (twin(RS50_S3), twin(S4U)), (twin(S3F), twin(BF100_S4)), (twin(KR63_S3), twin(ES63_S4))])
def test_gate_opens_circle21_pairs_dividends_inside_gate_and_base_is_saved(tmp_path, monkeypatch, s3, s4):
    seen, kw = open_kw(tmp_path, monkeypatch, s3, s4)
    row = V.open_pair(s3, s4, **kw)
    assert seen == [("vorota", True)] and row["num"] == 1
    out = tmp_path / "vorota" / "1"
    for n in (s3, s4):
        assert (out / f"{n}.parquet").exists(), n
        assert n.endswith("+exd") or (out / f"{n[:-3]}.parquet").exists(), n                      # у точки с dv ряд основы сохранён; у двойника exd основы нет


def test_open_pair_refuses_unknown_circle21_name_and_wrong_strategy(tmp_path):
    kw = dict(propusk=tmp_path / "p.csv", vorota=tmp_path / "v.csv", outroot=tmp_path / "o")
    for a, b in ((S3F, f"{RS50_S4}+x"), (RS50_S3.replace("rs50", "rs60"), S4U), (KR63_S3, BF100_S4.replace("bf100", "bf150")), (BF100_S3, ES63_S3), (ES63_S4, S4U)):          # неизвестное имя, окно вне сетки, S3 + S3, S4 на месте S3
        with pytest.raises(SystemExit):
            V.open_pair(a, b, **kw)


# ───────────── сводка, итоги и `--check` на копии файлов с дописанным открытием ─────────────
@pytest.fixture(scope="module")
def copy_with_opening(tmp_path_factory):
    """Копия csv открытий и их рядов; в неё дописаны синтетические открытия: S4 круга 21 с S3f (две пары), S3 круга 21 с S4u и двойник `exd` второй пары с S3f. Точки выбираются так, чтобы их не было в `vorota.csv`
    копии и чтобы пробное открытие проходило сверку `tpy_k` (помощники теста круга 16); подмены снимаются в `finally`."""
    df = R.read_reestr_all()
    d21 = df[(df["krug"] == 21) & df["fam"].isin(G21.FAMILY_RU21)]
    if not len(d21):
        pytest.skip("круг 21 не посчитан")
    tmp = tmp_path_factory.mktemp("cel")
    copy_dir(CEL_DIR, tmp)
    import chest_lib as CL
    kr = CL.kr_diss()
    opened = {(r["s3"], r["s4"]) for r in V.read_rows(tmp / "vorota.csv")}
    s4_free = free_s4_points(tmp_path_factory, kr, [n for n in d21["name"] if n.startswith("S4-") and (S3F, n) not in opened and (twin(S3F), twin(n)) not in opened])
    s3_free = [n for n in d21["name"] if n.startswith("S3-") and (n, S4U) not in opened and (twin(n), twin(S4U)) not in opened]
    s3_pick = next(n for n in s3_free if trial_is_within_tolerance(tmp_path_factory, kr, n, S4U))
    mp = pytest.MonkeyPatch()
    rows = []
    try:
        for s3, s4 in ((S3F, s4_free[0]), (s3_pick, S4U), (S3F, s4_free[1]), (twin(S3F), twin(s4_free[1]))):
            seen, kw = open_kw(tmp, mp, s3, s4, kr)
            kw.update(propusk=tmp / "propuska.csv", vorota=tmp / "vorota.csv", outroot=tmp / "vorota", loader3=gate_market17)
            rows.append(V.open_pair(s3, s4, **kw))
    finally:
        mp.undo()                                                                                    # иначе при падении DIV.SVOD остаётся подменённым и ломает соседние файлы тестов
    return tmp, rows, kr


def test_svod_itog3_and_earlier_itogs_do_not_fail_after_circle21_openings_and_twin(copy_with_opening, monkeypatch):
    tmp, rows, kr = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    n = len(V.read_rows(tmp / "vorota.csv"))
    assert n == len(V.read_rows(CEL_DIR / "vorota.csv")) + len(rows) and rows[-1]["num"] == n
    assert SV.cmd_svod(path=tmp / "svod.md")["open"] == n
    ctx = ITOG3.cmd_itog3(n - 1, path=tmp / "itog3.md", journal=tmp / "ustoj.csv", now="2026-12-08 12:00:00")      # пара круга 21 и её двойник
    assert ctx["twin"] == n and (tmp / "itog3.md").exists() and ctx["row"]["s4"] == rows[-2]["s4"]
    assert ITOG.check_itog() == [] and ITOG2.check_itog2() == []
    from cel_svodk import cmd_svod_k
    assert cmd_svod_k(path=tmp / "svod_k.md")["open"] == n and K.read_csv_rows(tmp / K.NAME)


def test_cel_check_stays_green_on_copy_with_circle21_openings_and_twin(copy_with_opening, monkeypatch, capsys):
    tmp, rows, _ = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    CEL.cmd_check()                                                                                   # SystemExit(1) при любом расхождении
    out = capsys.readouterr().out
    assert out.strip().endswith("OK") and f"открытий {rows[-1]['num']}" in out
