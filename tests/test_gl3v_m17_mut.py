"""М17 (Р1-A): мутанты `m17.py` — копии в scratchpad; каждый обязан упасть на своём тесте, оригинал проходит все проверки."""
from __future__ import annotations

import statistics

import numpy as np
import pytest

import gl3v_m17_helpers as H

TOL = 1e-12
Y = H.YEARS


@pytest.fixture(autouse=True)
def clean_mutants():
    yield
    H.drop_mutants()


def c_m17(m):
    ex = H.exact(H.rows(), Y)
    r = m.robust(H.frame(), ["a"], Y)["a"]
    assert abs(r["m17"] - float(ex["M"])) < TOL, "М17 ≠ ручному (среднее по бумагам)"
    assert abs(r["median"] - statistics.median(float(v) for v in ex["Q"].values())) < TOL, "медиана"


def c_ddof(m):
    q = [float(v) for v in H.exact(H.rows(), Y)["Q"].values()]
    assert abs(m.robust(H.frame(), ["a"], Y)["a"]["std"] - statistics.stdev(q)) < TOL, "std не ddof = 1"


def c_refusal16(m):
    with pytest.raises(m.M17Refusal):
        m.m17(m.per_ticker(H.frame(H.rows(skip=(16,))), ["a"], Y))
    T = m.per_ticker(H.frame(), ["a"], Y)
    T.iloc[3, 0] = np.nan
    with pytest.raises(m.M17Refusal):
        m.m17(T)


def c_nonfinite(m):
    L = H.frame()
    L.loc[0, "a"] = np.nan
    with pytest.raises(m.M17Refusal):
        m.per_ticker(L, ["a"], Y)


def c_verdict(m):
    r = m.robust(H.frame(), ["a", "b"], Y, base="b")["a"]
    assert (r["n_impr"], r["n_worse"], r["n_eq"]) == (6, 8, 3), "улучшено/ухудшено/равно"


def c_loto(m):
    Q = {t: float(v) for t, v in H.exact(H.rows(), Y)["Q"].items()}
    lo = [(sum(Q.values()) - v) / 16 for v in Q.values()]
    r = m.robust(H.frame(), ["a"], Y)["a"]["loto"]
    assert abs(r["min"] - min(lo)) < TOL and abs(r["max"] - max(lo)) < TOL, "LOTO"


def c_crisis(m):
    r = m.robust(H.frame(), ["a"], Y)["a"]["crisis"]
    for k, ys in {"без 2020": (2019, 2021, 2022), "без 2022": (2019, 2020, 2021), "только 2020": (2020,), "только 2022": (2022,)}.items():
        assert abs(r[k] - float(H.exact(H.rows(), ys)["M"])) < TOL, f"кризис {k}"


CHECKS = [c_m17, c_ddof, c_refusal16, c_nonfinite, c_verdict, c_loto, c_crisis]

POOL = ('    M = m17(T)\n', '    M = L[L["year"].isin(ys)][list(names)].mean()\n')
WEIGHTS = ('    M = m17(T)\n', '    w = L[L["year"].isin(ys)].groupby("ticker").size().reindex(T.index)\n'
           '    M = pd.Series({n: float(np.average(T[n], weights=w)) for n in names})\n')
MUTANTS = {
    "pool": ((POOL,), "c_m17"),
    "weights_by_rows": ((WEIGHTS,), "c_m17"),
    "ddof0": ((('q.std(ddof=1)', 'q.std(ddof=0)'),), "c_ddof"),
    "silent_drop_16": ((('if len(T) != N_TICKERS:', 'if len(T) < N_TICKERS - 1:'),), "c_refusal16"),
    "silent_drop_nan": ((('    if T.isna().any().any():\n        raise M17Refusal("у бумаги нет значения: М17 не считается")\n', '    T = T.dropna()\n'),), "c_refusal16"),
    "nonfinite_skipped": ((('    if sub[list(names)].isna().any().any() or not np.isfinite(sub[list(names)].to_numpy(dtype=float)).all():\n'
                            '        raise M17Refusal("потеря не конечна: М17 не считается")\n', ''),), "c_nonfinite"),
    "verdict_sign": ((('d = T[base] - q', 'd = q - T[base]'),), "c_verdict"),
    "verdict_eq_as_better": ((('"n_impr": int((d > tol).sum())', '"n_impr": int((d >= tol).sum())'),), "c_verdict"),
    "loto_divisor": ((('(s - float(x)) / (len(q) - 1)', '(s - float(x)) / len(q)'),), "c_loto"),
    "crisis_drop_wrong": ((('[x for x in years if x != y] if mode == "drop"', '[x for x in years if x != 2020] if mode == "drop"'),), "c_crisis"),
    "crisis_pooled": ((('float(m17(per_ticker(L, [name], ys))[name])', 'float(L[L["year"].isin(ys)][name].mean())'),), "c_crisis"),
}


@pytest.mark.parametrize("chk", CHECKS)
def test_original_passes_every_check(chk):
    chk(H.real("m17"))


@pytest.mark.parametrize("tag", sorted(MUTANTS))
def test_mutant_is_caught(tag):
    repl, expected = MUTANTS[tag]
    m = H.mutant("m17", *repl, tag=tag)
    failed = []
    for chk in CHECKS:
        try:
            chk(m)
        except (AssertionError, pytest.fail.Exception, Exception) as e:  # noqa: BLE001 — любое падение проверки = мутант пойман
            failed.append((chk.__name__, type(e).__name__))
    assert expected in [f[0] for f in failed], f"мутант {tag} не пойман проверкой {expected}; упали: {failed}"


HOLE = pytest.mark.xfail(strict=True, reason="ДЫРА встроенной проверки: ветка «у бумаги нет значения» в m17() недостижима через per_ticker "
                         "(тот отказывает раньше), check_known её не исполняет; мутант «NaN молча отброшен» на боевом пути эквивалентен, "
                         "ловится только прямым вызовом m17(T) с NaN (test_gl3v_m17_known.py::test_refusal_nan_in_ticker_table)")


@pytest.mark.parametrize("tag", [pytest.param(t, marks=HOLE) if t == "silent_drop_nan" else t for t in sorted(MUTANTS)])
def test_builtin_check_known_catches_mutant(tag, capsys):
    """Встроенная `--check-known` (G1 автора) тоже должна падать на мутанте."""
    m = H.mutant("m17", *MUTANTS[tag][0], tag="ck_" + tag)
    try:
        rc = m.check_known()
    except Exception:  # noqa: BLE001 — исключение внутри проверки = «поймано», но не rc 1
        rc = 1
    capsys.readouterr()
    assert rc == 1, f"check_known не заметила мутант {tag}"
