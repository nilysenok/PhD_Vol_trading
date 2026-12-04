"""HARJ-K5, выбор и FILTR.csv на синтетике (контроль воспроизведения подменён «ok» — он проверен в `test_gl3v_harj_k5_vyhody.py`): при пустом и непустом A (коридор расширен подменой) выбор совпадает с независимым
пересчётом по R и порядку предпочтений карточки; FILTR.csv — замены по годам в сумме дают итог и равны замене в ряду; отмена замен только при ŷ > 0 (пример с известным ответом и мутанты)."""
from __future__ import annotations

import io

import pandas as pd
import pytest

from models_v2.gl3v.harj_k3 import k3_spec as S3
from models_v2.gl3v.harj_k5 import k5_filtr as F, k5_spec as S, k5_vyhody as O
from tests.test_gl3v_harj_k3_kit import killed, load_mutant, prep
from tests.test_gl3v_harj_k5_poryadok import RAW, pipeline_run
from tests.test_gl3v_harj_k5_vyhody import indep_m17


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    yield from pipeline_run(tmp_path_factory, "k5p", False)


def r_dev(s) -> float:
    return sum(indep_m17(S.series_path(s, h, "dev"), "dev") / S.TARGET[h] for h in S.HORIZONS)


def test_selection_with_empty_A_matches_independent_ranking(pipeline):
    sel = O.build()["sel"]
    assert sel["single"] is None and sel["A"] == [], "A пусто на синтетике"
    q = {s.id: r_dev(s) for s in S.NEW}
    cand = [i for i in sel["pic2"]["B"] if i in q]  # прежние клетки (FAR) вне коридора и хуже по dev
    assert cand and sel["pic2"]["chosen"] == min(cand, key=lambda i: (round(q[i], 12), *S.tie(S.BY_ID[i])))


def test_selection_with_nonempty_A_takes_min_R_and_filtr_covers_A(pipeline, monkeypatch):
    for h in S.HORIZONS:  # коридор расширен подменой: в A все допущенные клетки круга 5 (прежние — FAR — вне)
        monkeypatch.setitem(S3.CORRIDOR, h, (0.0, 100.0))
    b = O.build()
    sel = b["sel"]
    assert sorted(sel["A"]) == sorted(s.id for s in S.NEW) and len(sel["A"]) == 12
    q = {s.id: r_dev(s) for s in S.NEW}
    want = min(q, key=lambda i: (round(q[i], 12), *S.tie(S.BY_ID[i])))
    assert sel["single"] == want and list(b["chosen"]) == [want], "выбрана клетка с наименьшим R; среди попавших full не ранжирует"
    fl = pd.read_csv(io.StringIO(b["files"]["FILTR.csv"]), comment="#")
    assert set(fl["id"]) == {s.id for s in S.NEW} and set(fl.loc[fl["id"] == want, "роль"]) == {"выбрана: единая"} and set(fl.loc[fl["id"] != want, "роль"]) == {"в A"}
    tot = fl[fl["год"] == "итог"]
    assert len(tot) == 36 and (tot["из_них_ŷ_больше_0"] + tot["из_них_ŷ_не_больше_0"] == tot["замен"]).all()
    by_year = fl[fl["год"] != "итог"].groupby(["id", "h"])["замен"].sum().reset_index().merge(tot[["id", "h", "замен"]], on=["id", "h"], suffixes=("_годы", "_итог"))
    assert (by_year["замен_годы"] == by_year["замен_итог"]).all(), "замены по годам в сумме дают итог"
    for s, h in [(S.BY_ID[want], 1), (S.NEW[0], 22)]:
        assert tot[(tot["id"] == s.id) & (tot["h"] == h)]["замен"].iloc[0] == pd.read_parquet(S.series_path(s, h, "full"))["repl"].sum()
    assert (tot["М17_full_без_замен_ŷ>0"] - tot["М17_full_с_фильтром"]).abs().max() > 0, "на синтетике с шипом замены есть и отмена их меняет М17"


def unit_frames():
    fr = pd.DataFrame({"ticker": ["A"] * 4, "date": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"]), "rv": [1.0] * 4, "f": [0.9, 0.5, 0.5, 0.3],
                       "repl": [False, True, True, True], "tp": pd.NaT})
    yh = pd.DataFrame({"ticker": ["A"] * 4, "date": fr["date"], "yhat": [0.95, 2.0, -1.0, float("nan")]})
    return fr, yh


def check_without_replacements(mod) -> None:
    fr, yh = unit_frames()
    out, n = mod.without_replacements(fr, yh)
    assert n == 1 and list(out["f"]) == [0.9, 4.0, 0.5, 0.3], "отменяется только замена с ŷ > 0 (ŷ = 2 → f = 4); ŷ < 0 и не конечный ŷ — замена остаётся; не заменённые строки не тронуты"


def test_without_replacements_known_answer_and_mutants():
    check_without_replacements(F)
    for title, old, new in [("отменяются и замены с ŷ ≤ 0", '(m["yhat"].to_numpy() > 0)', '(m["yhat"].to_numpy() < 100)'), ("отменяются все замены", 'm["repl"].to_numpy() &', "True &"),
                            ("не заменённые строки заменены на ŷ²", 'undo = m["repl"].to_numpy() &', 'undo = np.isfinite(m["yhat"].to_numpy()) & (m["yhat"].to_numpy() > 0) | m["repl"].to_numpy() &')]:
        assert killed(check_without_replacements, load_mutant("models_v2.gl3v.harj_k5.k5_filtr", old, new, "f5")), title


def test_filtr_recomputation_does_not_change_forecast(pipeline):
    st = S.NEW[0]
    fr, yhat = F.raw_forecast(prep(RAW, "full"), st, 5, "full")
    ref = pd.read_parquet(S.series_path(st, 5, "full"))
    assert (fr["f"].to_numpy() == ref["f"].to_numpy()).all() and len(yhat) == len(fr), "перехват ŷ не меняет прогнозы движка"
