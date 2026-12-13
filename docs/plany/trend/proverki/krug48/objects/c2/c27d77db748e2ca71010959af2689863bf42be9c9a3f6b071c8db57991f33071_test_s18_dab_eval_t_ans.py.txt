"""AB, Т-В, `dab_eval_t.answers` (STAT_PLAN разд. 5): известный ответ по всем веткам правила — ответ 1: 1а…1ж (1е тремя способами), ответ 2: 2а…2г, уровни («численно / номинально / после поправок»), направление
по СРЕДНЕМУ месяцев, порядок веток, числа из таблиц, фраза о просмотре; мутанты (ветка без проверки R2 / R3 / R4, R10 без R3, направление по последнему месяцу, уровни, фраза). Seeds мира 49900…."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from s18_dab_eval_helpers import CAUGHT, HAT, N_AB, ZERO, ctx, mutant, world  # noqa: E402
from s18_dab_helpers import guard  # noqa: E402,F401
from _pytest.outcomes import Failed  # noqa: E402
from models_v2.s18 import dab_eval_t as T  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")
OK, BAD, ZERO_ = (-1.0, 0.001, 0.01), (0.2, 0.9, 1.0), (0.0, 0.9, 1.0)
CF = ctx()["coef"]


def coef_of(hat):
    return T.coef({i: f.reset_index(drop=True) for i, f in world(49903, hat)["fr"].items()})


CF0 = coef_of(ZERO)
NEG = {k: dict(a=[0] * 6, b=[0] * 6, c=[0] * 6) for k in T.AB}
NEG["AB-a"] = dict(a=[-0.3] * 5 + [0.4], b=[0] * 6, c=[0] * 6)
NEG["AB-j"] = dict(a=[-0.3] * 5 + [0.4], b=[0.1] * 6, c=[0] * 6)
CFN = coef_of(NEG)                                                                                  # a: среднее < 0, но последний месяц > 0
CFZ = coef_of({k: dict(a=[0.5, -0.5, 0, 0, 0, 0], b=[0.3, -0.3, 0, 0, 0, 0], c=[0] * 6) for k in T.AB})   # среднее ровно 0
JB = {k: dict(a=[0] * 6, b=[0.3, 0, 0, 0, 0, 0], c=[0] * 6) for k in T.AB}
CFJB = coef_of(JB)                                                                                  # AB-j: a ≡ 0, b ≠ 0 — не «оценка ни в одном месяце не отошла»


def mk(**kv):
    """kv: Rn=(delta, p_dm, p_holm12); pN, spa — p R1. Остальные строки — (−1; 0,001; 0,01) (все лучше, всё значимо)."""
    m = ctx()["main"].copy()
    for i in range(1, 13):
        m.loc[m["rid"] == "R%d" % i, ["delta_pct", "p_dm", "p_holm12"]] = OK
    m.loc[m["rid"] == "R1", ["p_N", "p_spa_c"]] = 0.01
    for k, v in kv.items():
        if k == "pN":
            m.loc[m["rid"] == "R1", "p_N"] = v
        elif k == "spa":
            m.loc[m["rid"] == "R1", "p_spa_c"] = v
        else:
            m.loc[m["rid"] == k, ["delta_pct", "p_dm", "p_holm12"]] = v
    return m


def a1(mod, m, c=CF):
    o = mod.answers(m, c)
    return o.iloc[0]["branch"], o.iloc[0]["text"]


def a2(mod, m, c=CF):
    o = mod.answers(m, c)
    return o.iloc[1]["branch"], o.iloc[1]["text"]


def q2(mod, r10, r3, r11, r2, c=CF):
    return a2(mod, mk(R10=r10, R3=r3, R11=r11, R2=r2), c)


def chk_a1(mod):
    hd = lambda s: s.split(" (R1")[0]                                                               # noqa: E731
    assert a1(mod, mk(), CF0)[0] == "1а" and a1(mod, mk(R1=(1.0, 0.9, 1.0)), CF0)[0] == "1а"        # 1а — первая ветка, раньше 1б
    assert a1(mod, mk(R1=(1.0, 0.9, 1.0)))[0] == "1б" and a1(mod, mk(R1=ZERO_))[0] == "1б"           # Δ = 0 — «не лучше»
    assert a1(mod, mk(), CFJB)[0] != "1а"                                                           # a ≡ 0, но b ≠ 0 — не 1а
    b, t = a1(mod, mk(R2=(0.3, 0.9, 1.0)))
    assert b == "1в" and "AB-a" in hd(t) and "AB-b" not in hd(t), t
    b, t = a1(mod, mk(R3=(0.1, 0.9, 1.0)))
    assert b == "1в" and "AB-b" in hd(t) and "AB-a" not in hd(t), t
    b, t = a1(mod, mk(R2=(0.3, 0.9, 1.0), R3=ZERO_))
    assert b == "1в" and "AB-a, AB-b" in t, t
    assert a1(mod, mk(R2=ZERO_))[0] == "1в"                                                         # Δ = 0 у контроля — «не лучше»
    assert a1(mod, mk(R2=BAD, R4=BAD))[0] == "1в"                                                   # порядок: 1в раньше 1г
    assert a1(mod, mk(R4=ZERO_))[0] == "1г" and a1(mod, mk(R4=BAD))[0] == "1г"
    assert a1(mod, mk(R4=(-0.2, 0.2, 0.3)))[0] == "1д" and a1(mod, mk(R1=(-0.2, 0.2, 0.3)))[0] == "1д"
    assert a1(mod, mk(R3=(-1.0, 0.05, 0.3)))[0] == "1д"                                             # p = α — граница строгая
    assert a1(mod, mk(R2=(-1.0, 0.2, 0.2)))[0] == "1д"                                              # любой из R1–R4, не только R1
    assert a1(mod, mk(pN=0.3))[0] == "1е" and a1(mod, mk(spa=0.2))[0] == "1е"
    assert a1(mod, mk(R3=(-1.0, 0.001, 0.2)))[0] == "1е" and a1(mod, mk(R4=(-1.0, 0.001, 0.05)))[0] == "1е"     # p Холма-12 любой из R1–R4
    b, t = a1(mod, mk())
    assert b == "1ж" and "N %d, Холм 12" % N_AB in t and t.endswith(T.PHRASE)
    assert a1(mod, mk(R10=BAD, R11=BAD, R12=BAD))[0] == "1ж"                                        # R5–R12 в ответ 1 не входят


def chk_a2(mod):
    assert q2(mod, BAD, OK, BAD, OK)[0] == "2а" and "ни один" in q2(mod, BAD, OK, BAD, OK)[1]
    assert q2(mod, OK, BAD, OK, BAD)[0] == "2а"                                                     # R10 без R3 и R11 без R2 — не требовал
    assert q2(mod, OK, BAD, BAD, OK)[0] == "2а" and q2(mod, BAD, OK, OK, BAD)[0] == "2а"
    assert q2(mod, OK, ZERO_, OK, ZERO_)[0] == "2а"                                                 # Δ = 0 у R3 / R2 — не «улучшает»
    b, t = q2(mod, OK, OK, BAD, OK)
    assert b == "2б" and "сила неожиданности z1" in t and "диапазона" not in t.split("(R10")[0] and "после поправок" in t and "усиление" in t, t
    b, t = q2(mod, BAD, OK, OK, OK)
    assert b == "2в" and "сила диапазона DRe" in t and "неожиданности" not in t.split("(R10")[0] and "ослабление" in t, t
    b, t = q2(mod, OK, OK, OK, OK)
    assert b == "2г" and "z1" in t and "DRe" in t and "усиление" in t and "ослабление" in t
    b, t = q2(mod, (-1.0, 0.04, 0.2), OK, BAD, OK)
    assert b == "2б" and "номинально" in t and "после поправок" not in t.split("направление")[0], t
    b, t = q2(mod, (-1.0, 0.2, 0.3), OK, BAD, OK)
    assert "численно, номинально не значимо" in t, t
    b, t = q2(mod, OK, (-1.0, 0.2, 0.3), BAD, OK)                                                   # p R3 ≥ α: номинально не значимо (обе строки)
    assert b == "2б" and "численно, номинально не значимо" in t, t
    b, t = q2(mod, OK, (-1.0, 0.04, 0.2), BAD, OK)                                                  # p R3 < α, но Холм R3 ≥ α: «номинально»
    assert "номинально" in t and "после поправок" not in t.split("направление")[0], t
    b, t = q2(mod, OK, OK, BAD, OK, CFN)
    assert "ослабление" in t and "без изменения" not in t, t                                        # по среднему (< 0), не по последнему месяцу (> 0)
    b, t = q2(mod, OK, OK, BAD, OK, CFZ)
    assert "без изменения" in t, t
    b, t = q2(mod, OK, OK, BAD, OK)                                                                 # доли месяцев и предел в тексте
    assert "месяцев > 0: 50,0 %" in t and "< 0: 33,3 %" in t and "= 0: 16,7 %" in t and "на пределе: 16,7 %" in t and "среднее 0,2000" in t, t


def chk_common(mod):
    o = mod.answers(mk(), CF)
    assert list(o["q"]) == [1, 2] and all(t.endswith(T.PHRASE) for t in o["text"])
    assert "подтвержд" not in " ".join(o["text"]).replace(T.PHRASE, "").lower()
    nm = json.loads(o.iloc[0]["numbers"])
    assert nm["delta_R1"] == -1.0 and nm["p_R1"] == 0.001 and nm["p_holm12_R1"] == 0.01 and nm["p_N_R1"] == 0.01 and nm["p_spa_R1"] == 0.01
    assert "R1: Δ −1,000 %" in o.iloc[0]["text"] and "p Холма-12 0,0100" in o.iloc[0]["text"] and "p SPA 0,0100" in o.iloc[0]["text"]
    n2 = json.loads(o.iloc[1]["numbers"])
    assert n2["delta_R10"] == -1.0 and n2["p_R3"] == 0.001 and "a_hat_mean" in n2 and "b_hat_mean" in n2
    assert abs(n2["a_hat_mean"] - np.mean(HAT["AB-a"]["a"])) < 1e-12 and abs(n2["b_hat_mean"] - np.mean(HAT["AB-b"]["b"])) < 1e-12     # a — из AB-a, b — из AB-b


def test_answer1_all_branches_and_order():
    chk_a1(T)


def test_answer2_all_branches_levels_direction():
    chk_a2(T)


def test_answers_numbers_phrase_and_sources():
    chk_common(T)


def test_significance_words_follow_p_values_on_strong_world():
    """№ 158: «значимо и после поправок» (вердикт R1, ответ 1ж, уровень «после поправок» в ответе 2) — только при p < 0,05 всех названных строк."""
    c = ctx("strong")
    m = T.main_rows(c["ls"], c["tp"], N_AB)
    cf = c["coef"]
    o = T.answers(m, cf)
    r = {x.rid: x for x in m.itertuples()}
    v = m["verdict_ab"].iloc[0]
    sig_r1 = r["R1"].delta_pct < 0 and r["R1"].p_dm < 0.05 and r["R1"].p_N < 0.05 and r["R1"].p_spa_c < 0.05
    assert v.startswith("значимо и после поправки") == sig_r1
    ok1 = all(r[i].delta_pct < 0 and r[i].p_dm < 0.05 and r[i].p_holm12 < 0.05 for i in ("R1", "R2", "R3", "R4")) and sig_r1
    assert (o.iloc[0]["branch"] == "1ж") == ok1 and ok1                                             # в мире strong все p малы — ответ «да, значимо»
    b = m.copy()
    b.loc[b["rid"] == "R2", "p_holm12"] = 0.06                                                     # p Холма ≥ 0,05 → «значимо и после поправок» запрещено
    ob = T.answers(b, cf).iloc[0]
    assert ob["branch"] == "1е" and ob["text"].startswith("номинально да, после поправок не значимо")


def test_answers_on_real_synthetic_tables():
    c = ctx("base")
    o = T.answers(c["main"], c["coef"])
    assert o.iloc[0]["branch"] == "1б" and "Δ " in o.iloc[0]["text"]                                  # AB-j хуже RG-e на синтетике


AM = [
    ("1в: R2 не проверяется", [('if dl["R2"] >= 0 or dl["R3"] >= 0:', 'if dl["R3"] >= 0:')], "a1"),
    ("1в: R3 не проверяется", [('if dl["R2"] >= 0 or dl["R3"] >= 0:', 'if dl["R2"] >= 0:')], "a1"),
    ("1в: Δ = 0 контроля не считается «не лучше»", [('if dl["R2"] >= 0 or dl["R3"] >= 0:', 'if dl["R2"] > 0 or dl["R3"] > 0:')], "a1"),
    ("1г: R4 не проверяется", [('    if dl["R4"] >= 0:', "    if False:")], "a1"),
    ("1б: Δ = 0 проходит дальше", [('    if not dl["R1"] < 0:', '    if dl["R1"] > 0:')], "a1"),
    ("1д: только p R1", [("if any(not pd_[i] < a for i in dl):", 'if not pd_["R1"] < a:')], "a1"),
    ("1д: p = α считается значимым", [("if any(not pd_[i] < a for i in dl):", "if any(pd_[i] > a for i in dl):")], "a1"),
    ("1е: Холм-12 только R1", [("all(ph[i] < a for i in dl)", 'ph["R1"] < a')], "a1"),
    ("1е: p по N не проверяется", [('float(r["R1"]["p_N"]) < a and ', "")], "a1"),
    ("1е: p SPA не проверяется", [('and float(r["R1"]["p_spa_c"]) < a ', "")], "a1"),
    ("1а снята", [('if (mj["a_hat"] == 0).all() and (mj["b_hat"] == 0).all():', "if False:")], "a1"),
    ("1а: только a ≡ 0", [('if (mj["a_hat"] == 0).all() and (mj["b_hat"] == 0).all():', 'if (mj["a_hat"] == 0).all():')], "a1"),
    ("N в ответе — число строк", [('N = int(r["R1"]["n_holm"])', "N = 12")], "a1"),
    ("2: R10 без R3", [('need = (d["R10"] < 0 and d["R3"] < 0, d["R11"] < 0 and d["R2"] < 0)', 'need = (d["R10"] < 0, d["R11"] < 0 and d["R2"] < 0)')], "a2"),
    ("2: R11 без R2", [('need = (d["R10"] < 0 and d["R3"] < 0, d["R11"] < 0 and d["R2"] < 0)', 'need = (d["R10"] < 0 and d["R3"] < 0, d["R11"] < 0)')], "a2"),
    ("2: R11 с R3 вместо R2", [('d["R11"] < 0 and d["R2"] < 0)', 'd["R11"] < 0 and d["R3"] < 0)')], "a2"),
    ("2: направление по последнему месяцу", [('m = _sm(c, series, "mean", col)', 'm = float(c[(c["kind"] == "month") & (c["series"] == series)][col].iloc[-1])')], "a2"),
    ("2: уровень «после поправок» по одной строке", [("h_a < ALPHA and h_b < ALPHA", "h_a < ALPHA")], "a2"),
    ("2: уровень «номинально» по одной строке", [("if not (p_a < ALPHA and p_b < ALPHA):", "if not p_a < ALPHA:")], "a2"),
    ("2: вклад z1 берёт b̂ AB-b", [('(need[0], "сила неожиданности z1", XA, "a_hat", "R10", "R3")', '(need[0], "сила неожиданности z1", XB, "b_hat", "R10", "R3")')], "a2"),
    ("2: усиление/ослабление наоборот", [('w = "усиление" if m > 0 else "ослабление" if m < 0 else "без изменения"', 'w = "ослабление" if m > 0 else "усиление" if m < 0 else "без изменения"')], "a2"),
    ("фраза о просмотре не добавлена", [('df["text"] = df["text"] + "; " + PHRASE', 'df["text"] = df["text"]')], "common"),
]


@pytest.mark.parametrize("name,pairs,which", AM, ids=[m[0] for m in AM])
def test_answers_mutants_caught(name, pairs, which):
    mt = mutant("dab_eval_t", pairs, tag=name)
    f = {"a1": lambda: (chk_a1(mt), chk_common(mt)), "a2": lambda: (chk_a2(mt), chk_common(mt)), "common": lambda: chk_common(mt)}[which]
    with pytest.raises(CAUGHT + (Failed,)):
        f()
