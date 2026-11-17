"""W11 MT: `W11_REPORT.md` и шапки пяти выходов. Числа отчёта — ровно значения CSV в формате отчёта (формулы формата — теста); запреты фраз; sha кода и входов; порядок «ключ → таблицы»;
`X.compare` на копиях с подменой числа / шапки. Боевые файлы только читаются. `problems_report` / `problems_header` — детекторы для `test_s18_w11x_mut`."""
from __future__ import annotations

import datetime
import functools
import hashlib
import json
import math
import re
import shutil

import pandas as pd
import pytest

import test_s18_w11x_real as RL
from models_v2.s18 import w11x as X
from models_v2.s18 import w11x_chk as CHK
from models_v2.s18 import w11x_doc as DOC
from models_v2.s18 import w6dx_out as IO

OUTS = dict(X.OUT)
BANNED_MAIN = ("MAIN", "YEARS", "DBASE", "COEF")


def fmt(x, f="%.4g"):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f % x


def pct(x):
    return fmt(x, "%+.3f %%")


def lines(text):
    return {ln for ln in text.splitlines() if ln.startswith("| ")}


def cells(c):
    return "| " + " | ".join(str(x).replace("|", "∣") for x in c) + " |"


def problems_report(text: str, m, db) -> list:
    out, L, r0 = [], lines(text), db.iloc[0]
    for r in m.itertuples():
        row = [r.hypothesis, "%s против %s" % (r.series, r.base), fmt(r.qlike_h, "%.6f"), fmt(r.qlike_b, "%.6f"), fmt(r.dq_abs, "%+.3e"), pct(r.delta_pct), "[%s; %s]" % (pct(r.lo90), pct(r.hi90)),
               fmt(r.p_dm), fmt(r.p_boot), fmt(r.p_spa_c), fmt(r.p_adj), fmt(r.p_holm_wave), r.adj]
        out += ["число/строка таблицы ≠ CSV: %s" % r.hypothesis] if cells(row) not in L else []
        if r.series == "W11-S1cA" and cells([r.base, pct(r.delta_pct), "лучше" if r.delta_pct < 0 else "не лучше"]) not in L:
            out.append("уровень 1: %s" % r.base)
        d1 = [r.hypothesis, pct(r.delta_pct), fmt(r.c_day_20220224, "%+.4f п. п."), pct(r.delta_wo_day), pct(r.delta_2197), fmt(r.p_dm_2197), "да — Δ < 0, на 2197 датах Δ ≥ 0" if r.on_day else "нет"]
        out += ["диагностика дня: %s" % r.hypothesis] if cells(d1) not in L else []
        if r.block in ("main", "main-ref", "family") and "- %s: %s" % (r.hypothesis, r.verdict) not in text:
            out.append("вердикт: %s" % r.hypothesis)
    for lab, v in (("d̄ = mean d_t", fmt(r0.dbar, "%+.3e")), ("вклад 24.02.2022 (d_t/n)", fmt(r0.c_day_20220224, "%+.3e")), ("e_A = Q(S1cA) − Q(U1n)", fmt(r0.e_A, "%+.3e")), ("e_S = Q(S1c) − Q(S2n)", fmt(r0.e_S, "%+.3e")),
                   ("p двуст., DM лаг 8 / лаг 5", "%s / %s" % (fmt(r0.p_two), fmt(r0.p_two_lag5))), ("p бутстрапа двуст.", fmt(r0.p_boot_two)), ("Бонферрони N = %d (от p двуст.)" % r0.n_holm, fmt(r0.p_bonf_N))):
        out += ["D-base: " + lab] if cells([lab, v]) not in L else []
    return out + problems_phrases(text, m, db)


def problems_phrases(text: str, m, db) -> list:
    out, t = [], text.replace("победитель не называется", "")
    pats = (r"(?<!не )новый метод", r"(?<!не )строг\w+ факторн\w+ эксперимент", r"замен\w*\s+(S-RCK|W1-A|ориентир)", r"(S-RCK|W1-A)\s+(заменён|заменена|заменяется|заменить)", r"победител",
            r"лучшая модель|лучшей моделью|выбираем модель", r"сумм\w+\s+(Δ|улучшени\w+|процент\w+)")
    out += ["запрещённая фраза: " + p for p in pats if re.search(p, t, re.I)]
    conf = any(RL.classify(v) == "c" for v in m["verdict"])
    if "подтверждено (p Холма N < 0,05 и p SPA < 0,05)" in text.replace("не подтверждено (p Холма N ≥ 0,05 или p SPA ≥ 0,05)", "") and not conf:
        out.append("«подтверждено» в отчёте без строки с p Холма и p SPA < 0,05")
    for must in ("не новый метод", "не строгий факторный эксперимент", "не независимое подтверждение", "S-RCK и W1-A не заменяются", "не проводилась (возможна только на датах после 2026-11-10)", "DEVELOPMENT / HISTORICAL WALK-FORWARD"):
        out += ["нет обязательной фразы: " + must] if must not in text else []
    d = db.iloc[0]
    if d.p_two < 0.05 and "только номинально" not in text or d.p_two >= 0.05 and "Различие эффектов не обнаружено" not in text:
        out.append("вывод D-base ≠ p двуст.")
    return out


@functools.lru_cache(maxsize=1)
def ctx_rep():
    D, T = RL.world()
    ctx = dict(status=X.status(D), N=D["N"], nw=D["key"]["n_wide"], note=X.NOTE, notes=CHK.run(D, T), w5=float(D["w5"].at["W5-P2", "qlike"]))
    return D, T, DOC.render(T, ctx), ctx


def test_report_tables_equal_csv_numbers_levels_diagnostics_and_phrases():
    assert problems_report(OUTS["REPORT"].read_text(encoding="utf-8"), RL.csv_m(), RL.csv_db()) == []


def test_report_is_render_of_csv_frames_not_of_memory():
    _, _, rep, ctx = ctx_rep()
    body = IO.file_body(OUTS["REPORT"])
    assert rep.replace("\n", "") == body.replace("\n", ""), "отчёт из памяти ≠ отчёту в файле"
    T = dict(m=RL.csv_m(), y=RL.csv_y(), db=RL.csv_db(), co=RL.csv_co())
    assert DOC.render(T, ctx).replace("\n", "") == body.replace("\n", ""), "отчёт из таблиц CSV ≠ отчёту в файле"


def test_no_confirmed_verdict_and_conditional_sentences_match_rule():
    m, txt, db = RL.csv_m(), OUTS["REPORT"].read_text(encoding="utf-8"), RL.csv_db().iloc[0]
    R = m.set_index("hypothesis")
    assert not any(RL.classify(v) == "c" for v in m["verdict"]) and (m["p_adj"] >= 0.05).all()
    assert R.at["H-Z:U1n", "delta_pct"] < 0 and "прямое обучение над W1-A численно полезнее распределительного" in txt and R.at["H-Z1", "delta_pct"] < 0 and "оговорка: выигрыш не связан" not in txt
    w5 = float(RL.rd(RL.ROOT / "docs/otchety/harj_struct/W5/P/EVAL_TABLE.csv").set_index("series").at["W5-P2", "qlike"])
    assert (R.at["H-Z:U1n", "qlike_h"] >= w5) == ("рекордом не называется" in txt)
    assert (R.at["H-Z:U1n", "qlike_h"] < R.at["H-Z:U1n", "qlike_b"]) == ("численно лучше ориентира" in txt)
    assert ("выше, чем над S-RCK" in txt) == (db.dbar > 0) and ("ниже (в пользу прямого обучения), чем над S-RCK" in txt) == (db.dbar < 0)


def header(p):
    return [re.sub(r"^(# |<!-- )|( -->)$", "", x) for x in p.read_text(encoding="utf-8").splitlines()[:3]]


NEED = ("Z/W11-S1cA.parquet", "Z/W11-S1cAe.parquet", "R/rck.parquet", "RD/rcd.parquet", "Z/REG.json", "W9-U1n.parquet", "W8-S1c.parquet", "W8-S2n.parquet", "W8-U1.parquet", "W6-Q1.parquet", "W6-Q2.parquet",
        "W1-A1.parquet", "W4-O1a.parquet", "W10-Y1.parquet", "Z/EVAL_STATS.csv", "Z/EVAL_TABLE.csv", "W11_STAT_PLAN.md", "W8/S/EVAL_TABLE.csv", "W5/P/EVAL_TABLE.csv")


def problems_header(p, key=None) -> list:
    """Шапка: статус, sha кода и входов актуальны, перечень входов полон, время записи позже ключа `S.W11.Z.eval`."""
    h, out = header(p), []
    key = key or json.loads(RL.CKPT.read_text(encoding="utf-8"))["S.W11.Z.eval"]["written_at"]
    if not ("DEVELOPMENT / HISTORICAL WALK-FORWARD" in h[0] and "не независимое подтверждение" in h[0] and h[0].startswith("w11x-1 · %s" % p.stem.split("_")[1])):
        out.append("статус")
    code = hashlib.sha256(b"".join((X.ROOT / q).read_bytes() for q in X.CODE)).hexdigest()
    if "код sha256 %s (" % code not in h[1] or "по часам машины" not in h[1]:
        out.append("sha кода")
    ins = dict(kv.split("=", 1) for kv in h[2].removeprefix("входы sha256: ").split("; "))
    out += ["sha входа " + q for q, s in ins.items() if not q.endswith("_vector") and IO.sha(X.ROOT / q) != s]
    out += ["нет входа " + n for n in NEED if not any(q.endswith(n) for q in ins)]
    t_key = datetime.datetime.strptime(key, "%d.%m.%Y %H:%M:%S")
    t_out = datetime.datetime.fromisoformat(re.search(r"записано (\S+) по часам", h[1]).group(1))
    return out + ([] if key in h[0] and t_key < t_out else ["ключ eval позже таблиц / не назван в статусе"])


@pytest.mark.parametrize("k", list(OUTS))
def test_header_status_code_sha_input_shas_and_time_after_eval_key(k):
    assert problems_header(OUTS[k]) == []


@pytest.fixture
def copy_outs(tmp_path, monkeypatch):
    for p in OUTS.values():
        shutil.copy(p, tmp_path / p.name)
    monkeypatch.setattr(X, "OUT", {k: tmp_path / p.name for k, p in OUTS.items()})
    return tmp_path


def texts():
    D, T, _, _ = ctx_rep()
    return D, X.texts_of(D, T, CHK.run(D, T))


def tamper(tmp, name, old, new):
    p = tmp / OUTS[name].name
    s = p.read_text(encoding="utf-8")
    assert old in s, old
    p.write_text(s.replace(old, new, 1), encoding="utf-8")


def first_num(k):
    return next(t for t in IO.file_body(OUTS[k]).splitlines()[1].split(",") if re.fullmatch(r"-?0\.\d{9,}", t))


def test_compare_honest_copy_ok(copy_outs):
    D, tx = texts()
    assert X.compare(D, tx) == []


def bump(s):
    return s + "0" if s.endswith("=") or s.endswith(" ") else s[:-1] + ("1" if s[-1] != "1" else "2")


@pytest.mark.parametrize("name,mk", [(k, (lambda k=k: first_num(k))) for k in BANNED_MAIN] + [("REPORT", lambda: pct(RL.csv_m().at[0, "delta_pct"])), ("REPORT", lambda: "W11_STAT_PLAN.md="), ("MAIN", lambda: "Z/EVAL_STATS.csv=")])
def test_compare_catches_substituted_number_or_stale_input_sha(copy_outs, name, mk):
    D, tx = texts()
    old = mk()
    tamper(copy_outs, name, old, bump(old))
    assert X.compare(D, tx) == [name]


@pytest.mark.parametrize("name", list(OUTS))
def test_compare_catches_stale_code_sha_in_header(copy_outs, name):
    D, tx = texts()
    tamper(copy_outs, name, "код sha256 ", "код sha256 0")
    assert X.compare(D, tx) == [name], "№ 196: строка «записано» несёт sha кода и не исключается"
