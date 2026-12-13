"""W10 MT: `W10_REPORT.md` и шапки трёх выходов. Числа отчёта — ровно значения `W10_MAIN.csv` / `W10_YEARS.csv` в формате отчёта (формулы формата — теста); фразы запретов; sha кода и входов; порядок «ключ → таблицы»;
`X.compare` на копиях с подменой числа / шапки. Боевые файлы только читаются. `problems_report` — детектор для `test_s18_w10x_mut`."""
from __future__ import annotations

import datetime
import functools
import hashlib
import json
import math
import re
import shutil

import pytest

import test_s18_w10x_real as RL
from models_v2.s18 import w10x as X
from models_v2.s18 import w10x_chk as CHK
from models_v2.s18 import w10x_doc as DOC
from models_v2.s18 import w6dx_out as IO

OUTS = {k: X.OUT[k] for k in ("MAIN", "YEARS", "REPORT")}


def fmt(x, f):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f % x


def pct(x):
    return fmt(x, "%+.3f %%")


def row12(r):
    return [r.hypothesis.replace("|", "∣"), "%s против %s" % (r.series, r.base), fmt(r.qlike_h, "%.6f"), fmt(r.qlike_b, "%.6f"), pct(r.delta_pct), "[%s; %s]" % (pct(r.lo90), pct(r.hi90)),
            fmt(r.p_dm, "%.4g"), fmt(r.p_boot, "%.4g"), fmt(r.p_spa_c, "%.4g"), fmt(r.p_adj, "%.4g"), fmt(r.p_holm_wave, "%.4g"), r.adj]


def lines(text):
    return {ln for ln in text.splitlines() if ln.startswith("| ")}


def problems_report(text: str, m) -> list:
    out, L = [], lines(text)
    for r in m.itertuples():
        if "| " + " | ".join(row12(r)) + " |" not in L:
            out.append("число/строка таблицы ≠ CSV: %s" % r.hypothesis)
        if r.series == "W10-Y1" and "| %s | %s | %s |" % (r.base, pct(r.delta_pct), "лучше" if r.delta_pct < 0 else "не лучше") not in L:
            out.append("уровень 1: %s" % r.base)
        if isinstance(r.months_top3, str) and r.c_day_20220224 == r.c_day_20220224:
            d1 = [r.hypothesis, pct(r.delta_pct), fmt(r.c_day_20220224, "%+.4f п. п."), pct(r.delta_wo_day), pct(r.delta_2197), fmt(r.p_dm_2197, "%.4g"),
                  "да — Δ < 0, на 2197 датах Δ ≥ 0" if r.on_day is True or r.on_day == "True" else "нет"]
            d3 = [r.hypothesis, fmt(r.share_top1, "%.3f"), fmt(r.share_top5, "%.3f"), fmt(r.share_top3m, "%.3f"), r.months_top3, pct(r.delta_wo_top1), pct(r.delta_wo_top5)]
            out += ["диагностика: %s" % r.hypothesis for d in (d1, d3) if "| " + " | ".join(c.replace("|", "∣") for c in d) + " |" not in L]
    return out + problems_phrases(text, m)


def problems_phrases(text: str, m) -> list:
    out, t = [], text.replace("победитель не называется", "")
    pats = (r"замен(ить|яет|яется|ён|ена)\s+(S-RCK|W1-A)", r"(S-RCK|W1-A)\s+(заменён|заменена|заменяется|заменить)", r"победител", r"лучшая модель|лучшей моделью|выбираем модель")
    out += ["запрещённая фраза: " + p for p in pats if re.search(p, t)]
    conf = any(RL.classify(v) == "c" for v in m["verdict"])
    if "подтверждено (p Холма N < 0,05 и p SPA < 0,05)" in text and not conf:
        out.append("«подтверждено» в отчёте без строки с p Холма и p SPA < 0,05")
    for must in ("не независимое подтверждение", "S-RCK и W1-A не заменяются", "не проводилась (возможна только на датах после 2026-11-10)", "DEVELOPMENT / HISTORICAL WALK-FORWARD"):
        if must not in text:
            out.append("нет обязательной фразы: " + must)
    return out


@functools.lru_cache(maxsize=1)
def ctx_rep():
    D, m, y = RL.world()
    ctx = dict(status=X.status(D), N=D["N"], nw=D["key"]["n_wide"], note=X.NOTE, notes=CHK.run(D, m, y))
    return D, m, y, DOC.render(m, y, ctx), ctx


def test_report_tables_equal_csv_numbers_levels_diagnostics_and_phrases():
    txt = OUTS["REPORT"].read_text(encoding="utf-8")
    assert problems_report(txt, RL.csv_m()) == []


def test_report_is_render_of_csv_frames_not_of_memory():
    _, _, _, rep, ctx = ctx_rep()
    body = IO.file_body(OUTS["REPORT"])
    assert body == "".join(ln for ln in rep.splitlines(keepends=True) if not ln.startswith("<!--"))
    assert DOC.render(RL.csv_m(), RL.csv_y(), ctx).replace("\n", "") == body.replace("\n", ""), "отчёт из таблиц CSV ≠ отчёту в файле"


def test_no_confirmed_verdict_and_conditional_sentences_match_rule():
    m, txt = RL.csv_m(), OUTS["REPORT"].read_text(encoding="utf-8")
    assert not any(RL.classify(v) == "c" for v in m["verdict"])
    R = m.set_index("hypothesis")
    assert R.at["H-Y:U1n", "delta_pct"] > 0 and "нового численного ориентира нет" in txt and "нелинейная часть полезна относительно линейной, но не лучше квадратов" in txt
    assert R.at["H-Y1c1", "delta_pct"] < 0 and "оговорка: выигрыш не связан" not in txt


def header(p):
    ln = [x for x in p.read_text(encoding="utf-8").splitlines()[:3]]
    return [re.sub(r"^(# |<!-- )|( -->)$", "", x) for x in ln]


NEED = ("W10/Y/W10-Y1.parquet", "W10-Y1l.parquet", "W10-Y1e.parquet", "R/rck.parquet", "W10/Y/EVAL_STATS.csv", "W10/W10_STAT_PLAN.md", "W9-U1n.parquet", "W8-U1.parquet", "W8-S2n.parquet",
        "W8-S1c.parquet", "W6-Q1.parquet", "W6-Q2.parquet", "W1-A1.parquet", "W4-O1a.parquet")


def problems_header(p, key=None) -> list:
    """Шапка выхода: статус, sha кода и входов актуальны, перечень входов полон, время записи позже ключа `S.W10.Y.eval`."""
    h, out = header(p), []
    key = key or json.loads(RL.CKPT.read_text(encoding="utf-8"))["S.W10.Y.eval"]["written_at"]
    if not ("DEVELOPMENT / HISTORICAL WALK-FORWARD" in h[0] and "не независимое подтверждение" in h[0] and h[0].startswith("w10x-1 · %s" % p.stem.split("_")[1])):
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


def tamper(tmp, name, old, new):
    p = tmp / OUTS[name].name
    s = p.read_text(encoding="utf-8")
    assert old in s, old
    p.write_text(s.replace(old, new, 1), encoding="utf-8")


@pytest.fixture
def copy_outs(tmp_path, monkeypatch):
    for p in OUTS.values():
        shutil.copy(p, tmp_path / p.name)
    monkeypatch.setattr(X, "OUT", {k: tmp_path / p.name for k, p in OUTS.items()})
    return tmp_path


def test_compare_honest_copy_ok(copy_outs):
    D, m, y, rep, _ = ctx_rep()
    assert X.compare(D, m, y, rep) == []


def first_num(csv_name):
    """Подмена — первое число тела таблицы с 12 значащими цифрами (из CSV, не из головы)."""
    body = IO.file_body(OUTS[csv_name]).splitlines()[1]
    return next(t for t in body.split(",") if re.fullmatch(r"-?0\.\d{9,}", t))


@pytest.mark.parametrize("name,mk,want", [("MAIN", lambda: first_num("MAIN"), ["MAIN"]), ("YEARS", lambda: first_num("YEARS"), ["YEARS"]), ("REPORT", lambda: "+0.434 %", ["REPORT"]),
                                          ("REPORT", lambda: "W10_STAT_PLAN.md=", ["REPORT"]), ("MAIN", lambda: "Y/EVAL_STATS.csv=", ["MAIN"])])
def test_compare_catches_substituted_number_or_stale_input_sha(copy_outs, name, mk, want):
    D, m, y, rep, _ = ctx_rep()
    old = mk()
    tamper(copy_outs, name, old, old + "0" if old.endswith("=") else old[:-1] + ("1" if old[-1] != "1" else "2"))
    assert X.compare(D, m, y, rep) == want


@pytest.mark.xfail(strict=True, reason="ДЕФЕКТ: `--check` не сверяет sha кода в шапке — строка «записано … код sha256 …» целиком отброшена фильтром hdr_lines (содержит «записано»)")
@pytest.mark.parametrize("name", ["MAIN", "YEARS", "REPORT"])
def test_compare_catches_stale_code_sha_in_header(copy_outs, name):
    D, m, y, rep, _ = ctx_rep()
    tamper(copy_outs, name, "код sha256 ", "код sha256 0")
    assert X.compare(D, m, y, rep) == [name]
