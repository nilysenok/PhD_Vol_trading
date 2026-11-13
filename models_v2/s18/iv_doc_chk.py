"""S-IV-DOC, проверки отчёта (только чтение): правило слов (№ 182 б), независимый пересчёт QLIKE и Δ из сохранённых рядов, sha таблиц против ключа `S.IV.eval`.
`words(txt, t)` — «лучше»/«подтверждено» только внутри формулировок разд. 7.4 (их рождает `iv_doc_s1.verdict`); запрещённые слова — только с отрицанием («не восстанавливаются», «не независимое подтверждение»).
`recompute(t, inp)` — QLIKE ряда и Δ к базам из `iv_eval.load_inputs` (ряды, не таблицы) против первой таблицы и строк `main` статистики."""
from __future__ import annotations

import hashlib
import re

import numpy as np

from models_v2.s11 import v4_ntp_state as NS
from models_v2.s18 import iv_eval_cfg as C
from models_v2.s18.iv_doc_s1 import verdict

MARK = "исследовательский результат на изученной истории, не независимое подтверждение; конструкция предложена после просмотра S-C, S-R, S-RCD, Б10, N1.6"
BAN = (r"(?<!не )эквивалентн\w*", r"(?<!не )восстановлен\w*", r"(?<!не )механизм проверен\w*", r"(?<!не )независимое подтверждение", r"(?<!не )(?<![а-яё])подтвержд(?:ён|ена|ены)(?![а-яё])")


def scrub(txt: str, t: dict) -> str:
    for _, r in t["stats"][t["stats"]["kind"] == "main"].iterrows():
        txt = txt.replace(verdict(r["delta_pct"], r["p_holm_N"], r["p_spa_c"], r["base"]), "")
    return txt.replace(MARK, "").replace(str(t["dec"].set_index("id").loc["IV-DEC", "text"]), "").replace("минус — ниже потеря", "")


def words(txt: str, t: dict) -> list:
    rest = scrub(txt, t)
    bad = ["«лучше/подтверждено» вне формулировок разд. 7.4 (№ 182 б)"] * bool(re.search(r"(?<![а-яё])(лучше|подтверждено)(?![а-яё])", rest))
    return bad + ["запрещённая формулировка: %s" % m.group(0) for p in BAN for m in re.finditer(p, rest.lower())]


def q(inp: dict, k: str) -> float:
    return float(np.mean(NS.qlike(inp["rv"], inp["F"][k])))


def recompute(t: dict, inp: dict) -> list:
    bad, tb, st = [], t["table"], t["stats"]
    for _, r in tb.iterrows():
        qs = q(inp, r["series"])
        bad += ["QLIKE %s ≠ пересчёту из рядов" % r["series"]] * (abs(r["qlike"] / qs - 1.0) > 1e-10)
        for b in C.BASES:
            bad += ["Δ %s к %s ≠ пересчёту из рядов" % (r["series"], b)] * (abs(r["d_%s_pct" % b] - 100.0 * (qs - q(inp, b)) / q(inp, b)) > 1e-10)
    for _, r in st[st["kind"] == "main"].iterrows():
        bad += ["Δ статистики %s ≠ пересчёту из рядов" % r["base"]] * (abs(r["delta_pct"] - 100.0 * (q(inp, r["series"]) - q(inp, r["base"])) / q(inp, r["base"])) > 1e-10)
    return bad


def sha_key(rep, cp: dict, names) -> list:
    out = cp[C.KEY]["outputs"]
    return ["sha таблицы %s ≠ ключу S.IV.eval" % n for n in names if (rep / n).exists() and out.get(n) != hashlib.sha256((rep / n).read_text(encoding="utf-8").encode("utf-8")).hexdigest()]
