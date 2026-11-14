"""S-TA-DOC (Ж-269 п. 6; `S_TA_SPEC.md` разд. 6.4–6.7, 10, 11.3; гейт O.G1): отчёт `S_TA_REPORT.md` пилота TA (скорость обновления доверия по обороту).
Собирается ТОЛЬКО из таблиц `S_TA_{TABLE,STATS,GUARD,YEARS,SPA,MCS,POWER,PARAMS,DEC,CHANGE,SYN}.csv`, ключей CHECKPOINT (`S.TA.SYN`, `S.TA.registered`, `S.TA.eval`), первой строки `AMD_REPORT.md` и двух оценок разд. 11.3 спецификации (регулярное выражение). Ни одно число не вписано вручную (№ 151).
Формулировки «лучше / численно лучше / не подтверждено» — кодом по Δ и p (№ 182 б); «да» — только при TA-DEC-1; код TA-DEC в `--check` пересчитывается независимо. TA-DEC-0 — отказ (текст другого листа).
Публичное API: `load`, `build(d)`, `current()`, `problems(txt, d) -> list`, `check() -> list` (только чтение; sha256 входов и отчёта до и после). Запуск: `python3 -W ignore -m models_v2.s18.ta_doc [--write | --check]`."""
from __future__ import annotations

import torch  # noqa: F401  (первым: конфликт OpenMP, класс № 152)

import hashlib
import json
import re
import sys

import pandas as pd

from models_v2.s18 import ta_doc_sec as S1
from models_v2.s18 import ta_doc_sec2 as S2
from models_v2.s18 import ta_eval as E
from models_v2.s18 import ta_eval_cfg as C
from models_v2.s18 import ta_eval_tab as ET
from models_v2.s18.ta_doc_sec import B4, B6, dec_code, num, verdict

REP, CKPT, REPORT = E.REP, E.CKPT, E.REPORT
HEADS = ("Результат и ответы владельцу", "Первая таблица", "Контроли и что они разделяют", "Годы и срезы", "Крайние даты", "Фактическое изменение доверия и прогноза (разд. 6.4)", "Синтетический допуск", "Защита", "Статистика и мощность", "Что не утверждается", "Отступления")
FUNCS = (S1.sec_result, S1.sec_table, S1.sec_ctrl, S1.sec_years, S1.sec_extreme, S1.sec_change, S2.sec_syn, S2.sec_guard, S2.sec_stat, S2.sec_not, S2.sec_dev)
Q1, Q2 = "что подавляло эффект в прежней К2: ", "даёт ли новая скорость обновления доверия дополнительную точность относительно сильных гибридов: "
PREFIX = {"TA-DEC-5": "скорость доверия по обороту не улучшила S-RCK", "TA-DEC-3": "выигрыш над S-RCK не от зависимости скорости от активности", "TA-DEC-4": "эффект не связан с датами оборота",
          "TA-DEC-2": "S-TA численно лучше S-RCK и всех контролей", "TA-DEC-1": "скорость доверия по обороту численно улучшила S-RCK"}
HID = ("H-TA1", "H-TA2", "H-TA3", "H-TA4", "LVL")


def sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(rep=REP, ckpt=CKPT) -> dict:
    t = {k: pd.read_csv(rep / ("S_TA_%s.csv" % k.upper()), comment="#", dtype={"period": str} if k == "years" else None) for k in E.KEYS}
    s = pd.read_csv(rep / "S_TA_SYN.csv")
    cp = json.loads(ckpt.read_text(encoding="utf-8"))
    amd = [x for x in (rep / "AMD_REPORT.md").read_text(encoding="utf-8").splitlines() if x.strip()][0]
    mm = re.fullmatch(r"\*\*Ответ:\s*(.+?)\*\*", amd.strip())
    est = re.search(r"экспертах ≈ ([\d,]+) % QLIKE[^≈]*≈ ([\d,]+) %", (rep / "S_TA_SPEC.md").read_text(encoding="utf-8"))
    if not (mm and est):
        raise SystemExit("ta_doc: нет строки «**Ответ: …**» в AMD_REPORT.md или оценок разд. 11.3 в S_TA_SPEC.md")
    return dict(t=t, syn=dict(zip(s["key"], s["value"].astype(float))), cp=cp, sk=cp[C.SYN], ev=cp[E.KEY], rg=cp[C.REG], amd=mm.group(1), est=est.groups(), rep=rep)


def build(d: dict) -> str:
    dec = d["t"]["dec"].set_index("id")
    if dec.loc["TA-DEC", "value"] == "TA-DEC-0" or not d["sk"]["admitted"]:
        raise SystemExit("ta_doc: отчёт для TA-DEC-1…5; допуск не пройден (TA-DEC-0) — текст другого листа")
    st = d["t"]["stats"]
    m = st[st["kind"] == "main"].set_index("base")
    dl = ", ".join("%s %s %%" % (b, num(m.loc[b, "delta_pct"], "%+.3f")) for b in ("S-RCK", "S-RCD", "X1", "W5-G"))
    L = [E.MARK, Q1 + d["amd"] + " (источник — первая строка `AMD_REPORT.md`; AMD — диагностика синтетики К2, проходит независимую проверку)",
         Q2 + dec.loc["ответ Ж-269", "text"] + " Δ к " + dl + " (в % QLIKE базы, минус — меньше потеря).", "",
         "Выведено из таблиц `S_TA_*.csv` и ключей CHECKPOINT (`ta_doc`); числа не вписаны вручную. DEVELOPMENT / HISTORICAL WALK-FORWARD, D_M: %d дат, t⁺ %s…%s." % (d["ev"]["n"], C.FIRST, C.LAST), ""]
    for i, f in enumerate(FUNCS):
        L += ["## %d. %s" % (i + 1, HEADS[i]), *f(d), ""]
    return "\n".join(L)


def current(rep=REP, ckpt=CKPT) -> str:
    return build(load(rep, ckpt))


def _cross(d: dict) -> list:
    t, y, bad = d["t"], d["t"]["years"], []
    tm = t["table"][t["table"]["role"] == "main"].set_index("series")
    ne = lambda a, b, tol=1e-10 * 100.0: bool(abs(float(a) - float(b)) > tol)
    for s in tm.index:
        bad += ["TABLE: Δ %s к %s ≠ 100·(Q/Q_база − 1)" % (s, b) for b in B4 + B6 if s != b and ne(tm.loc[s, "d_%s_pct" % b], 100 * (tm.loc[s, "qlike"] / tm.loc[b, "qlike"] - 1))]
    st = t["stats"]
    m = st[st["kind"] == "main"].set_index("base")
    bad += ["STATS: Δ к %s ≠ таблице TABLE" % b for b in m.index if ne(m.loc[b, "delta_pct"], tm.loc["S-TA", "d_%s_pct" % b])]
    mc = t["mcs"].set_index("series")["mean_qlike"]
    bad += ["MCS: QLIKE %s ≠ TABLE" % s for s in mc.index if ne(mc[s], tm.loc[s, "qlike"], 1e-12)]
    dec, pw = t["dec"].set_index("id"), t["power"]
    for i, b in zip(HID[:4], B4):
        w = pw[(pw["base"] == b) & (pw["window"] == "D_M")]["effect_pct"].iloc[0]
        bad += ["DEC: %s ≠ Δ к %s" % (i, b)] * ne(dec.loc[i, "value"], m.loc[b, "delta_pct"])
        bad += ["POWER: эффект к %s ≠ Δ" % b] * ne(w, m.loc[b, "delta_pct"])
    gap, ratio = S1.sum_gap(y)
    return bad + ["YEARS: Σ вкладов лет ≠ Δ (%.2e)" % gap] * bool(ratio > 1)


def _syn(d: dict) -> list:
    s, y = d["sk"], d["syn"]
    a, b, c = s["a_vals"], s["b_vals"], s["c_vals"]
    pa, pb, pc = a["share_1"] >= s["share_min"] and a["share_C"] >= s["share_min"] and a["de_TA_TAP"] < 0, all(v >= s["null_min_pct"] for v in b.values()), all(v >= s["null_min_pct"] for v in c.values())
    ks = [i for i in (1, 2, 3, 4) if y["A.g_C_pct.k%d" % i] >= 0.5]
    same = [(a["share_1"], "S.speed.share_1.mean"), (a["share_C"], "S.speed.share_C.mean"), (a["de_TA_TAP"], "S.speed.de.TA_TAP.mean"), (b["de_TA_TAC"], "S.mean.de.TA_TAC.mean"), (b["de_TAX_TA1"], "S.mean.de.TAX_TA1.mean")] + [(c[x], "S.zero.de.%s_TA1.mean" % x) for x in c]
    bad = ["допуск: (а)/(б)/(в)/admitted ≠ правилу разд. 5.3 по числам"] * ((s["a"], s["b"], s["c"], s["admitted"]) != (pa, pb, pc, pa and pb and pc))
    bad += ["допуск: k или «максимум в границах» ≠ правилу по g_C"] * ((s["k"], s["k_bound"]) != ((ks[0], False) if ks else (4, True)))
    bad += ["допуск: числа ключа S.TA.SYN ≠ S_TA_SYN.csv"] * any(abs(v - y[k]) > 1e-12 for v, k in same)
    return bad + ["sha S_TA_SYN.csv ≠ ключу S.TA.SYN"] * (sha(d["rep"] / "S_TA_SYN.csv") != s["csv_sha256"])


def problems(txt: str, d: dict) -> list:
    t, ev, rg = d["t"], d["ev"], d["rg"]
    lines, dec = txt.split("\n"), t["dec"].set_index("id")
    st = t["stats"]
    m = st[st["kind"] == "main"].set_index("base")
    bad = ["первая строка не пометка разд. 6.5"] * (lines[0] != E.MARK)
    bad += ["вторая строка не ответ 1 из AMD_REPORT.md"] * (not lines[1].startswith(Q1 + d["amd"]))
    h = {i: float(dec.loc[i, "value"]) < 0 for i in HID}
    g = t["guard"]
    sets = {n: bool((g[(g["set"] == s) & (g["id"] != "набор")]["passed"].astype(str) == "True").all()) for n, s in (("А", "к W5-G"), ("Б", "к S-RCK"))}
    code, ans = dec_code({**h, **sets}), dec.loc["ответ Ж-269", "value"]
    bad += ["TA-DEC в таблице/ключе ≠ коду по Δ и наборам (%s)" % code] * (dec.loc["TA-DEC", "value"] != code or ev["decision"] != code)
    bad += ["флаги H-TA/LVL ключа ≠ знаку Δ"] * ([ev[k] for k in ("h_ta1", "h_ta2", "h_ta3", "h_ta4", "lvl")] != [h[i] for i in HID])
    bad += ["ответ «да» не при TA-DEC-1 (или наоборот)"] * ((ans == "да") != (code == "TA-DEC-1") or ev["answer"] != ans)
    bad += ["строка 3 не ответ 2 «%s — %s»" % ("да" if code == "TA-DEC-1" else "нет", code)] * (not lines[2].startswith(Q2 + ("да" if code == "TA-DEC-1" else "нет") + " — " + code))
    bad += ["текст TA-DEC не соответствует коду"] * (not str(dec.loc["TA-DEC", "text"]).startswith(PREFIX[code]))
    allowed = [str(dec.loc["TA-DEC", "text"])]
    for b, r in m.iterrows():
        v, dd, ph, ps = verdict(float(r["delta_pct"]), float(r["p_holm_N"]), float(r["p_spa_c"]), b), float(r["delta_pct"]), float(r["p_holm_N"]), float(r["p_spa_c"])
        bad += ["вердикт %s: в таблице «%s» ≠ коду «%s»" % (b, r["verdict"], v)] * (r["verdict"] != v or ET.verdict(dd, ph, ps, b) != v)
        bad += ["вердикт %s отсутствует в отчёте" % b] * (v not in txt)
        allowed += [v] * v.startswith(("лучше", "численно лучше"))
    for ln in lines[1:]:
        bad += ["«лучше»/«подтверждено» вне вердикта: %s" % ln[:60]] * (bool(re.search(r"(?<!не )\b(лучше|подтверждено)\b", ln)) and not any(a in ln for a in allowed))
    low = "\n".join(lines[1:]).lower()
    bad += ["запрещённая формулировка «%s»" % w for w in ("эквивалент", "независимое подтверждение", "полезен") if w in low]
    for ln in lines[1:]:
        rest = re.sub(r"не замен\w+", "", ln)             # разрешено: «S-RCK не заменяется без решения владельца»
        bad += ["замена S-RCK (запрет разд. 6.5): %s" % ln[:60]] * bool(re.search(r"замен\w*[^.;|]*?S-RCK|S-RCK[^.;|]*?замен|вместо S-RCK|S-RCK\s+→\s+S-TA", rest))
    bad += _cross(d) + _syn(d)
    bad += ["N Холма ≠ ключу S.TA.registered"] * (not (ev["n_holm"] == rg["n"] and ev["n_holm_wide"] == rg["n_wide"] and set(st["n_holm"].dropna()) == {rg["n"]} and set(st["m_family"].dropna()) == {ev["m_family"]}))
    bad += ["sha %s ≠ ключу S.TA.eval" % n for n in E.OUTS if sha(d["rep"] / n) != ev["outputs"][n]]
    pos = [txt.find("## %d. %s" % (i + 1, x)) for i, x in enumerate(HEADS)]
    bad += ["разделы 1–%d отсутствуют или не по порядку" % len(HEADS)] * (min(pos) < 0 or pos != sorted(pos))
    return bad + ["отчёт ≠ пересборке из таблиц и ключей"] * (txt != build(d))


def check(rep=REP, ckpt=CKPT) -> list:
    p = rep / REPORT
    ins = [p, ckpt] + [rep / n for n in E.OUTS + ("S_TA_SYN.csv", "AMD_REPORT.md", "S_TA_SPEC.md")]
    h0 = [sha(x) if x.exists() else "" for x in ins]
    d = load(rep, ckpt)
    txt = p.read_text(encoding="utf-8") if p.exists() else ""
    bad = problems(txt, d)
    return bad + ["--check изменил входы или отчёт"] * (h0 != [sha(x) if x.exists() else "" for x in ins])


if __name__ == "__main__":
    if "--write" in sys.argv:
        (REP / REPORT).write_text(current(), encoding="utf-8")
        print("записано", REPORT)
    elif "--check" in sys.argv:
        b = check()
        print("S-TA doc --check: %s" % ("ok" if not b else "FAIL " + "; ".join(b)))
        sys.exit(1 if b else 0)
    else:
        sys.exit("укажите --write или --check")
