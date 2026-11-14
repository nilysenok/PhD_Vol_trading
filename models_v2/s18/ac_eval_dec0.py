"""S-AC-EVAL (`S_AC_SPEC.md` разд. 8.4): исход непройденного допуска — AC-DEC-0п (предпроверка AC-OR), AC-DEC-0д-А, AC-DEC-0д-0 (допуск AC-SYN). Реальных рядов нет, QLIKE не считается: решение — только из ключей `S.AC.OR`, `S.AC.SYN` и
строк уровня А таблицы `S_AC_SYN.csv` (sha256 сверяется с ключом). Ни одно число не вписано — все из ключей и таблицы.
Публичное API:
- `QUESTION`, `NOT_CHECKED`; `a_level(cp, rep)`: (г) уровень А — нижняя граница 90 % share_e,new S-mem′ и S-int′ на А ≥ порога допуска (`share_min` из ключа; часть AMP у (а) на уровне А не строится, разд. 5.8 (г)) → dict.
- `or_text(o)`, `syn_text(s, a)`: тексты исхода с числами; `dec0(cp, rep) -> DataFrame` — две строки: `AC-DEC` (значение AC-DEC-0п | AC-DEC-0д-А | AC-DEC-0д-0, текст «результат. Следующий шаг: …») и `ответ Ж-271` («не проверено»)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from models_v2.s18 import ac_eval_cfg as C
from models_v2.s18.ac_eval_cfg import num

QUESTION = "сохраняется ли польза памяти по активности после рабочих слоёв"
NOT_CHECKED = "не проверено"
NEXT = {"AC-DEC-0п": "проверять память в канале, который слои не перевзвешивают: совместное обучение C и доверия (класс Б10) или выпуск C-K до W5 с собственной поправкой — отдельной спецификацией",
        "AC-DEC-0д-А": "согласовать обучение C со слоями: потеря обучения на уровне выпуска с рекурсией X1 (а не замороженный π⁰) — отдельный эксперимент",
        "AC-DEC-0д-0": "пересмотреть обучение памяти: сетку λ и анизотропию штрафа (`AL_AUDIT.md` разд. 1.2) — отдельный эксперимент"}


def _ps(b) -> str:
    return "пройдена" if b else "не пройдена"


def a_level(cp: dict, rep: Path = C.REP) -> dict:
    """Уровень А (г): строки `Y.<сц>.A.new.share_e.{mean,lo}` из `S_AC_SYN.csv`; файл обязан совпасть с `S.AC.SYN.csv_sha256`."""
    p, s = Path(rep) / "S_AC_SYN.csv", cp[C.SYN]
    if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != s["csv_sha256"]:
        raise SystemExit("S_AC_SYN.csv: нет файла или sha256 ≠ S.AC.SYN.csv_sha256 — уровень А не прочитать")
    t = dict(zip(*(lambda f: (f["key"], f["value"].astype(float)))(pd.read_csv(p))))
    out = {sc: (t["Y.%s.A.new.share_e.mean" % sc], t["Y.%s.A.new.share_e.lo" % sc]) for sc in ("mem", "int")}
    out["ok"] = all(lo >= s["thresholds"]["share_min"] for _, lo in (out["mem"], out["int"]))
    return out


def or_text(o: dict) -> str:
    g, lo = o["g_full"], o.get("g_full_lo90", {})
    f = lambda sc: "ḡ_full S-%s′ %s, нижняя граница 90 %% %s" % (sc, num(g[sc], "%.5f"), num(lo[sc], "%.5f") if sc in lo else "—")  # noqa: E731
    return ("в согласованной постановке после X1/W5 часы активности не дают доступного преимущества над лучшей календарной памятью (%s; %s): слои поглощают различие C" % (f("mem"), f("int")))


def syn_text(s: dict, a: dict) -> str:
    m, i, v, th = s["a"], s["a1"], s["v"], s["thresholds"]
    parts = ("допуск AC-SYN не пройден (admitted = False; (а) S-mem′ %s: share_e,new %s [%s; %s], Δe(AC−ACP) %s, верх %s; (а′) S-int′ %s: share_e,new %s [%s; %s]; (в) S-null′ %s: ΔQ(AC−ACT) %s %%, ΔQ(ACP−ACT) %s %%; порог share %s, (в) ≥ %s %%)" % (
        _ps(m["passed"]), num(m["Y.mem.B.new.share_e.mean"], "%.3f"), num(m["Y.mem.B.new.share_e.lo"], "%.3f"), num(m["Y.mem.B.new.share_e.hi"], "%.3f"), num(m["Y.mem.B.new.d_AM_AMP_e.mean"], "%.5f"), num(m["Y.mem.B.new.d_AM_AMP_e.hi"], "%.5f"),
        _ps(i["passed"]), num(i["Y.int.B.new.share_e.mean"], "%.3f"), num(i["Y.int.B.new.share_e.lo"], "%.3f"), num(i["Y.int.B.new.share_e.hi"], "%.3f"),
        _ps(v["passed"]), num(v["Y.null.B.dq_new_AM_AMT_pct"], "%+.3f"), num(v["Y.null.B.dq_new_AMP_AMT_pct"], "%+.3f"), num(th["share_min"], "%g"), num(th["null_min_pct"], "%g")))
    sa = "share_A S-mem′ %s [нижняя %s], S-int′ %s [нижняя %s]" % (num(a["mem"][0], "%.3f"), num(a["mem"][1], "%.3f"), num(a["int"][0], "%.3f"), num(a["int"][1], "%.3f"))
    sb = "share_Б S-mem′ %s, S-int′ %s" % (num(m["Y.mem.B.new.share_e.mean"], "%.3f"), num(i["Y.int.B.new.share_e.mean"], "%.3f"))
    if a["ok"]:
        return "модуль памяти извлекает эффект при замороженных слоях (%s), но после рабочей адаптации доверия и поправки перерыва польза не сохраняется (%s); %s" % (sa, sb, parts)
    return "даже при замороженных слоях новая процедура не извлекает эффект памяти по активности на конечном F (%s; %s); %s" % (sa, sb, parts)


def code_of(cp: dict, rep: Path = C.REP) -> tuple:
    """(код, результат-текст) по ключам; ветка — `ac_eval_cfg.branch`."""
    br = C.branch(cp)
    if br == "0p":
        return "AC-DEC-0п", or_text(cp[C.OR])
    if br != "0d":
        raise SystemExit("AC-DEC-0 не применим: допуск пройден (ветка %s)" % br)
    a = a_level(cp, rep)
    return ("AC-DEC-0д-А" if a["ok"] else "AC-DEC-0д-0"), syn_text(cp[C.SYN], a)


def dec0(cp: dict, rep: Path = C.REP) -> pd.DataFrame:
    code, res = code_of(cp, rep)
    txt = "%s. Следующий шаг: %s; пилот не запускался, S-RCK не заменяется" % (res, NEXT[code])
    return pd.DataFrame([dict(id="AC-DEC", condition="исход допуска (разд. 8.4): %s" % ("AC-OR: предпроверка не пройдена" if code == "AC-DEC-0п" else "AC-SYN: admitted = False"), value=code, threshold="—", passed=False, text=txt),
                         dict(id="ответ Ж-271", condition="%s: «да» только при AC-DEC-1" % QUESTION, value=NOT_CHECKED, threshold="—", passed=False, text="не проверено — %s: %s" % (code, res))])
