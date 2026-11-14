"""Проверки S-AC-DOC (D.G1, A.G4, A.G5): `problems(txt, d)`, `check()`, `check_phrase()`, `check_limits()` — только чтение (sha256 входов и отчёта до и после).
D.G1: первая и вторая строки по разд. 8.3; код AC-DEC и его текст (результат с числом + «Следующий шаг») = независимому выводу `ac_eval_gd.dec_rows` по таблицам (пилот) или `ac_eval_dec0.dec0` по ключам (№ 182 б); ответ «да» ⇔ AC-DEC-1;
«лучше» / «подтверждено» — по Δ и p (`ac_eval_tab.verdict`, без обращения к записанной колонке); запрещённые формулировки разд. 8.3; sha таблиц = ключу `S.AC.eval`; реестр; отчёт = пересборке. Мутанты AC-M19 (в памяти): «подтверждено» при p ≥ 0,05, «да» не при AC-DEC-1,
«параметры восстановлены», AC-DEC без шага. A.G4 — `check_phrase`: 128 сочетаний (знак × подтверждено) для (i), (ii), (iii-н) = `ac_spec_chk.phrase_ref`; мутанты AC-M28. A.G5 — `check_limits`: 8 чисел абзаца ограничений = ключам `S_AL_SYN.csv` / `AC_DX.csv`; мутант AC-M30."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import ac_doc as DOC
from models_v2.s18 import ac_doc_sec as S
from models_v2.s18 import ac_eval as E
from models_v2.s18 import ac_eval_cfg as C
from models_v2.s18 import ac_eval_dec0 as D0
from models_v2.s18 import ac_eval_gd as GD
from models_v2.s18 import ac_eval_tab as T

BANNED = (r"эквивалентн", r"(?<!не )независимое подтверждение", r"параметры восстановлены", r"(?<![а-яё])полезен", r"замена S-RCK", r"изученн\w+ истори\w+ (?:как|—) подтвержд")
BANNED0 = ("лучше", "подтверждено", "подтверждение", "улучшил")
PINNED = {"S_AL_SYN.csv": "7a15597dd3b934f0", "AC_DX.csv": "048793c1d990b656"}


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def ref_dec(d: dict) -> pd.DataFrame:
    return (GD.dec_rows(d["tb"], d["gd"], d["st"], {}) if d["pilot"] else D0.dec0(d["cp"], d["rep"])).set_index("id")


def p_head(txt: str, d: dict, ref: pd.DataFrame) -> list:
    lines, k = txt.split("\n"), d["cp"][C.KEY]
    code, ans, dec = str(ref.loc["AC-DEC", "value"]), str(ref.loc["ответ Ж-271", "value"]), d["dec"]
    bad = ["первая строка не пометка разд. 8.3"] * (lines[0] != DOC.MARK)
    bad += ["вторая строка не «%s: <ответ> — <код AC-DEC>: …»" % D0.QUESTION] * (not lines[1].startswith("%s: %s — %s: " % (D0.QUESTION, ans, code)))
    for i in ("AC-DEC", "ответ Ж-271") + (("фраза Ж-272",) if d["pilot"] else ()):
        bad += ["строка %s таблицы DEC ≠ выводу по таблицам и ключам (№ 182 б)" % i] * (tuple(dec.loc[i, ["value", "text"]].fillna("").astype(str)) != tuple(ref.loc[i, ["value", "text"]].fillna("").astype(str)))
    bad += ["ответ «да» не при AC-DEC-1 (или «нет» при AC-DEC-1)"] * ((ans == "да") != (code == "AC-DEC-1") or (k.get("answer") == "да") != (code == "AC-DEC-1"))
    bad += ["decision ключа S.AC.eval ≠ таблице DEC"] * (k.get("decision") != str(dec.loc["AC-DEC", "value"]))
    txt2 = str(dec.loc["AC-DEC", "text"])
    return bad + ["текст AC-DEC без конкретного результата (число) или без «Следующий шаг»"] * ("Следующий шаг: " not in txt2 or not re.search(r"\d", txt2.split("Следующий шаг")[0]))


def p_words(txt: str, d: dict) -> list:
    low = txt.split("\n", 1)[1].lower()
    bad = ["запрещённая формулировка /%s/" % p for p in BANNED if re.search(p, low, re.IGNORECASE)]      # low — нижний регистр: шаблоны с заглавными («S-RCK») без флага не срабатывали
    return bad + ["слово «%s» в отчёте об исходе без сравнения" % w for w in BANNED0 if not d["pilot"] and re.search(r"(?<![а-яё])%s(?![а-яё])" % w, low)]


def p_phrase(txt: str, d: dict) -> list:
    from models_v2.s18 import ac_spec_chk as REF
    n, lines = txt.count(GD.PHRASE), txt.split("\n")
    if not d["pilot"]:
        return ["фраза Ж-272 в отчёте об исходе без пилота"] * (n > 0)
    st = d["st"]
    r = lambda h, b, sp: (float(GD._r(st, h, b)["delta_pct"]), float(GD._r(st, h, b)["p_holm_N"])) + ((float(GD._r(st, h, b)["p_spa_c"]),) if sp else ())  # noqa: E731
    want = bool(REF.phrase_ref(r("S-ACT", "S-RCK", False), r(T.AC, "S-ACO", False), r(T.AC, T.HYP["H-AC1"], True)))
    return ["фраза Ж-272 ≠ ac_spec_chk.phrase_ref (ожидалась %s)" % ("есть" if want else "нет")] * (n != int(want) or (want and GD.PHRASE not in lines[2]))


def p_verdict(d: dict) -> list:
    if not d["pilot"]:
        return []
    m = d["st"][d["st"]["kind"] == "main"]
    return ["вердикт %s|%s ≠ правилу по Δ и p (№ 125/158/182 б)" % (r["series"], r["base"]) for _, r in m.iterrows()
            if r["verdict"] != T.verdict(r["delta_pct"], r["p_holm_N"], r["p_spa_c"] if T.need_spa(r["series"], r["base"]) else None, r["base"])]


def p_sha(d: dict) -> list:
    k, cp, rep = d["cp"][C.KEY], d["cp"], d["rep"]
    outs = {n: _sha(rep / n) for n in k["outputs"] if (rep / n).exists()}
    bad = ["sha %s ≠ ключу S.AC.eval" % n for n, v in k["outputs"].items() if outs.get(n) != v]
    for key, name in ((C.OR, "S_AC_OR.csv"), (C.SYN, "S_AC_SYN.csv")):
        w = (cp.get(key) or {}).get("csv_sha256")
        bad += ["sha %s ≠ ключу %s" % (name, key)] * (w is not None and (not (rep / name).exists() or _sha(rep / name) != w))
    return bad + ["набор выходов ключа ≠ ожидаемому"] * (set(k["outputs"]) != ({E.DEC} if not d["pilot"] else set(E.OUTS)))


def p_syn(d: dict) -> list:
    """Части допуска в ключе = правилам разд. 5.8 (по числам ключа), admitted = (а) ∧ (а′) ∧ (в); исход ↔ admitted."""
    if d["br"] == "0p":
        return []
    s = d["cp"][C.SYN]
    sm, nm, a, a1, v = s["thresholds"]["share_min"], s["thresholds"]["null_min_pct"], s["a"], s["a1"], s["v"]
    bad = ["(а) ≠ правилу: нижняя граница share ≥ порога и верхняя Δe(AC−ACP) < 0"] * (bool(a["passed"]) != bool(a["Y.mem.B.new.share_e.lo"] >= sm and a["Y.mem.B.new.d_AM_AMP_e.hi"] < 0))
    bad += ["(а′) ≠ правилу: нижняя граница share ≥ порога"] * (bool(a1["passed"]) != bool(a1["Y.int.B.new.share_e.lo"] >= sm))
    bad += ["(в) ≠ правилу: оба ΔQ ≥ порога"] * (bool(v["passed"]) != bool(min(v["Y.null.B.dq_new_AM_AMT_pct"], v["Y.null.B.dq_new_AMP_AMT_pct"]) >= nm))
    bad += ["admitted ≠ (а) ∧ (а′) ∧ (в)"] * (bool(s["admitted"]) != bool(a["passed"] and a1["passed"] and v["passed"]))
    return bad + ["admitted ≠ исходу (пилот ⇔ admitted = True)"] * (bool(s["admitted"]) != d["pilot"])


def p_reg(d: dict) -> list:
    rg, tr = d["cp"][C.REG], d["tr"]
    bad = ["реестр: не 4 строки S-AC*"] * (len(tr) != 4 or set(tr["id"]) != set(DOC.IDS))
    stat = tr["status"].str.startswith("не запускалось")
    bad += ["реестр: статус «не запускалось» ≠ исходу (допуск %s)" % ("пройден" if d["pilot"] else "не пройден")] * (bool(stat.any()) if d["pilot"] else not bool(stat.all()))
    return bad + ["registered_at реестра ≠ ключу"] * (set(tr["registered_at"]) != {rg["registered_at"]})


def problems(txt: str, d: dict) -> list:
    ref = ref_dec(d)
    pos = [txt.find("## %d. " % (i + 1)) for i in range(len(DOC.HEADS[d["br"]]))]
    bad = p_head(txt, d, ref) + p_words(txt, d) + p_phrase(txt, d) + p_verdict(d) + p_sha(d) + p_syn(d) + p_reg(d)
    bad += ["разделы отсутствуют или не по порядку"] * (min(pos) < 0 or pos != sorted(pos))
    bad += limits_problems(txt, d)
    return bad + ["отчёт ≠ пересборке из таблиц и ключей"] * (txt != DOC.build(d))


def limits_problems(txt: str, d: dict) -> list:
    al, dx = d["al"], d["dx"]
    vals = [float((al if s == "S_AL_SYN.csv" else dx)[k]) for s, k in S.LIMIT_KEYS]
    bad = ["абзац ограничений ≠ шаблону ADD разд. 3 с числами из ключей"] * (S.limits_text(al, dx) not in txt)
    return bad + ["число %s ключа не в тексте" % S.fmt(v) for v in vals if S.fmt(v) not in txt]


def check(rep: Path = DOC.REP, ckpt: Path = DOC.CKPT, **kw) -> list:
    p = rep / DOC.REPORT
    if not p.exists():
        return ["нет отчёта %s" % DOC.REPORT]
    ins = [p, ckpt] + [rep / n for n in E.OUTS + (E.DEC,) if (rep / n).exists()]
    h0, d, txt = [_sha(x) for x in ins], DOC.load(rep, ckpt, **kw), p.read_text(encoding="utf-8")
    bad = problems(txt, d)
    bad += [] if bad else ["мутант AC-M19 не пойман: %s" % n for n, m in mutants(txt, d) if not problems(m, d)]
    return bad + ["--check изменил входы или отчёт"] * (h0 != [_sha(x) for x in ins])


def mutants(txt: str, d: dict) -> list:
    lines = txt.split("\n")
    swap = lambda a, b: txt.replace(a, b, 1)  # noqa: E731
    out = [("«параметры восстановлены»", txt + "\nпараметры восстановлены"), ("AC-DEC без шага", swap("Следующий шаг", "Дальше"))]
    if lines[1].split(" — ")[0].split(": ")[-1] != "да":
        out.append(("«да» не при AC-DEC-1", swap(lines[1], lines[1].replace(": " + str(d["dec"].loc["ответ Ж-271", "value"]) + " —", ": да —", 1))))
    if d["pilot"] and "не подтверждено" in txt:
        out.append(("«подтверждено» при p ≥ 0,05", swap("не подтверждено", "подтверждено")))
    return out


def _stx(i: tuple, ii: tuple, iii: tuple) -> pd.DataFrame:
    rows = [("S-ACT|S-RCK", *i, 0.5), ("S-AC|S-ACO", *ii, 0.5), ("S-AC|S-ACT", *iii)]
    return pd.DataFrame([dict(kind="main", hypothesis=h, delta_pct=s * 1e-3, p_holm_N=ph, p_spa_c=ps) for h, s, ph, ps in rows])


def check_phrase() -> list:
    from models_v2.s18 import ac_eval_chk2 as K2
    from models_v2.s18 import ac_spec_chk as REF
    bad, n_true = [], 0
    sg, pv = (-1, 1), (0.01, 0.2)
    cases = [((a, b), (c, e), (f, g, h)) for a in sg for b in pv for c in sg for e in pv for f in sg for g in pv for h in pv]
    muts = {"фраза всегда": lambda st: True, "фраза инверсия": lambda st: not GD.phrase(st), "без iii-н": lambda st: GD.better(st, "S-ACT", "S-RCK") and GD.better(st, "S-AC", "S-ACO"),
            "iii-н без SPA": lambda st: GD.better(st, "S-ACT", "S-RCK") and GD.better(st, "S-AC", "S-ACO") and not (GD._r(st, "S-AC", "S-ACT")["delta_pct"] < 0 and GD._r(st, "S-AC", "S-ACT")["p_holm_N"] < 0.05)}
    diff = dict.fromkeys(muts, 0)
    for i, ii, iii in cases:
        st = _stx(i, ii, iii)
        want = bool(REF.phrase_ref((i[0] * 1e-3, i[1]), (ii[0] * 1e-3, ii[1]), (iii[0] * 1e-3, iii[1], iii[2])))
        got = DOC.S.phrase_block(st)
        bad += ["фраза в тексте ≠ phrase_ref на %s" % ((i, ii, iii),)] * (bool(got) != want or (want and GD.PHRASE not in got[0]))
        n_true += want
        for k, f in muts.items():
            diff[k] += bool(f(st)) != want
    bad += ["мутант AC-M28 «%s» не пойман" % k for k, v in diff.items() if v == 0]
    print("правило фразы: %d сочетаний, фраза в %d; мутантов поймано %d из %d" % (len(cases), n_true, sum(v > 0 for v in diff.values()), len(muts)))
    return bad + K2.known_answer_2x2() + ["фраза в %d сочетаниях ≠ 7" % n_true] * (n_true != 7)


SPEC_COMMIT, DX_REL = "98ddd38e", "docs/otchety/harj_struct/AC_DX.csv"
OK_DIFF = re.compile(r"^(input_sha256\..*CHECKPOINT.*|note\.changed_in_numbers.*)$")


def dx_sha_problems() -> list:
    """sha AC_DX.csv: версия спецификации (PINNED) либо текущая, отличающаяся от коммита 98ddd38e только строкой input_sha256…CHECKPOINT… и note.changed_in_numbers."""
    import difflib
    import subprocess
    if _sha(DOC.HS / "AC_DX.csv")[:16] == PINNED["AC_DX.csv"]:
        return []
    r = subprocess.run(["git", "show", "%s:%s" % (SPEC_COMMIT, DX_REL)], cwd=C.ROOT, capture_output=True, text=True)
    if r.returncode:
        return ["AC_DX.csv: нет эталона git show %s (%s)" % (SPEC_COMMIT, r.stderr.strip()[:80])]
    new = (DOC.HS / "AC_DX.csv").read_text(encoding="utf-8").splitlines()
    ch = [x[1:] for x in difflib.unified_diff(r.stdout.splitlines(), new, lineterm="", n=0) if x[:1] in "+-" and x[:3] not in ("+++", "---")]
    return ["AC_DX.csv отличается от %s не только допустимыми строками: %s" % (SPEC_COMMIT, x[:80]) for x in ch if not OK_DIFF.match(x)]


def add_values_problems(al: dict, dx: dict) -> list:
    """8 чисел по ключам = числам, напечатанным в таблице S_AC_SPEC_ADD.md разд. 3 (до 6 значащих цифр)."""
    t, bad = (DOC.HS / "S_AC_SPEC_ADD.md").read_text(encoding="utf-8"), []
    for s, k in S.LIMIT_KEYS:
        m = re.search(r"\| `%s` \| `%s` \| (\S+) \|" % (re.escape(k), re.escape(s)), t)
        v = float((al if s == "S_AL_SYN.csv" else dx)[k])
        want = float(m.group(1).replace(",", ".").replace("−", "-")) if m else None
        bad += ["%s: ключ %s ≠ ADD %s" % (k, S.fmt(v), m.group(1) if m else "нет строки")] * (want is None or abs(v - want) > 1e-5 * abs(want))        # ADD печатает 6 значащих цифр
    return bad


def check_limits(rep: Path = DOC.REP, ckpt: Path = DOC.CKPT, **kw) -> list:
    al, dx = DOC._kv(DOC.HS / "S_AL_SYN.csv"), DOC._kv(DOC.HS / "AC_DX.csv")
    bad = ["sha256 S_AL_SYN.csv = %s ≠ %s" % (_sha(DOC.HS / "S_AL_SYN.csv")[:16], PINNED["S_AL_SYN.csv"])] * (_sha(DOC.HS / "S_AL_SYN.csv")[:16] != PINNED["S_AL_SYN.csv"])
    bad += dx_sha_problems() + add_values_problems(al, dx)
    vals = [float((al if s == "S_AL_SYN.csv" else dx)[k]) for s, k in S.LIMIT_KEYS]
    src = "\n".join(p.read_text(encoding="utf-8") for p in sorted(Path(__file__).parent.glob("ac_doc*.py")) + sorted(Path(__file__).parent.glob("ac_eval*.py")))
    forms = lambda v: {S.fmt(abs(v)), S.fmt(abs(v)).replace(",", ".")}  # noqa: E731
    bad += ["число %s вписано в генератор (№ 151)" % S.fmt(v) for v in vals if any(f in src for f in forms(v))]
    bad += ["мутант AC-M30 (число вписано в генератор) не пойман"] * (not any(f in src + 'X = "%s"' % S.fmt(vals[0]) for f in forms(vals[0])))
    p = Path(rep) / DOC.REPORT
    if p.exists():
        txt = p.read_text(encoding="utf-8")
        bad += limits_problems(txt, dict(al=al, dx=dx))
        bad += ["мутант AC-M30 (число подменено) не пойман"] * (not limits_problems(txt.replace(S.fmt(vals[0]), S.fmt(vals[0] * 1.1), 1), dict(al=al, dx=dx)))
    print("8 чисел абзаца: %s" % ", ".join(S.fmt(v) for v in vals))
    return bad + ["нечисловой ключ в таблицах чисел"] * (not np.isfinite(vals).all())
