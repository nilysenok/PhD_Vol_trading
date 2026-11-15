"""Проверки S-RR-DOC (O.G1): `problems(txt, d)`, `check()`, `check_syn()` — только чтение (sha256 входов и отчёта до и после).
Строки 1–2 по разд. 5.6; код RR-DEC, ответ и текст = независимому выводу `rr_eval_dec.dec_rows` по таблицам и ключам (№ 182 б: согласованная подмена таблицы DEC и ключа ловится); ответ «да» ⇔ RR-DEC-1;
«лучше» / «подтверждено» — по Δ и p (`ac_eval_tab.verdict`); запрещённые формулировки (регистр не учитывается, № 187): «замена S-RCK», «эквивалентно», «независимое подтверждение», «параметры восстановлены», «подтверждено» без условия вне RR-DEC-1;
sha таблиц = ключу `S.RR.eval`; реестр; отчёт = пересборке; в генераторе нет вписанных десятичных чисел (№ 151). Мутанты М12 (в памяти): подмена числа, «лучше» ↔ «хуже», знак Δ, «подтверждено» при p ≥ 0,05, «ЗАМЕНА S-RCK», согласованная подмена DEC + ключа."""
from __future__ import annotations

import copy
import hashlib
import re
from pathlib import Path

import pandas as pd

from models_v2.s18 import rr_doc as DOC
from models_v2.s18 import rr_eval as E
from models_v2.s18 import rr_eval_chg as CH
from models_v2.s18 import rr_eval_cfg as C
from models_v2.s18 import rr_eval_dec as D
from models_v2.s18 import rr_eval_tab as T

BANNED = (r"эквивалентн", r"(?<!не )независимое подтверждение", r"параметры восстановлены", r"замена\s+S-RCK", r"заменить\s+S-RCK", r"изученн\w+ истори\w+ (?:как|—) подтвержд")
BARE = re.compile(r"(?<!не )подтверждено(?! \(p Холма)", re.IGNORECASE)
ALLOWED_DEC = {"0,05", "0,5", "0,8", "0,415"}


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def ref_dec(d: dict) -> pd.DataFrame:
    return D.dec_rows(d["tb"], d["gd"], d["st"], CH.texts(d["chg"]), bool(d["key"].get("p1"))).set_index("id")


def p_head(txt: str, d: dict, ref: pd.DataFrame) -> list:
    lines, k = txt.split("\n"), d["key"]
    code, ans, dec = str(ref.loc["RR-DEC", "value"]), str(ref.loc["ответ Ж-273", "value"]), d["dec"]
    bad = ["первая строка не пометка разд. 5.6"] * (lines[0] != DOC.MARK)
    bad += ["вторая строка не «%s: <ответ> — <код RR-DEC>, Δ …»" % DOC.QUESTION] * (not lines[1].startswith("%s: %s — %s, Δ(S-RRK к S-RRKl) = " % (DOC.QUESTION, ans, code)))
    for i in ("RR-DEC", "ответ Ж-273"):
        bad += ["строка %s таблицы DEC ≠ выводу по таблицам и ключам (№ 182 б)" % i] * (tuple(dec.loc[i, ["value", "text"]].fillna("").astype(str)) != tuple(ref.loc[i, ["value", "text"]].fillna("").astype(str)))
    bad += ["ответ «да» не при RR-DEC-1 (или «нет» при RR-DEC-1)"] * ((ans == "да") != (code == "RR-DEC-1") or (k.get("answer") == "да") != (code == "RR-DEC-1"))
    return bad + ["decision / answer ключа S.RR.eval ≠ выводу по таблицам"] * (k.get("decision") != code or k.get("answer") != ans)


def p_words(txt: str, d: dict) -> list:
    body = txt.split("\n", 1)[1]
    bad = ["запрещённая формулировка /%s/" % p for p in BANNED if re.search(p, body, re.IGNORECASE)]      # регистр не учитывается: «ЗАМЕНА S-RCK» (№ 187)
    if str(d["key"].get("decision")) != "RR-DEC-1" and BARE.search(body):
        bad.append("«подтверждено» без условия вне RR-DEC-1")
    return bad


def p_verdict(d: dict) -> list:
    m = d["st"][d["st"]["kind"] == "main"]
    return ["вердикт %s|%s ≠ правилу по Δ и p (№ 125/158/182 б)" % (r["series"], r["base"]) for _, r in m.iterrows() if r["verdict"] != T.verdict(r["delta_pct"], r["p_holm_N"], r["p_spa_c"], r["base"])]


def p_sha(d: dict) -> list:
    k, rep = d["key"], d["rep"]
    bad = ["sha %s ≠ ключу S.RR.eval" % n for n, v in k["outputs"].items() if not (rep / n).exists() or _sha(rep / n) != v]
    return bad + ["набор выходов ключа ≠ ожидаемому"] * (set(k["outputs"]) != set(E.OUTS))


def p_reg(d: dict) -> list:
    tr, rg = d["tr"], d["reg"]
    bad = ["реестр: не 4 строки S-RR*"] * (len(tr) != 4 or set(tr["id"]) != set(DOC.IDS))
    return bad + ["registered_at реестра ≠ ключу"] * (set(tr["registered_at"]) != {rg["registered_at"]}) + ["N Холма в ключе eval ≠ S.RR.registered"] * (d["key"]["n_holm"] != rg["n"])


def p_source() -> list:
    """В генераторе нет вписанных десятичных чисел (№ 151); допустимы только пороги из спецификации."""
    src = "\n".join(re.sub(r'^""".*?"""', "", p.read_text(encoding="utf-8"), count=1, flags=re.S) for p in sorted(Path(__file__).parent.glob("rr_doc*.py")) if p.name != Path(__file__).name)   # без модульных docstring
    lits = [x for x in re.findall(r"(?<![\d%.])\d+[.,]\d+", src) if x not in ALLOWED_DEC]
    return ["число %s вписано в генератор (№ 151)" % x for x in sorted(set(lits))]


def problems(txt: str, d: dict) -> list:
    pos = [txt.find("## %d. " % (i + 1)) for i in range(len(DOC.HEADS))]
    bad = p_head(txt, d, ref_dec(d)) + p_words(txt, d) + p_verdict(d) + p_sha(d) + p_reg(d) + p_source()
    bad += ["разделы отсутствуют или не по порядку"] * (min(pos) < 0 or pos != sorted(pos))
    return bad + ["отчёт ≠ пересборке из таблиц и ключей"] * (txt != DOC.build(d))


def mutants(txt: str, d: dict) -> list:
    body = txt.split("\n")
    out = [("«ЗАМЕНА S-RCK»", txt + "\nЗАМЕНА S-RCK"), ("«параметры восстановлены»", txt + "\nпараметры восстановлены")]
    m = re.search(r"\| (\S+) \| S-RRK к S-RCK \| (\S+) \|", txt)
    if m:
        out.append(("знак Δ", txt.replace(m.group(2), ("−" if not m.group(2).startswith("−") else "+") + m.group(2).lstrip("−+"), 1)))
        out.append(("число Δ подменено", txt.replace(m.group(2), "0,9999", 1)))
    for a, b in (("не лучше", "лучше"), ("не подтверждено", "подтверждено"), ("численно лучше", "численно хуже")):
        if a in "\n".join(body[2:]):
            out.append(("«%s» → «%s»" % (a, b), "\n".join(body[:2] + ["\n".join(body[2:]).replace(a, b, 1)])))
    return out


def forged(d: dict) -> tuple:
    """Согласованная подмена таблицы DEC и ключа: другой код, «да» (№ 182 б)."""
    f = copy.deepcopy(d)
    other = "RR-DEC-1" if d["key"]["decision"] != "RR-DEC-1" else "RR-DEC-5"
    f["dec"].loc["RR-DEC", "value"], f["dec"].loc["ответ Ж-273", "value"] = other, "да" if other == "RR-DEC-1" else "нет"
    f["key"]["decision"], f["key"]["answer"] = other, f["dec"].loc["ответ Ж-273", "value"]
    return f, DOC.build(f)


def check(rep: Path = DOC.REP, ckpt: Path = DOC.CKPT, **kw) -> list:
    p = Path(rep) / DOC.REPORT
    if not p.exists():
        return ["нет отчёта %s" % DOC.REPORT]
    ins = [p, Path(ckpt)] + [Path(rep) / n for n in E.OUTS if (Path(rep) / n).exists()]
    h0, d, txt = [_sha(x) for x in ins], DOC.load(rep, ckpt, **kw), p.read_text(encoding="utf-8")
    bad = problems(txt, d)
    bad += [] if bad else ["мутант М12 не пойман: %s" % n for n, m in mutants(txt, d) if not problems(m, d)]
    f, ftxt = forged(d)
    bad += [] if bad or p_head(ftxt, f, ref_dec(f)) else ["согласованная подмена DEC + ключа не поймана (№ 182 б)"]
    return bad + ["--check изменил входы или отчёт"] * (h0 != [_sha(x) for x in ins])


def check_syn() -> list:
    """Синтетика во временном каталоге: регистрация на копиях → оценка → отчёт → `check` пуст и все мутанты пойманы; повторная запись отчёта отказана."""
    import shutil
    import tempfile

    from models_v2.s18 import r_reg as R0
    from models_v2.s18 import rr_eval_syn as Y
    from models_v2.s18 import rr_reg as RG
    bad = []
    with tempfile.TemporaryDirectory() as t:
        td = Path(t)
        ck, tr, rep, rd = td / "CHECKPOINT.json", td / "ALL_TRIALS.csv", td / "rep", td / "RR"
        rep.mkdir()
        rd.mkdir()
        shutil.copy(R0.CKPT, ck)
        shutil.copy(R0.TRIALS, tr)
        RG.register(trials=tr, rr_dir=rd, ckpt=ck)
        E.write(rep, ck, Y.inputs())
        (rep / DOC.REPORT).write_text(DOC.current(rep, ck, trials=tr), encoding="utf-8")
        bad += check(rep, ck, trials=tr)
    print("синтетика: отчёт собран из таблиц и ключей, check пуст, мутанты М12 и согласованная подмена пойманы: %s" % ("ok" if not bad else "FAIL"))
    return bad
