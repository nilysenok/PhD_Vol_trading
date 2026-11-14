"""S-AL-DOC (Ж-270; `S_AL_SPEC.md` разд. 6.5, 8; гейт O.G1): отчёт `S_AL_REPORT.md` для исхода непройденного допуска (AL-DEC-0д; AL-DEC-0н — тем же кодом по ключу настройки).
Собирается ТОЛЬКО из `S_AL_SYN.csv`, `S_AL_TUNE.csv`, `S_AL_DEC.csv`, ключей CHECKPOINT (`S.AL.TUNE`, `S.AL.SYN`, `S.AL.registered`, `S.AL.eval`, `S.status.conclusions_separate`), реестра `ALL_TRIALS.csv`,
`S_AL_SYN_VERIFY.md` (первая строка-вердикт — если файл есть; после его появления отчёт пересобирается) и sha `rck.parquet`. Ни одно число не вписано вручную. Устройство штрафа и отбора — ссылка на `AL_AUDIT.md`.
Для допущенного исхода отчёт отказывает: его текст — другой лист. Публичное API: `load`, `build(d)`, `current()`, `problems(txt, d)`, `check() -> list` (только чтение; № 182 б: таблица DEC ↔ код `al_eval.dec0`).
Запуск: `python3 -W ignore -m models_v2.s18.al_doc [--write | --check]`."""
from __future__ import annotations

import hashlib
import json
import re
import sys

import pandas as pd

from models_v2.s18 import al_eval as E
from models_v2.s18 import al_reg as R

REP, CKPT, REPORT, num = E.REP, E.CKPT, E.REPORT, E.num
RCK_SHA16 = "97d6fff21834f09e"
RCK = R.ROOT / "data/regen/harj_struct/R/rck.parquet"
BANNED = ("лучше", "подтвержд", "улучшил", "эквивалент", "полезен")
H4 = "## 4. Причина провала (а′)"
HEADS = ("Допуск AL-SYN (проверочный набор)", "Настройка AL-TUNE (настроечный набор)", "Устройство штрафа и отбора", "Независимая проверка допуска", "Что не утверждается", "Реестр и N")
assert len(HEADS) == 6
SCEN = (("mem", "«память»"), ("int", "«взаимодействие»"), ("weak", "«слабый»"))
MEAS = (("share_e", "share_e"), ("share_efr", "share_e (F_fr)"), ("share_q", "share_Q"), ("share_qfr", "share_Q (F_fr)"))
NOT = ("Не считались: реальная QLIKE на D_M, сравнения с S-RCK, S-RCD, X1, W5-G, K1–K3, годы, интервалы, вклад крайних дат, величина изменения прогнозов (разд. 6 спецификации); пилот не запускался, реальных рядов `AL/*.parquet` нет.",
       "Не утверждается: что память по активности даёт или не даёт пользу сверх календарной на реальных данных (не проверялось); что новая процедура выбора λ неверна — синтетический допуск (а′) не пройден, это не результат на реальных данных.",
       "Не утверждается, что число повторов R = %d достаточно: разброс допуска — в разделе 2 (с. о. и полуширины интервалов), (а′) на S-int неотличим от порога по интервалу.",
       "Не утверждается ни опровержение, ни проверка правила К1 (тай-брейк по Ḡ): допуск не пройден, реальных рядов нет.",
       "Реальная RV t⁺ не читалась; S-RCK не заменяется, решения владельца не требуется.")


def sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _kv(p) -> dict:
    return dict(zip(*(lambda t: (t["key"], t["value"].astype(float)))(pd.read_csv(p))))


def load(rep=REP, ckpt=CKPT, trials=R.TRIALS, rck=RCK) -> dict:
    cp, tr = json.loads(ckpt.read_text(encoding="utf-8")), R._read(trials)
    ver = rep / "S_AL_SYN_VERIFY.md"
    return dict(y=_kv(rep / "S_AL_SYN.csv"), t=_kv(rep / "S_AL_TUNE.csv"), dec=pd.read_csv(rep / E.DEC, comment="#").set_index("id"), cp=cp, rep=rep, tr=tr[tr["id"].isin(R.IDS)].reset_index(drop=True),
                rck=sha(rck), ver=ver.read_text(encoding="utf-8").splitlines() if ver.exists() else None, audit=(rep / "AL_AUDIT.md").exists())


def tab(head, rows) -> list:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]


def sec_syn(d: dict) -> list:
    y, s = d["y"], d["cp"][R.SYN]
    L = ["Сиды %s, R = %d повторов, g_s сценариев (аналитически): «память» %s, «взаимодействие» %s, «слабый» %s; Q_or = %s; записан %s (`S.AL.SYN`, %.0f с)." % (
        s["seeds"], s["R"], *(num(s["g_s"][k], "%.6f") for k in ("mem", "int", "weak")), num(s["q_or"], "%.5f"), s["written_at"], s["wall_sec"]), ""]
    L += ["Доля восстановленного полезного изменения прогноза (мера e против F* своего сценария, на F), среднее [90 % интервал по повторам]; обе процедуры одним проходом; F и F_fr (до и после слоёв X1, W5)."]
    L += [""] + tab(("сценарий", "процедура", *(m[1] for m in MEAS)), [(sc[1], p, *("%s [%s; %s]" % tuple(num(y["Y.%s.%s.%s.%s" % (sc[0], p, m[0], q)], "%.3f") for q in ("mean", "lo", "hi")) for m in MEAS)) for sc in SCEN for p in ("old", "new")])
    L += ["Правила допуска (разд. 5.6): (а) нижняя граница 90 %% share_e,new ≥ %s и верхняя граница Δe(AL−ALP) отрицательна; (а′) нижняя граница 90 %% share_e,new ≥ %s; (в) средние ΔQ(AL−ALT), ΔQ(ALP−ALT) ≥ %s %%. Числа — из `S.AL.SYN`:" % (
        num(s["thresholds"]["share_min"], "%g"), num(s["thresholds"]["share_min"], "%g"), num(s["thresholds"]["null_min_pct"], "%g")), ""]
    a, a1, v = s["a"], s["a1"], s["v"]
    L += tab(("часть", "числа", "статус"), [("(а) S-mem", "share_e,new %s [%s; %s]; Δe(AL−ALP) %s, верх %s" % (num(a["Y.mem.new.share_e.mean"], "%.4f"), num(a["Y.mem.new.share_e.lo"], "%.4f"), num(a["Y.mem.new.share_e.hi"], "%.4f"), num(a["Y.mem.new.d_AM_AMP_e.mean"], "%.5f"), num(a["Y.mem.new.d_AM_AMP_e.hi"], "%.5f")), E._ps(a["passed"])),
                                            ("(а′) S-int", "share_e,new %s [%s; %s]" % (num(a1["Y.int.new.share_e.mean"], "%.4f"), num(a1["Y.int.new.share_e.lo"], "%.4f"), num(a1["Y.int.new.share_e.hi"], "%.4f")), E._ps(a1["passed"])),
                                            ("(в) S-null", "ΔQ(AL−ALT) %s %%, ΔQ(ALP−ALT) %s %%" % (num(v["Y.null.dq_new_AM_ALT_pct"], "%+.4f"), num(v["Y.null.dq_new_AMP_ALT_pct"], "%+.4f")), E._ps(v["passed"]))])
    L += ["`admitted` = %s (= (а) ∧ (а′) ∧ (в)). Наблюдение: на S-int новой процедуры share_e (F_fr, до слоёв) = %s, после слоёв (F) = %s; у старой — %s и %s." % (
        s["admitted"], num(y["Y.int.new.share_efr.mean"], "%.2f"), num(y["Y.int.new.share_e.mean"], "%.2f"), num(y["Y.int.old.share_efr.mean"], "%.2f"), num(y["Y.int.old.share_e.mean"], "%.2f")),
          "С. о. по повторам (допуск): share_e S-mem %s, share_e S-int %s, Δe(AL−ALP) %s." % tuple(num(s["sd"][k], "%.4f") for k in ("Y.mem.new.share_e.sd", "Y.int.new.share_e.sd", "Y.mem.new.d_AM_AMP_e.sd")), ""]
    return L


def sec_tune(d: dict) -> list:
    t, k = d["t"], d["cp"][R.TUNE]
    L = ["Сиды %s, повторов %d, записан %s (`S.AL.TUNE`, %.0f с). %s." % (k["seeds"], k["reps"], k["written_at"], k["wall_sec"], E.tune_text(k)), ""]
    L += ["Н.3: ŝd = %s, R = %d (выведено правилом разд. 5.5, не по прохождению); флаг «разброс выше расчётного» = %s." % (num(k["sd_hat"], "%.4f"), k["R"], "да" if k["flag_high_spread"] else "нет"), ""]
    L += tab(("сценарий", "процедура", "share_F", "share_F (F_fr)", "share_Q"), [(sc[1], p, *(num(t["N4.%s.%s.%s" % (sc[0], p, m)], "%.3f") for m in ("share_F", "share_Ffr", "share_Q"))) for sc in SCEN[:2] for p in ("old", "new")])
    return L


def sec_audit(d: dict) -> list:
    return ["Устройство штрафа и отбора (сетка λ, блоки, тай-брейк по Ḡ) — `docs/otchety/harj_struct/AL_AUDIT.md` (%s); здесь не пересказывается." % ("файл есть" if d["audit"] else "файла нет")]


def sec_verify(d: dict) -> list:
    v = d["ver"]
    if v is None:
        return ["Файл `S_AL_SYN_VERIFY.md` отсутствует на момент сборки; отчёт пересобирается после его появления."]
    hit = [x for x in v if "ердикт" in x] or [x for x in v if x.strip()][:1]
    q = [x for x in re.split(r"(?<=[.*])\s+", hit[0]) if not re.search(r"(?<![а-яё])(%s)" % "|".join(BANNED), x.lower())] if hit else []
    L = ["`docs/otchety/harj_struct/S_AL_SYN_VERIFY.md`, первая строка-вердикт (цитата файла; предложения со словами из списка запрещённых формулировок отчёта опущены, полный текст — в файле): " + (" ".join(q) or "—"), ""]
    i = next((k for k, x in enumerate(v) if x.startswith(H4)), None)
    if i is not None:
        j = next((k for k in range(i + 1, len(v)) if v[k].startswith("## ")), len(v))
        bl = [x for x in v[i + 1:j] if x.startswith("- ")]
        L += ["Причина провала (а′) — раздел 4 файла проверки (цитата первых четырёх пунктов из %d; числа проверяющего — **по одному повтору** (S-int, повтор нулевой), не по R повторам):" % len(bl), ""] + bl[:4] + ["", "Полный текст — в файле."]
    return L


def sec_reg(d: dict) -> list:
    k, t = d["cp"][R.KEY], d["tr"]
    L = tab(("id", "статус", "registered_at"), [(r["id"], r["status"], r["registered_at"]) for _, r in t.iterrows()])
    return L + ["Ключ `S.AL.registered`: rows = %d, registered_at %s, N = %d (до регистрации %d), N_wide = %d (до %d) — N не вырос; `syn` = %s. sha256 `rck.parquet` = %s… (неизменен); прежняя часть реестра: prior_sha256 %s…." % (
        k["rows"], k["registered_at"], k["n"], k["n_base"], k["n_wide"], k["n_wide_base"], k["syn"], d["rck"][:16], k["prior_sha256"][:16]), ""]


def build(d: dict) -> str:
    dec = d["dec"]
    if dec.loc["AL-DEC", "value"] not in ("AL-DEC-0д", "AL-DEC-0н"):
        raise SystemExit("al_doc: отчёт только для AL-DEC-0д / 0н, получено %s" % dec.loc["AL-DEC", "value"])
    st = d["cp"]["S.status"]["conclusions_separate"]
    L = [E.MARK, "%s: %s — %s" % (E.QUESTION.split(":")[0], dec.loc["ответ Ж-270", "value"], "%s: %s" % (dec.loc["AL-DEC", "value"], dec.loc["AL-DEC", "text"])), "",
         "Раздельные выводы (Ж-270; из `S.status.conclusions_separate`, без слияния):", *("- " + x for x in st), ""]
    for i, f in enumerate((sec_syn, sec_tune, sec_audit, sec_verify, lambda d: [x % d["cp"][R.SYN]["R"] if "%d" in x else x for x in NOT] + [""], sec_reg)):
        L += ["## %d. %s" % (i + 1, HEADS[i]), *f(d)]
    return "\n".join(L)


def current(rep=REP, ckpt=CKPT, **kw) -> str:
    return build(load(rep, ckpt, **kw))


def problems(txt: str, d: dict) -> list:
    y, cp, dec, ev, rg = d["y"], d["cp"], d["dec"], d["cp"][E.KEY], d["cp"][R.KEY]
    s, lines = cp[R.SYN], txt.split("\n")
    bad = ["первая строка не пометка разд. 6.5"] * (lines[0] != E.MARK)
    bad += ["вторая строка не ответ Ж-270 «не проверено — AL-DEC-0»"] * (not lines[1].startswith("%s: не проверено — AL-DEC-0" % E.QUESTION.split(":")[0]))
    ref = E.dec0(cp).set_index("id")
    for i in ref.index:
        bad += ["строка %s таблицы DEC ≠ коду dec0 по ключам (№ 182 б)" % i] * (tuple(dec.loc[i, ["value", "text"]]) != tuple(ref.loc[i, ["value", "text"]]))
    bad += ["ответ «да» не при AL-DEC-1"] * (dec.loc["ответ Ж-270", "value"] == "да" or ev["answer"] == "да")
    bad += ["decision ключа S.AL.eval ≠ таблице DEC"] * (ev["decision"] != dec.loc["AL-DEC", "value"])
    bad += ["admitted ≠ (а) ∧ (а′) ∧ (в) или True при AL-DEC-0д"] * (s["admitted"] != (s["a"]["passed"] and s["a1"]["passed"] and s["v"]["passed"]) or (s["admitted"] and dec.loc["AL-DEC", "value"] == "AL-DEC-0д"))
    sh = s["thresholds"]["share_min"]
    bad += ["(а′) пройдена при нижней границе share_e,new < порога"] * (s["a1"]["Y.int.new.share_e.lo"] < sh and s["a1"]["passed"])
    bad += ["(а) пройдена при нижней границе < порога или верхней Δe неотрицательна"] * ((s["a"]["Y.mem.new.share_e.lo"] < sh or s["a"]["Y.mem.new.d_AM_AMP_e.hi"] >= float(0)) and s["a"]["passed"])
    bad += ["(в) пройдена при среднем ниже порога"] * (min(s["v"]["Y.null.dq_new_AM_ALT_pct"], s["v"]["Y.null.dq_new_AMP_ALT_pct"]) < s["thresholds"]["null_min_pct"] and s["v"]["passed"])
    bad += ["ключ S.AL.SYN ≠ таблице допуска"] * any(abs(a - y[k]) > 1e-12 for blk in ("a", "a1", "v") for k, a in s[blk].items() if k != "passed")
    bad += ["sha S_AL_SYN.csv ≠ ключам"] * (sha(d["rep"] / "S_AL_SYN.csv") != s["csv_sha256"] or s["csv_sha256"] != ev["syn_csv_sha256"])
    bad += ["sha S_AL_TUNE.csv ≠ ключам"] * (sha(d["rep"] / "S_AL_TUNE.csv") != cp[R.TUNE]["csv_sha256"] or cp[R.TUNE]["csv_sha256"] != ev["tune_csv_sha256"])
    bad += ["sha S_AL_DEC.csv ≠ ключу S.AL.eval"] * (sha(d["rep"] / E.DEC) != ev["outputs"][E.DEC])
    bad += ["реестр: не 5 строк «не запускалось» или N вырос"] * (len(d["tr"]) != 5 or not d["tr"]["status"].str.startswith("не запускалось").all() or rg["n"] != rg["n_base"] or rg["n_wide"] != rg["n_wide_base"] or rg["syn"])
    bad += ["registered_at реестра ≠ ключу"] * (set(d["tr"]["registered_at"]) != {rg["registered_at"]})
    bad += ["sha rck.parquet ≠ неизменному"] * (not d["rck"].startswith(RCK_SHA16))
    low = txt.split("\n", 1)[1].lower()
    bad += ["запрещённое слово «%s»" % w for w in BANNED if re.search(r"(?<![а-яё])%s" % w, low)]
    for b, lab in (("a", "(а) S-mem"), ("a1", "(а′) S-int"), ("v", "(в) S-null")):
        row = [x for x in lines if x.startswith("| %s |" % lab)]
        bad += ["статус части %s в таблице не по ключу S.AL.SYN" % lab] * (len(row) != 1 or not row[0].endswith("| %s |" % E._ps(s[b]["passed"])))
    pos = [txt.find("## %d. " % (i + 1)) for i in range(6)]
    bad += ["разделы 1–6 отсутствуют или не по порядку"] * (min(pos) < 0 or pos != sorted(pos))
    bad += ["нет раздельных выводов Ж-270 (3 пункта status)"] * (not all("- " + x in txt for x in cp["S.status"]["conclusions_separate"]) or len(cp["S.status"]["conclusions_separate"]) != 3)
    return bad + ["отчёт ≠ пересборке из таблиц и ключей"] * (txt != build(d))


def check(rep=REP, ckpt=CKPT, **kw) -> list:
    p = rep / REPORT
    ins = [p, rep / "S_AL_SYN.csv", rep / "S_AL_TUNE.csv", rep / E.DEC, ckpt]
    if not p.exists():
        return ["нет отчёта %s" % REPORT]
    h0 = [sha(x) if x.exists() else "" for x in ins]
    d = load(rep, ckpt, **kw)
    txt = p.read_text(encoding="utf-8") if p.exists() else ""
    bad = [] if txt == current(rep, ckpt, **kw) else ["отчёт ≠ пересборке из таблиц и ключей (current)"]
    bad += problems(txt, d)
    return bad + ["--check изменил входы или отчёт"] * (h0 != [sha(x) if x.exists() else "" for x in ins])


if __name__ == "__main__":
    if "--write" in sys.argv:
        (REP / REPORT).write_text(current(), encoding="utf-8")
        print("записано", REPORT)
    elif "--check" in sys.argv:
        b = check()
        print("S-AL doc --check: %s" % ("ok" if not b else "FAIL " + "; ".join(b)))
        sys.exit(1 if b else 0)
    else:
        sys.exit("укажите --write или --check")
