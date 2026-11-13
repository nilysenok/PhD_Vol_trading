"""S-AM-DOC (Ж-268; `S_AM_SPEC.md` разд. 6.5, 10; гейт O.G1): отчёт `S_AM_REPORT.md` пилота К2 для исхода AM-DEC-0 (допуск AM-SYN не пройден, реальных прогнозов нет).
Собирается ТОЛЬКО из `S_AM_SYN.csv`, `S_AM_DEC.csv`, ключей CHECKPOINT (`S.AM.SYN`, `S.AM.registered`, `S.AM.eval`), реестра `ALL_TRIALS.csv`, цитат `AM_AUDIT.md` (разд. 3.2, 3.3) и `S_AM_SYN_VERIFY.md`, sha `rck.parquet`.
Ни одно число не вписано вручную (константы — только тексты отступлений). Для исходов, кроме AM-DEC-0, отчёт отказывает: их текст — другой лист.
Публичное API: `load`, `build(d)`, `current()`, `problems(txt, d)`, `check() -> list` (только чтение). Запуск: `python3 -W ignore -m models_v2.s18.am_doc [--write | --check]`."""
from __future__ import annotations

import torch  # noqa: F401  (первым: конфликт OpenMP, класс № 152)
import hashlib
import json
import math
import re
import sys

import pandas as pd

from models_v2.s18 import am_eval as E
from models_v2.s18 import am_eval_gd as GD
from models_v2.s18 import am_reg as R
from models_v2.s18 import am_run as AR

REP, CKPT, REPORT = E.C.REP, E.C.CKPT, E.REPORT
RCK, RCK_SHA16 = AR.RCK, AR.RCK_SHA16
TH, TRUTH = ("gam_c", "gam_p", "th_c0", "th_p0", "th_c1", "th_p1"), (1, 1, 0, 0, 0, 0)
BANNED = ("лучше", "подтвержд", "улучшил", "эквивалент")
NEG = re.compile(r"не |запрещ|«восстановлен|нельзя")
PCT_Q = 0.5 / 100                                                  # порог выбора k: доля Q_or (разд. 5)
HEADS = ("Результат К2: допуск AM-SYN", "Диагностика (не допуск)", "Независимая проверка допуска", "Что не делалось и почему", "Данные оборота", "Реестр и N", "Отступления и находки по ходу (журнал Ж-268)", "Требует решения владельца (класс A)")
DEVS = ("M.G1 → M.G1b: допуск 1e-6 на подгонку при q ≡ 0 недостижим при gtol 1e-5 протокола R; старты по спецификации, EXPECT заменён гейтом M.G1b (исходный M.G1 остаётся красным), решение дирижёра класса B.",
        "Критерий «усечения» окна 22 — по аудиту (первая строка сегмента 2022 входит с весом > 0), строгий критерий давал на одну дату меньше.",
        "Знак Qo (`oracle_dq_pct`) в `am_syn.py` был перевёрнут; исправлено 19:17, изменились только четыре строки `oracle_dq_pct`, допуск не затронут.",
        "Запуски исполнителей с `2>&1` (запрещено правилами листа); независимая проверка — через `python3 -` со stdin.",
        "Находка 1 независимой проверки (S-AM получает признаки AMT) закрыта тестом тестировщика `tests/test_s18_am_walk_feat.py` (7 тестов: признаки `am_walk.ctx(kind).D` = `feat_<kind>.parquet` для AM, AMT, AMX, AMP; мутация ловится).",
        "Файлы модулей AM длиннее 200 строк — раскрыто в листах; k = 0 по правилу разд. 5 буквально, хотя спецификация не предполагала g_s(0) > 0.")


def num(x, f="%.4g") -> str:
    return (f % x).replace(".", ",")


def sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(rep=REP, ckpt=CKPT, trials=R.TRIALS, rck=RCK) -> dict:
    s, dec = pd.read_csv(rep / "S_AM_SYN.csv"), pd.read_csv(rep / "S_AM_DEC.csv", comment="#")
    tr = R._read(trials)
    return dict(y=dict(zip(s["key"], s["value"].astype(float))), dec=dec.set_index("id"), cp=json.loads(ckpt.read_text(encoding="utf-8")), rep=rep,
                tr=tr[tr["id"].isin(R.IDS)].reset_index(drop=True), rck=sha(rck), prior_txt=(rep / "S_AM_SYN_VERIFY.md").read_text(encoding="utf-8"), audit=(rep / "AM_AUDIT.md").read_text(encoding="utf-8"))


def tab(head, rows) -> list:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]


def ok(b) -> str:
    return "пройден" if b else "не пройден"


def sec_syn(d: dict) -> list:
    y, s = d["y"], d["cp"][R.SYN]
    q, a, v = s["Q_or"], s["a_vals"], s["v_vals"]
    g = sorted(s["g_s"].items(), key=lambda kv: float(kv[0]))
    L = ["Q_or (оракул, ℓ(Z, 1)) = %s (%s). g_s по сетке k:" % (num(q, "%.4f"), num(q, "%.8f")), ""]
    L += tab(("k", "g_s", "g_s (полностью)"), [(num(float(k), "%g"), num(x, "%.4f"), num(x, "%.8f")) for k, x in g])
    L += ["Выбранный **k = %s** (k_real = %s; на границе сетки: %s). Правило разд. 5 буквально — наименьший k сетки с g_s ≥ 0,5 %% Q_or = %s. g_s(0) = %s > 0: при γ = 1 признаки AM и AMT различаются уже при k = 0 (спецификация этого не предполагала, правило не менялось)." % (
        num(s["k"], "%g"), num(s["k_real"], "%g"), "да" if s["k_bound"] else "нет", num(PCT_Q * q, "%.6f"), num(s["g_s"]["0"], "%.6f")), ""]
    L += ["Q четырёх рядов, среднее и с. о. по %d повторам (обычная QLIKE синтетики; сценарии «память» и «нулевой»):" % s["reps"], ""]
    L += tab(("ряд", "«память» Q", "с. о.", "«нулевой» Q", "с. о."), [(r, num(s["means"]["mem"][r][0], "%.5f"), num(s["means"]["mem"][r][1], "%.5f"), num(s["means"]["null"][r][0], "%.5f"), num(s["means"]["null"][r][1], "%.5f")) for r in ("AM", "AMT", "AMX", "AMP")])
    L += ["share_s (порог %s): S-AM %s, S-AMX %s, S-AMP %s." % (num(s["share_min"], "%g"), num(y["S.mem.AM.share_s"], "%.4f"), num(y["S.mem.AMX.share_s"], "%.4f"), num(y["S.mem.AMP.share_s"], "%.4f")), ""]
    L += ["«Память»: Δ(AM−AMT) = %s %%, Δ(AM−AMP) = %s %% (минус — потеря ниже), с. о. Δ(AM−AMT) по повторам %s %%." % (num(a["d_amt"], "%+.3f"), num(a["d_amp"], "%+.3f"), num(y["S.mem.AM_vs_AMT.dq_sd_rep"], "%.3f")), ""]
    L += ["«Нулевой» (порог %s %%): Δ(AM−AMT) = %s %%, Δ(AMP−AMT) = %s %%, Δ(AMX−AMT) = %s %%." % (num(s["null_min_pct"], "%g"), num(v["d_am"], "%+.3f"), num(v["d_amp"], "%+.3f"), num(v["d_amx"], "%+.3f")), ""]
    return L + ["Статусы: (а) **%s**, (в) **%s**, `admitted` = %s (`S.AM.SYN`, записан %s)." % (ok(s["a"]), ok(s["v"]), s["admitted"], s["written_at"])]


def sec_diag(d: dict) -> list:
    y, s = d["y"], d["cp"][R.SYN]
    L = ["«Уровень» (б), Δ к S-AMT: S-AM %s %%, S-AMX %s %%, S-AMP %s %% (Δ(AM−AMT) = %s %%)." % (num(y["S.level.AM.dq_pct"], "%+.3f"), num(y["S.level.AMX.dq_pct"], "%+.3f"), num(y["S.level.AMP.dq_pct"], "%+.3f"), num(y["S.level.AM.dq_pct"], "%+.3f")), ""]
    L += ["oracle_dq_pct (после исправления знака 19:17): «память» %s %%, «уровень» %s %%, «нулевой» %s %%." % tuple(num(y["S.%s.oracle_dq_pct" % k], "%.3f") for k in ("mem", "level", "null")), ""]
    L += ["Параметры (д), средние по повторам θ последнего месяца против истины θ* = (γ_c, γ_p, θ_c0, θ_p0, θ_c1, θ_p1) = (1, 1, 0, 0, 0, 0). Диагностика, не допуск; оценки **не называются найденными** (разд. 5 (д)): γ̂ далеко от 1 при сигнале.", ""]
    L += tab(("параметр", "истина", "S-AM «память»", "S-AMX «память»", "S-AM «нулевой»", "S-AMX «нулевой»"), [(p, t, *(num(y["S.%s.%s.theta_last.%s" % (sc, n, p)], "%+.4f") for sc, n in (("mem", "AM"), ("mem", "AMX"), ("null", "AM"), ("null", "AMX")))) for p, t in zip(TH, TRUTH)])
    g = {(sc, p): y["S.%s.AM.theta_last.%s" % (sc, p)] for sc in ("mem", "null") for p in TH[:2]}
    rel = "не выше" if all(g[("mem", p)] <= g[("null", p)] for p in TH[:2]) else "выше"
    return L + ["Средние γ̂ S-AM: γ̂_c %s при сигнале («память») и %s без сигнала («нулевой»); γ̂_p %s и %s. Оценка γ при сигнале %s, чем без него." % (
        num(g[("mem", "gam_c")], "%.4f"), num(g[("null", "gam_c")], "%.4f"), num(g[("mem", "gam_p")], "%.4f"), num(g[("null", "gam_p")], "%.4f"), rel)]


def sec_verify(d: dict) -> list:
    lines = d["prior_txt"].splitlines()
    verdict = [x for x in lines if x.startswith("**Вердикт")]
    i = lines.index("## Находки")
    finds = [x for x in lines[i + 1:] if x[:2] in ("1.", "2.", "3.", "4.")]
    s = d["cp"][R.SYN]
    se = d["y"]["S.mem.AM_vs_AMT.dq_sd_rep"] / math.sqrt(s["reps"])
    return ["Файл `S_AM_SYN_VERIFY.md` (проверяющий, пересчёт своим кодом побитно). " + (verdict[0] if verdict else "")] + ["", "Находки (цитата файла):"] + ["- " + x for x in finds] + ["", "Пересчёт к (2): с. о. Δ(AM−AMT) %s %%, SE = с. о. / √%d = %s %% — (а) статистически неотличим от порога; низкая мощность R на этой синтетике — не дефект кода." % (num(d["y"]["S.mem.AM_vs_AMT.dq_sd_rep"], "%.3f"), s["reps"], num(se, "%.2f")), ""]


def sec_not(d: dict) -> list:
    return ["Не считались: реальная QLIKE на %d общих датах D_M, сравнения с S-RCK, S-RCD, X1, W5-G, K1–K3, годы, интервалы, вклад крайних дат, величина изменения прогнозов (разд. 6 спецификации). По правилу разд. 5 и 9 при непройденном допуске прогон отказан (`am_run` отказывает при `admitted` = False; прогнозных parquet в `data/regen/harj_struct/AM` нет)." % E.C.N_D,
            "Реальная RV t⁺ окна D_M не использовалась. Оговорка: синтетический `am_walk.ctx` загружает столбец rv окна M и сразу заменяет его на Y; `--check-iso` (NaN вместо rv) — выходы побитно те же, влияния нет.", ""]


def sec_data(d: dict) -> list:
    a = d["audit"]
    i, j, k = a.index("### 3.2"), a.index("### 3.3"), a.index("---", a.index("### 3.3"))
    blk = a[i:j].splitlines()
    shift = [x for x in blk if x.startswith("**Проверка сдвига")]
    rows = [x for x in blk if x.startswith("|")]
    rule = [x for x in a[j:k].splitlines() if x.startswith("- ")]
    return ["Цитата `AM_AUDIT.md` разд. 3.2–3.3 (аудит 18:07, до D_M; правило обработки R1–R9 — разд. 3.1): единицы, пропуски, длительность сессий, r₀, обрезка a, даты усечения 2022, проверка сдвига.", ""] + shift + [""] + rows + [""] + rule + [""]


def sec_reg(d: dict) -> list:
    k, t = d["cp"][R.KEY], d["tr"]
    L = tab(("id", "статус", "registered_at"), [(r["id"], r["status"], r["registered_at"]) for _, r in t.iterrows()])
    return L + ["Ключ `S.AM.registered`: rows = %d, registered_at %s, N = %d (до регистрации %d), N_wide = %d (до %d) — N не вырос; `syn` = %s." % (k["rows"], k["registered_at"], k["n"], k["n_base"], k["n_wide"], k["n_wide_base"], k["syn"]),
            "S-RCK неизменен: sha256 `rck.parquet` = %s… (до: %s…); sha реестра до регистрации (`prior_sha256`) %s…." % (d["rck"][:16], RCK_SHA16, k["prior_sha256"][:16]), ""]


def build(d: dict) -> str:
    dec, s = d["dec"], d["cp"][R.SYN]
    if dec.loc["AM-DEC", "value"] != "AM-DEC-0":
        raise SystemExit("am_doc: отчёт только для AM-DEC-0, получено %s" % dec.loc["AM-DEC", "value"])
    L = [E.MARK, "помогла ли именно скорость памяти, а не дополнительная калибровка: %s — %s: на реальных данных не проверялась, синтетический допуск (а) не пройден (share_s = %s < %s)" % (
        dec.loc["ответ Ж-268", "value"], dec.loc["AM-DEC", "value"], num(s["a_vals"]["share"], "%.4f"), num(s["share_min"], "%g")), ""]
    L += ["Выведено из таблиц `S_AM_SYN.csv`, `S_AM_DEC.csv` и ключей CHECKPOINT (`am_doc`). Решение: %s. DEVELOPMENT / HISTORICAL WALK-FORWARD." % dec.loc["AM-DEC", "text"], ""]
    for i, f in enumerate((sec_syn, sec_diag, sec_verify, sec_not, sec_data, sec_reg)):
        L += ["## %d. %s" % (i + 1, HEADS[i]), *f(d), ""]
    L += ["## 7. " + HEADS[6]] + ["- " + x for x in DEVS] + ["", "## 8. " + HEADS[7], "К2 по предрегистрации закрыт кодом AM-DEC-0; дальнейшее — решение владельца.", ""]
    return "\n".join(L)


def current(rep=REP, ckpt=CKPT, **kw) -> str:
    return build(load(rep, ckpt, **kw))


def problems(txt: str, d: dict) -> list:
    y, cp, dec = d["y"], d["cp"], d["dec"]
    s, ev, rg = cp[R.SYN], cp[E.KEY], cp[R.KEY]
    lines = txt.split("\n")
    bad = ["первая строка не пометка разд. 6.5"] * (lines[0] != E.MARK)
    bad += ["вторая строка не ответ Ж-268 «нет — AM-DEC-0»"] * (not lines[1].startswith("помогла ли именно скорость памяти, а не дополнительная калибровка: нет — AM-DEC-0:"))
    ref = GD.dec0(s).set_index("id")
    for i in ref.index:
        bad += ["строка %s таблицы DEC ≠ коду dec0 по ключу S.AM.SYN (№ 182 б)" % i] * (tuple(dec.loc[i, ["value", "text"]]) != tuple(ref.loc[i, ["value", "text"]]))
    bad += ["ответ «да» не при AM-DEC-1"] * (dec.loc["ответ Ж-268", "value"] == "да" or ev["answer"] == "да")
    bad += ["decision ключа S.AM.eval ≠ таблице DEC"] * (ev["decision"] != dec.loc["AM-DEC", "value"])
    bad += ["admitted ≠ (a и v) или не False при AM-DEC-0"] * (s["admitted"] != (s["a"] and s["v"]) or s["admitted"])
    bad += ["(а) пройден при share_s < порога"] * (s["a_vals"]["share"] < s["share_min"] and s["a"])
    ks = [float(k) for k, x in s["g_s"].items() if x >= PCT_Q * s["Q_or"]]
    bad += ["k ≠ правилу разд. 5 по g_s"] * (not ks or min(ks) != s["k_real"])
    bad += ["a_vals ≠ таблице допуска"] * any(abs(a - y[k]) > 1e-12 for a, k in ((s["a_vals"]["share"], "S.mem.AM.share_s"), (s["a_vals"]["d_amt"], "S.mem.AM.dq_pct"), (s["a_vals"]["d_amp"], "S.mem.AM_vs_AMP.dq_pct"), (s["v_vals"]["d_am"], "S.null.AM.dq_pct")))
    bad += ["sha S_AM_SYN.csv ≠ ключам"] * (sha(d["rep"] / "S_AM_SYN.csv") != s["csv_sha256"] or s["csv_sha256"] != ev["syn_csv_sha256"])
    bad += ["sha S_AM_DEC.csv ≠ ключу S.AM.eval"] * (sha(d["rep"] / "S_AM_DEC.csv") != ev["outputs"]["S_AM_DEC.csv"])
    bad += ["реестр: не 4 строки «не запускалось» или N вырос"] * (len(d["tr"]) != 4 or not d["tr"]["status"].str.startswith("не запускалось").all() or rg["n"] != rg["n_base"] or rg["n_wide"] != rg["n_wide_base"] or rg["syn"])
    bad += ["registered_at реестра ≠ ключу"] * (set(d["tr"]["registered_at"]) != {rg["registered_at"]})
    bad += ["sha rck.parquet ≠ неизменному"] * (not d["rck"].startswith(RCK_SHA16))
    low = txt.split("\n", 1)[1].lower()                            # первая строка — пометка разд. 6.5 («подтверждение» в ней — её текст)
    bad += ["запрещённое слово «%s»" % w for w in BANNED if w in low]
    bad += ["«восстановлен» без отрицания: %s" % x[:60] for x in low.split("\n") if "восстановлен" in x and not NEG.search(x)]
    bad += ["нет «(а) **%s**» или «(в) **%s**» по ключу S.AM.SYN" % (ok(s["a"]), ok(s["v"]))] * (not all(m in txt for m in ("(а) **%s**" % ok(s["a"]), "(в) **%s**" % ok(s["v"]))))
    pos = [txt.find("## %d. %s" % (i + 1, h)) for i, h in enumerate(HEADS)]
    bad += ["разделы 1–8 отсутствуют или не по порядку"] * (min(pos) < 0 or pos != sorted(pos))
    return bad + ["отчёт ≠ пересборке из таблиц и ключей"] * (txt != build(d))


def check(rep=REP, ckpt=CKPT, **kw) -> list:
    p = rep / REPORT
    ins = [p, rep / "S_AM_SYN.csv", rep / "S_AM_DEC.csv", ckpt]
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
        print("S-AM doc --check: %s" % ("ok" if not b else "FAIL " + "; ".join(b)))
        sys.exit(1 if b else 0)
    else:
        sys.exit("укажите --write или --check")
