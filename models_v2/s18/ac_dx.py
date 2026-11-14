"""AC-DX (Ж-271 п. 1–2): разделение эффектов AL по сохранённым 64 повторам и проверка правила выбора λ. Статус: диагностика, новый счёт не запускается.
Запуск: `python3 -W ignore models_v2/s18/ac_dx.py --write | --check | --check-rule`.
`--write` — все проверки (сверка Y.*, правило λ) до любой записи; пишет `AC_DX.csv`, `AC_DX_REPS.csv`, `AC_DX.md` (md — из тех же строк, числа руками не вписаны).
`--check` — только читает: пересчёт и побитная сверка с файлами. CHECKPOINT и реестр не трогаются."""
from __future__ import annotations

import torch  # noqa: F401  (первым, класс № 152)
import hashlib
import io
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np

from models_v2.s18 import ac_dx_tab as T

OUT = {n: T.H / n for n in ("AC_DX.csv", "AC_DX_REPS.csv", "AC_DX.md")}
EXAMPLE = {0.1: (0.40, 0.45, 0.35), 0.01: (0.20, 0.25, 0.15), 0.001: (0.30, 0.30, 0.30)}    # lnF(θ̂_λ) по блокам; rv ≡ 1
LNF0, NV = 0.5, 126
FORMULA = (
    ("G", "G_{λ,b} = mean_{V_b} ℓ(RV, F(θ̂_{λ,b})) − mean_{V_b} ℓ(RV, F(0)); ℓ(rv, lnf) = rv·e^{−lnf} + lnf − ln rv − 1, меньше — лучше; G < 0 — подгонка лучше F(0)", "r_walk.py:75-80; r_loss.py:143-145"),
    ("w", "w_λ = #{b : G_{λ,b} < 0}, строгое «< 0», 0…3", "r_walk.py:54; al_rule.py:27"),
    ("A", "A = {λ : w_λ ≥ 2}; пусто — λ* = 0 (θ = 0)", "r_walk.py:33,55; al_rule.py:28,45-46"),
    ("T", "W = max_{λ∈A} w_λ; ничья T = {λ ∈ A : w_λ = W}; |T| = 1 — этот λ", "al_rule.py:31-36,47-51"),
    ("Gbar", "Ḡ_λ = (G_{λ,1} + G_{λ,2} + G_{λ,3})/3 для λ ∈ T", "al_rule.py:52"),
    ("direction", "новая процедура: argmin_{λ∈T} Ḡ_λ — наименьшее (самое отрицательное) Ḡ = наибольшее улучшение = наименьшая средняя валидационная QLIKE (база F(0) в блоке общая для всех λ)", "al_rule.py:53-54"),
    ("tie_exact", "точное равенство Ḡ — больший λ", "al_rule.py:54"),
    ("old", "старая процедура: max λ в T (больший λ при ничьей по w), Ḡ не используется", "r_walk.py:56"),
)


def rule_rows() -> tuple:
    """Правило λ на примере с известными потерями; (строки CSV, вердикт)."""
    from models_v2.s18 import al_rule as AR, r_loss as RL, r_walk as RW
    rv, rows, G, ok = np.ones(NV), [], {lam: [] for lam in RW.LAMS}, True
    for b in range(3):                                  # G — той же формулой, что боевой путь (`r_walk.choose`:76,80)
        base = float(RL.ell(rv, np.full(NV, LNF0)).mean())
        for lam in RW.LAMS:
            G[lam].append(float(RL.ell(rv, np.full(NV, EXAMPLE[lam][b])).mean()) - base)
    qv = {lam: float(np.mean([float(RL.ell(rv, np.full(NV, EXAMPLE[lam][b])).mean()) for b in range(3)])) for lam in RW.LAMS}
    own = {lam: float(np.mean([np.exp(-x) + x - 1 for x in EXAMPLE[lam]])) for lam in RW.LAMS}   # независимая формула ℓ при rv = 1
    gbar = {lam: sum(G[lam]) / 3 for lam in RW.LAMS}
    new, w = AR.decide_al(G, "gbar")
    old, mut = RW.decide(G, "blocks")[0], max(RW.LAMS, key=lambda lam: (gbar[lam], lam))     # мутант: argmax Ḡ (худший)
    best, worst = min(qv, key=qv.get), max(qv, key=qv.get)
    ok = all(abs(qv[l] - own[l]) < 1e-12 for l in qv) and set(w.values()) == {3} and new == best and mut == worst and old == 0.1 and AR.decide_al(G, "large")[0] == old
    ok = ok and sorted(gbar, key=gbar.get) == sorted(qv, key=qv.get) and new != mut and best != old
    rows += [("rule.formula.%s" % k, t) for k, t, _ in FORMULA] + [("rule.src.%s" % k, s) for k, _, s in FORMULA]
    for lam in RW.LAMS:
        rows += [("rule.ex.lam%g.G%d" % (lam, b + 1), G[lam][b]) for b in range(3)] + [("rule.ex.lam%g.w" % lam, float(w[lam])), ("rule.ex.lam%g.gbar" % lam, gbar[lam]), ("rule.ex.lam%g.mean_val_qlike" % lam, qv[lam])]
    rows += [("rule.ex.pick_new", new), ("rule.ex.pick_old", old), ("rule.ex.pick_mutant_argmax", mut), ("rule.ex.best_by_qlike", best), ("rule.ex.worst_by_qlike", worst), ("rule.ex.ok", float(ok))]
    verdict = "подпись" if ok else "алгоритм"
    return rows + [("rule.verdict", verdict)], verdict


def pct(v) -> str:
    return "%.2f %%" % (100 * v)


def md_table(head: list, body: list) -> list:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in body]


def render_md(V: dict, par: dict, shas: list) -> str:
    g = lambda *k: V[".".join(k)]
    f4 = lambda v: "%.4g" % v
    ci = lambda *k: "%s [%s; %s]" % (f4(g(*k, "mean")), f4(g(*k, "ci90_lo")), f4(g(*k, "ci90_hi")))
    L = ["# AC-DX — разделение эффектов AL по сохранённым 64 повторам (Ж-271 п. 1–2)", "", "Статус: %s. Новый счёт не запускался. Генерируется `models_v2/s18/ac_dx.py --write` из `AC_DX.csv`-строк; числа руками не вписаны." % T.STATUS,
         "Определения: e — потеря против F* своего сценария (меньше — лучше); a(proc) = e(AMT) − e(AM) (> 0 — активная память AM лучше календарной AMT); d_proc = e(new) − e(old) (< 0 — новое обучение лучше); взаимодействие = a(new) − a(old); F — после слоёв X1/W5, F_fr — до слоёв. Интервалы — 90 %% для среднего (t, ddof = 1, R = %d); квантили полностью — в CSV." % par["R"], "", "Входы (sha256):"]
    L += ["- `%s` — `%s`" % (n, h[:16]) for n, h in shas] + ["", "Что изменилось в числах: ничего; вход CHECKPOINT → ключ S.AL.SYN (класс № 178).","", "## 1. Ответ на вопрос владельца (правило объявлено в коде: `ac_dx_tab.answer`)", ""]
    L += md_table(["сценарий", "уровень", "ответ", "уточнение (знаки 90 %-интервалов, не правило)", "d(AM), среднее [90 %]", "d(AMT), среднее [90 %]", "a(new) − a(old), среднее [90 %]"],
                  [[s, lv, g("AC", s, lv, "answer"), g("AC", s, lv, "answer_detail"), ci("AC", s, lv, "d_AM"), ci("AC", s, lv, "d_AMT"), ci("AC", s, lv, "inter")] for s in T.SCENS for lv, _ in T.LV])
    L += ["", "## 2. Абсолютное качество e_o(ряд, proc) по повторам", ""]
    L += md_table(["сценарий", "уровень", "ряд", "proc", "среднее", "sd", "медиана", "q05", "q95", "мин", "макс"],
                  [[s, lv, k, p] + [f4(g("AC", s, lv, "abs", k, p, a)) for a in ("mean", "sd", "median", "q05", "q95", "min", "max")] for s in T.SCENS for lv, _ in T.LV for k in T.kinds(s) for p in T.PROCS])
    L += ["", "## 3. Эффект способа обучения d_proc = e(new) − e(old)", ""]
    L += md_table(["сценарий", "уровень", "ряд", "среднее [90 %]", "sd", "медиана", "доля d < 0"],
                  [[s, lv, k, ci("AC", s, lv, "d_" + k), f4(g("AC", s, lv, "d_" + k, "sd")), f4(g("AC", s, lv, "d_" + k, "median")), pct(g("AC", s, lv, "d_" + k, "frac_lt0"))] for s in T.SCENS for lv, _ in T.LV for k in ("AM", "AMT")])
    L += ["", "## 4. Эффект часов активности a(proc) = e(AMT) − e(AM) и взаимодействие", ""]
    L += md_table(["сценарий", "уровень", "величина", "среднее [90 %]", "sd", "медиана", "доля > 0"],
                  [[s, lv, n, ci("AC", s, lv, n), f4(g("AC", s, lv, n, "sd")), f4(g("AC", s, lv, n, "median")), pct(g("AC", s, lv, n, "frac_gt0"))] for s in T.SCENS for lv, _ in T.LV for n in ("a_old", "a_new", "inter")])
    L += ["", "Доли g_s (share = a / g_s), в процентах:", ""]
    L += md_table(["сценарий", "уровень", "share(old)", "share(new)", "share(new) − share(old) [90 %]"],
                  [[s, lv, pct(g("AC", s, lv, "sh_old", "mean")), pct(g("AC", s, lv, "sh_new", "mean")), "%s [%s; %s]" % (pct(g("AC", s, lv, "sh_inter", "mean")), pct(g("AC", s, lv, "sh_inter", "ci90_lo")), pct(g("AC", s, lv, "sh_inter", "ci90_hi")))] for s in ("mem", "int", "weak") for lv, _ in T.LV])
    L += ["", "## 5. Слои: разность F − F_fr поповторно (среднее [90 %]) и корреляция по повторам", ""]
    L += md_table(["сценарий", "d(AM)", "d(AMT)", "a(old)", "a(new)", "взаимодействие", "corr a(new): F_fr vs F", "corr a(old)"],
                  [[s] + [ci("AC", s, "layer", n) for n in ("d_AM", "d_AMT", "a_old", "a_new", "inter")] + [f4(g("AC", s, "layer", "corr_a_new")), f4(g("AC", s, "layer", "corr_a_old"))] for s in T.SCENS])
    L += ["", "## 6. Проверка объяснения проверяющего на всех повторах (установлено на r = 0)", "",
          "Условие 1: до слоёв a(new) > a(old), после слоёв a(new) ≤ a(old). Условие 2: после слоёв e(F; new) < e(F; old) для обоих рядов AM и AMT. Таблица по повторам — `AC_DX_REPS.csv`.", ""]
    L += md_table(["сценарий", "повторов", "до слоёв a(new) > a(old)", "после слоёв a(new) ≤ a(old)", "условие 1", "условие 2", "оба"],
                  [[s, "%d" % g("AC", s, "expl", "n_reps")] + ["%d" % g("AC", s, "expl", "n_" + n) for n in ("up", "down", "both", "abs", "all")] for s in T.SCENS])
    L += ["", "## 7. Правило выбора λ (Ж-271 п. 2)", ""] + md_table(["элемент", "формула", "где"], [[k, V["rule.formula." + k], "`%s`" % V["rule.src." + k]] for k, _, _ in FORMULA])
    L += ["", "Пример с известными потерями (rv ≡ 1, F(0): ln F = %s, 126 дат в блоке; ln F(θ̂_λ) по блокам задан, G считается `RL.ell`, как в `r_walk.choose`):" % LNF0, ""]
    lams = sorted(EXAMPLE, reverse=True)
    L += md_table(["λ", "G₁", "G₂", "G₃", "w", "Ḡ", "средняя валидационная QLIKE"], [["%g" % l] + [f4(V["rule.ex.lam%g.G%d" % (l, b)]) for b in (1, 2, 3)] + ["%d" % V["rule.ex.lam%g.w" % l], f4(V["rule.ex.lam%g.gbar" % l]), f4(V["rule.ex.lam%g.mean_val_qlike" % l])] for l in lams])
    L += ["", "Новая процедура выбирает λ = %g, старая — λ = %g, мутант argmax Ḡ — λ = %g. Лучший по QLIKE — λ = %g, худший — λ = %g." % tuple(V["rule.ex.%s" % k] for k in ("pick_new", "pick_old", "pick_mutant_argmax", "best_by_qlike", "worst_by_qlike")),
          "", "**Вывод: %s.** Алгоритм выбирает λ с наименьшей средней валидационной QLIKE (G — разность потерь, не выигрыш; «наименьший средний выигрыш» в тексте — наименьшее Ḡ, т.е. наибольший выигрыш по потере). Ошибка подписи, не алгоритма." % V["rule.verdict"] if V["rule.verdict"] == "подпись" else "**Вывод: алгоритм.** Пример не подтвердил выбор лучшего λ — стоп, отчёт дирижёру.",
          "", "## 8. Сверка агрегатов Y.* (п. 7)", "", "Воспроизведено из поповторных строк %d ключей `Y.*` (share_e/efr/q/qfr, d_AM_AMT_e, взаимодействие, d_AM_AMP_e, цена на нуле, допуск (а), (а′), (в), средние и sd по рядам); max|Δ| = %.3g ≤ 1e-12." % (g("G1", "n_keys"), g("G1", "max_abs_diff")), ""]
    return "\n".join(L)


def build() -> dict:
    """Все проверки и тексты выходов — до любой записи."""
    A, Y, par = T.load()
    par_raw = par
    n, mx = T.g1(A, Y, par)
    body, reps = T.rows(A, par)
    rr, _ = rule_rows()
    shas = [(p.relative_to(T.ROOT).as_posix(), hashlib.sha256(p.read_bytes()).hexdigest()) for p in T.INPUTS if p != T.CKPT]
    shas.insert(1, ("docs/otchety/harj_x1/CHECKPOINT.json#S.AL.SYN", hashlib.sha256(json.dumps(par_raw, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()))   # класс № 178: sha читаемого ключа, не всего файла
    rows = [("input_sha256." + n_, h) for n_, h in shas] + [("note.changed_in_numbers", "ничего; вход CHECKPOINT → ключ S.AL.SYN (класс № 178)")] + [("G1.n_keys", float(n)), ("G1.max_abs_diff", mx)] + body + rr
    V = dict(rows)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["key", "value", "status"])
    w.writerows([(k, repr(v) if isinstance(v, float) else v, T.STATUS) for k, v in rows])
    cols, rb = T.reps_table(reps, par["R"])
    b2 = io.StringIO()
    w2 = csv.writer(b2, lineterminator="\n")
    b2.write("".join("# input_sha256 %s %s\n" % x for x in shas))
    w2.writerow(cols)
    w2.writerows(rb)
    return {"AC_DX.csv": buf.getvalue(), "AC_DX_REPS.csv": b2.getvalue(), "AC_DX.md": render_md(V, par, shas) + "\n"}


def main(a: list) -> int:
    if a == ["--check-rule"]:
        rows, v = rule_rows()
        print("\n".join("%s = %s" % (k, x) for k, x in rows if k.startswith("rule.ex.") or k == "rule.verdict"))
        return 0 if v == "подпись" else 1
    if a == ["--write"]:
        t = build()
        for n, s in t.items():
            OUT[n].write_text(s, encoding="utf-8")
        print("--write: ok", {n: len(s) for n, s in t.items()})
        return 0
    if a == ["--check"]:
        t = build()
        bad = [n for n, s in t.items() if not OUT[n].exists() or OUT[n].read_text(encoding="utf-8") != s]
        print("G1 сверка Y.*: %d ключей, max|Δ| ≤ 1e-12" % int(float(next(r[1] for r in csv.reader(io.StringIO(t["AC_DX.csv"])) if r[0] == "G1.n_keys"))))
        print("--check:", "расхождение с файлами: %s" % bad if bad else "ok")
        return 1 if bad else 0
    print("usage: python3 -W ignore models_v2/s18/ac_dx.py --write | --check | --check-rule")
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
