"""T1S3: `SPEC_MIN.md` — минимально достаточная конструкция HAR-J h = 1 и сильнейшая версия отдельно; из таблиц каталога и снимка `spec_refs.json` (ссылки файл:строка, числа S2)."""
from __future__ import annotations

import csv
import json

from . import s3_spec as S

REFS = S.DOCS / "spec_refs.json"
S2D = S.ROOT / "docs/otchety/gl3v/T1/S2"
LINES = {"rv_block": ("models_v2/gl3v/t1/feat.py", "def rv_block"), "rv_pos": ("models_v2/gl3v/t1/feat.py", "def rv_pos"), "lg": ("models_v2/gl3v/t1/feat.py", "def lg"),
         "jb": ("models_v2/gl3v/t1/feat.py", "JB = ["), "x_of": ("models_v2/gl3v/t1s3/s3_calc.py", "def x_of"), "base_forecast": ("models_v2/gl3v/t1s3/s3_calc.py", "def base_forecast"),
         "anchor": ("models_v2/gl3v/t1s2/s2_calc.py", "def anchor"), "ols": ("models_v2/gl3v/t1/fit.py", "def ols"), "fit": ("models_v2/gl3v/t1/fit.py", "def fit("),
         "predict": ("models_v2/gl3v/t1/fit.py", "def predict"), "factor": ("models_v2/gl3v/kal/pit.py", "def factor"), "from_sums": ("models_v2/gl3v/kal/pit.py", "def _from_sums"),
         "split": ("models_v2/gl3v/common/wf.py", "def split"), "pairs": ("models_v2/gl3v/common/data.py", "def pairs"), "build": ("models_v2/gl3v/t1s3/s3_spec.py", "def build"),
         "select": ("models_v2/gl3v/t1s2/s2_calc.py", "def select")}
CAL = r"c_d=\exp(s^2/2),\ s^2=\mathrm{Var}_{ddof=1}(e),\ e=\ln(y/F)"
TERM = {"d": r"\beta_d\ln RV^d_{i,t}", "w": r"\beta_w\ln RV^w_{i,t}", "m": r"\beta_m\ln RV^m_{i,t}", "J0": r"\gamma_0\ln J_{i,t}", "J1": r"\gamma_1\ln J^{ann}_{i,t}",
        "J2": r"\gamma_2\ln J_{i,t-1}", "J3": r"\gamma_3\ln J_{i,t-5}", "J4": r"\gamma_4\ln J_{i,t-22}"}


def find_lines() -> dict:
    out = {}
    for k, (path, pat) in LINES.items():
        text = (S.ROOT / path).read_text(encoding="utf-8").splitlines()
        out[k] = f"{path}:{next(i + 1 for i, x in enumerate(text) if pat in x)}"
    return out


def write_refs() -> None:
    """Снимок: строки определений в коде и закрытые числа S2 (время S1 и R1, М17 full R1) — генератор отчётов их в `--check` не читает из чужих каталогов."""
    tim = json.loads((S2D / "timing.json").read_text(encoding="utf-8"))
    fr =next(r for r in csv.DictReader((S2D / "s2_full_rows.csv").open(encoding="utf-8")) if r["h"] == "1" and r["cand"] == "R1")
    REFS.write_text(json.dumps({"lines": find_lines(), "s2": {"time_s1": tim["h1.current"], "time_r1": tim["h1.R1"], "m17_full_r1": float(fr["m17_full"])}}, indent=1, ensure_ascii=False), encoding="utf-8")


def equation(regs: tuple, het: str) -> str:
    a = r"\alpha_i" if het == "fe" else r"\alpha"
    return r"$$\ln(RV_{i,t+1}+\varepsilon)=" + a + "+" + "+".join(TERM[r] for r in regs) + r"+u_{i,t},\qquad \varepsilon=10^{-10}.$$"


def rec_spec(rec: dict) -> tuple:
    """(регрессоры, свободный член, шаг переобучения) рекомендованной: прежняя (S1, R1) — d, w, m, общий; новая — по составу."""
    if rec["prior"]:
        return ("d", "w", "m"), "pool", rec["refit_k"]
    sp = S.build(tuple(rec["comps"].split("+")))
    return sp.regs, sp.het, sp.k


def _removed(T: dict) -> str:
    out = []
    for s in T["dec"]["steps"]:
        if s["cand"] in ("Cj", "Dd") or s["cand"].startswith("Z."):
            continue
        out.append(f"{s['cand']} ({S.WHAT[s['cand']]}): потеря {s['loss_pct']:.2f} %, граница {s['upper90_pct']:.2f} % — " + ("принято, компонент не нужен" if s["passed"] else "не принято, компонент нужен"))
    c = T["dec"]["control"]
    out.append(f"контроль HAR-RV, весь блок скачков (K6x0 + КЛ1, не замена): потеря {c['loss_pct']:.2f} %, граница {c['upper90_pct']:.2f} %")
    return "; ".join(out)


def spec_md(T: dict) -> str:
    R, D, inp = json.loads(REFS.read_text(encoding="utf-8")), T["dec"], T["inp"]
    L, rec = R["lines"], D["recommended"]
    regs, het, k = rec_spec(rec)
    cj = next(s for s in D["steps"] if s["cand"] == "Cj")
    ex, n = inp["exact"], len(regs)
    c1 = next(s for s in inp["closed_s2"] if s["cand"] == "C1")
    m17_full = R["s2"]["m17_full_r1"] if rec["cand"] == "T1S2.R1" else (inp["s1"]["m17_full"] if rec["cand"] == "T1S.S1" else
               float(T["fr"][T["fr"]["cand"] == rec["cand"]]["m17_full"].iloc[0]))
    refit = "раз в год" if k == 1 else f"раз в {k} года (шаги {', '.join(str(y) for y in range(2017, 2026, k))}; год теста прогнозируется моделью последнего шага ≤ года, 2026 — шагом 2025)"
    feats = (f"$RV^d_{{i,t}}=RV_{{i,t}}$, $RV^w_{{i,t}}=\\frac15\\sum_{{j=0}}^{{4}}RV_{{i,t-j}}$, $RV^m_{{i,t}}=\\frac1{{22}}\\sum_{{j=0}}^{{21}}RV_{{i,t-j}}$ — окна кончаются днём $t$; "
             f"$RV\\le0$ → последнее положительное значение бумаги (`{L['rv_pos']}`, `{L['rv_block']}`); $\\ln=\\ln\\max(\\cdot,10^{{-10}})$ (`{L['lg']}`)")
    return "\n".join([
        "# SPEC_MIN — минимально достаточная конструкция HAR-J h = 1 и сильнейшая версия отдельно", "",
        "Статус: **исследовательский результат, разработка; решение по (42) на dev, full — просмотр.** Формулы — по образцу `MAT/OPISANIYA.md`, разд. 1; числа — из `decision.json`, `inputs.json`; "
        "ссылки `файл:строка` — снимок `spec_refs.json` (тест сверяет их с кодом).", "",
        "## 1. Сильнейшая версия (для сравнения с гибридом): `T1-FULL-FINAL` + КЛ1", "",
        f"Признаки: {feats}; блок скачков — пять столбцов $\\ln J_{{i,t}},\\ \\ln J^{{ann}}_{{i,t}},\\ \\ln J_{{i,t-1}},\\ \\ln J_{{i,t-5}},\\ \\ln J_{{i,t-22}}$ (`{L['jb']}`).",
        equation(S.FINAL_REGS, "fe"), f"МНК по пулу 17 бумаг, общие наклоны, свой свободный член бумаги (`{L['fit']}`); прогноз $F=c_d\\exp(\\hat\\alpha_i+\\sum\\hat\\beta x)$, калибровка КЛ1: ${CAL}$ по парам $t^+\\le d$ (`{L['factor']}`). "
        f"Параметров: 8 + 17 + 1 = **26**; признаков 8; переобучений за 2017–2025: 9. М17 dev {ex['m17_dev']:.4f}, full {ex['m17_full']:.4f} (цель {S.GOAL:.3f}).", "",
        "## 2. Минимально достаточная конструкция", "",
        f"Рекомендована по правилу карточки (разд. 4): **{rec['cand']}** + КЛ1" + (" (прежний результат S2/S; в этом листе не пересчитывалась)" if rec["prior"] else "") + ".", "",
        f"**Признаки.** {feats}. Регрессоры и маска пригодных строк — `{L['x_of']}`.", "", equation(regs, het), "",
        f"Оценка — МНК (sklearn), пул 17 бумаг, " + ("общий свободный член" if het == "pool" else "свой свободный член бумаги") + f" (`{L['ols']}`, `{L['fit']}`, `{L['predict']}`); цель — RV дня $t+1$ (пара $(t,\\,t^+)$, `{L['pairs']}`). "
        f"Прогноз $F_{{i,t+1}}=c_d\\exp(\\hat\\alpha+\\sum\\hat\\beta x)$, калибровка КЛ1: ${CAL}$, до 60 закрытых пар $c=1$ (`{L['factor']}`, `{L['from_sums']}`); КЛ выбрана правилом (24) на собственном ряде (`{L['select']}`).", "",
        f"**Схема обучения.** Расширяющееся окно, режим `diss` (обучение — пары года $<a-1$ для шага $a$, `{L['split']}`), переобучение {refit} (`{L['anchor']}`, `{L['base_forecast']}`).", "",
        f"**Качество.** М17 dev {rec['m17_simple']:.4f} против точной {ex['m17_dev']:.4f} (потеря {rec['loss_pct']:.2f} %, граница {rec['upper90_pct']:.2f} %); М17 full {m17_full:.4f} (цель {S.GOAL:.3f}; full — просмотр).", "",
        "## 3. До и после", "", "| что | сильнейшая (FINAL + КЛ1) | минимальная |", "|---|---|---|",
        f"| параметров | 26 (8 наклонов + 17 свободных членов + 1 калибровка) | {rec['params']} ({n} наклона + 1 свободный член + 1 калибровка) |",
        f"| признаков | 8 | {n} |", "| свободных членов | 17 | 1 |", f"| переобучений 2017–2025 | 9 | {len(range(2017, 2026, k))} |",
        f"| М17 dev | {ex['m17_dev']:.4f} | {rec['m17_simple']:.4f} |", "",
        "## 4. Что убрано и почему не проще / не сложнее", "", _removed(T) + ".", "",
        f"**Классическая компактная HAR-J (ABD 2007)** `Cj` — d, w, m, один скачок $\\ln J_{{i,t}}$, общий свободный член, 4 + 1 + 1 = 6 параметров: потеря {cj['loss_pct']:.2f} % против FINAL (граница {cj['upper90_pct']:.2f} %), "
        f"против S1: {cj['loss_vs_s1_pct']:.3f} % (граница {cj['upper90_vs_s1_pct']:.3f} %). **Не совпадает с S1** (S1 — без скачка). (42) для S1 против Cj: потеря {cj['s1_vs_cand']['loss_pct']:.3f} %, граница {cj['s1_vs_cand']['upper90_pct']:.3f} % — "
        + ("S1 допустима вместо Cj: скачок сверх S1 не нужен." if cj["s1_vs_cand"]["passed"] else "S1 вместо Cj не допустима: скачок нужен."), "",
        "## 5. Расхождения с текстом диссертации (`MAT/OPISANIYA.md`, разд. 1)", "",
        "- Окна: в диссертации (по `PROTOKOL.md:56-57`) $RV^d$ = RV дня $t-1$, окна $t-5..t-1$, $t-22..t-1$; в расчёте окна кончаются днём $t$ (К1). Минимальная конструкция построена на расчётных окнах.",
        "- Свободный член: в диссертации общая константа; в сильнейшей версии — 17 свободных членов бумаг (К5a); минимальная конструкция **возвращается к общей константе**, как в тексте.",
        "- Блок скачков: в тексте нет пяти логарифмов скачков в таком виде; в минимальной конструкции скачков нет вообще. Классическая HAR-J с одним скачком (ABD 2007) — `Cj`, контроль.",
        f"- Калибровка КЛ1 — методологическое исправление смещения экспоненты (не в тексте диссертации): сохраняется, её удаление не принято (S2, C1: потеря {c1['loss_pct']:.2f} %, граница {c1['upper90_pct']:.2f} %).", ""])
