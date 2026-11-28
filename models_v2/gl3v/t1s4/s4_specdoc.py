"""T1S4: `SPEC_MIN.md` — минимально достаточная HAR-J со скачками по h и сильнейшая версия отдельно; из таблиц каталога и снимка `spec_refs.json` (ссылки файл:строка)."""
from __future__ import annotations

import json

from models_v2.gl3v.kal import render
from models_v2.gl3v.t1s3 import s3_specdoc as SD3
from . import s4_spec as S

f4 = render._f

REFS = S.DOCS / "spec_refs.json"
PAIR = {(1, "Cj"): "T1S.S1", (1, "R1"): "T1S2.R1", (5, "Cjfe"): "T1-U5-K6x0"}  # версия со скачком → HAR-RV того же вида (свободный член, переобучение)
LINES = SD3.LINES | {"build4": ("models_v2/gl3v/t1s4/s4_spec.py", "def build"), "base4": ("models_v2/gl3v/t1s4/s4_spec.py", "BASE = {1")}


def find_lines() -> dict:
    out = {}
    for k, (path, pat) in LINES.items():
        text = (S.ROOT / path).read_text(encoding="utf-8").splitlines()
        out[k] = f"{path}:{next(i + 1 for i, x in enumerate(text) if pat in x)}"
    return out


def write_refs() -> None:
    """Снимок строк определений в коде: генератор в `--check` не читает код."""
    REFS.write_text(json.dumps({"lines": find_lines()}, indent=1, ensure_ascii=False), encoding="utf-8")


def equation(regs: tuple, het: str, h: int) -> str:
    a = r"\alpha_i" if het == "fe" else r"\alpha"
    return r"$$\ln(RV_{i,t+" + str(h) + r"}+\varepsilon)=" + a + "+" + "+".join(SD3.TERM[r] for r in regs) + r"+u_{i,t},\qquad \varepsilon=10^{-10}.$$"


def refit_text(k: int) -> str:
    return "раз в год" if k == 1 else f"раз в {k} года (шаги {', '.join(str(y) for y in range(2017, 2026, k))}; год теста прогнозируется моделью последнего шага ≤ года, 2026 — шагом 2025)"


def per_h(h: int, T: dict, L: dict) -> list:
    D, ex = T["dec"][f"h{h}"], T["inp"][f"exact_h{h}"]
    rec = D["recommended"]
    sp = S.build(h, tuple(c for c in rec["comps"].split("+") if c))
    n = len(sp.regs)
    fr = T["fr"][(T["fr"]["h"] == h) & (T["fr"]["cand"] == rec["cand"])]
    full = f4(float(fr["m17_full"].iloc[0])) if len(fr) else "не считался"
    ctrl = next(c for c in D["controls"] if c["cand"] == S.CONTROL_MAIN[h])
    notp = [s for s in D["steps"] if not s["passed"]]
    pair = next((c for c in D["controls"] if c["cand"] == PAIR.get((h, rec["cand"]))), None)
    out = [f"## h = {h}", "", f"### Сильнейшая версия (для сравнения с гибридом): `{S.FINAL_ID}` + КЛ1", "",
           f"Регрессоры: $RV^d_{{i,t}},RV^w_{{i,t}},RV^m_{{i,t}}$ и блок из пяти столбцов скачков (`{L['jb']}`).", equation(S.S3.FINAL_REGS, "fe", h),
           f"МНК по пулу 17 бумаг, общие наклоны, свой свободный член бумаги. Параметров 8 + 17 + 1 = **26**; признаков 8; переобучений за 2017–2025: 9. М17 dev {f4(ex['m17_dev'])}, full {f4(ex['m17_full'])} (цель {ex['goal']:.3f}).", "",
           f"### Минимальная HAR-J со скачками: `{rec['cand']}` + {rec['selected_kl'].replace('KL', 'КЛ')}", ""]
    if rec.get("exact"):
        return out + ["Ни одна версия со скачками не прошла (42): остаётся точная.", ""]
    out += [equation(sp.regs, sp.het, h), "",
            f"Признаки — окна RV кончаются днём $t$ и $\\ln J_{{i,t}}$ — столбец `jump` (`{L['jb']}`); регрессоры и маска — `{L['x_of']}`. МНК (sklearn), пул 17 бумаг, "
            + ("общий свободный член" if sp.het == "pool" else "свой свободный член бумаги") + f" (`{L['ols']}`, `{L['fit']}`, `{L['predict']}`); цель — RV дня $t+{h}$ (`{L['pairs']}`). "
            f"Прогноз $F=c_d\\exp(\\hat\\alpha+\\sum\\hat\\beta x)$, калибровка КЛ1: ${SD3.CAL}$ по парам $t^+\\le d$ (`{L['factor']}`); КЛ выбрана правилом (24) на собственном ряде (`{L['select']}`).", "",
            f"**Схема обучения.** Расширяющееся окно, режим `diss`, переобучение {refit_text(sp.k)} (`{L['anchor']}`, `{L['base_forecast']}`). Определение версии — `{L['build4']}`, база — `{L['base4']}`.", "",
            f"**Качество.** М17 dev {f4(rec['m17_simple'])} против точной {f4(ex['m17_dev'])} (потеря {rec['loss_pct']:.2f} %, граница {rec['upper90_pct']:.2f} %); М17 full {full} (цель {ex['goal']:.3f}; full — просмотр).", "",
            f"| что | сильнейшая (FINAL + КЛ1) | минимальная `{rec['cand']}` |", "|---|---|---|",
            f"| параметров | 26 | {rec['params']} ({n} наклона + {17 if sp.het == 'fe' else 1} свободный член + 1 калибровка) |", f"| признаков | 8 | {n} |",
            f"| скачков в модели | 5 столбцов | 1 столбец ($\\ln J_{{i,t}}$) |", f"| свободных членов | 17 | {17 if sp.het == 'fe' else 1} |",
            f"| переобучений 2017–2025 | 9 | {rec['refits']} |", f"| М17 dev | {f4(ex['m17_dev'])} | {f4(rec['m17_simple'])} |", "",
            "**Почему не проще.** Проверенные и не принятые по (42): " + ("; ".join(f"{s['cand']} ({S.WHAT.get(s['cand'], s['cand'])}): потеря {s['loss_pct']:.2f} %, граница {s['upper90_pct']:.2f} %" for s in notp) or "нет") + ".", "",
            f"**Роль скачка.** HAR-RV (контроль, не замена) `{ctrl['cand']}`: потеря против точной {ctrl['loss_pct']:.2f} %, граница {ctrl['upper90_pct']:.2f} %. "
            + (f"HAR-RV того же вида (тот же свободный член и переобучение) `{pair['cand']}`: М17 dev {f4(pair['m17_simple'])}; точечная разность версии со скачком против него {100 * (rec['m17_simple'] / pair['m17_simple'] - 1):.3f} % "
               "(< 0 — версия со скачком лучше). " if pair else "") + "Скачок входит в минимальную конструкцию по определению HAR-J (владелец, Ж-317 п. 2); на dev его вклад в М17 мал.", ""]
    return out


def spec_md(T: dict) -> str:
    L = json.loads(REFS.read_text(encoding="utf-8"))["lines"]
    ids = ", ".join(f"h = {h}: `T1S4.h{h}.{T['dec'][f'h{h}']['recommended']['cand']}`" for h in S.HS)
    out = ["# SPEC_MIN — простая HAR-J со скачками по h и сильнейшая версия отдельно (Р5-HJS4)", "",
           "Статус: **исследовательский результат, разработка; решение по (42) на dev, full — просмотр.** Формулы — по образцу `MAT/OPISANIYA.md`, разд. 1; числа — из `decision.json`, `inputs.json`; "
           "ссылки `файл:строка` — снимок `spec_refs.json`.", "",
           "Правило владельца (Ж-317 п. 2, толкование (101)): HAR без скачков — только контроль, не HAR-J. Идентификаторы для выпуска FIX: " + ids + "; сильнейшая — `T1-FULL-FINAL`; HAR-RV (`T1S.S1`, `T1S2.R1`, `T1U.K6x0`, `T1-U5-K6x0`) — только «контроль».", ""]
    for h in S.HS:
        out += per_h(h, T, L)
    return "\n".join(out + ["## h = 22", "", "Счёта нет. Все роли HAR-J в FIX h22 — `T1-FULL-FINAL`, то есть со скачками (проверка — `tests/test_gl3v_t1s4_roles.py`, h22).", "",
            "## Расхождения с текстом диссертации (`MAT/OPISANIYA.md`, разд. 1)", "",
            "- Окна: в диссертации (по `PROTOKOL.md:56-57`) $RV^d$ = RV дня $t-1$, окна $t-5..t-1$, $t-22..t-1$; в расчёте окна кончаются днём $t$ (К1). Конструкции построены на расчётных окнах.",
            "- Скачок: $\\ln J_{i,t}$ — логарифм ограниченного снизу $10^{-10}$ значения скачковой компоненты дня $t$ (как в блоке FINAL); дни без скачка дают $\\ln 10^{-10}$.",
            "- Калибровка КЛ1 — исправление смещения экспоненты (не в тексте диссертации); её удаление не принято (C1: потеря и граница — в `S4_DEV.md`).", ""])
