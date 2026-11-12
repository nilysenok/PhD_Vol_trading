"""S-B10-EVAL-2: разделы 10–12 отчёта `S_B10_REPORT.md` (воспроизводимость и стоимость; ограничения этого эксперимента; следующий шаг) — строки из таблиц, ключей CHECKPOINT и файлов гейтов; чисел, вписанных вручную, нет.
Публичное API: `repro_lines(root, cp)`, `limits_lines(t, d, c, sb, null)`, `next_lines(dec)`."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from models_v2.s18 import b10_eval_cfg as EC
from models_v2.s18 import b10_eval_par as PAR
from models_v2.s18.b10_doc_s1 import PARAM_NOTE
from models_v2.s18.b10_doc_s2 import null_check
from models_v2.s18.z_doc_fmt import pick, sgn, tm

NEXT = {"1": "Предложение заменить кандидата S-RCK идёт владельцу (класс A); до его решения S-RCK остаётся кандидатом.",
        "2": "S-RCK остаётся кандидатом-контролем; S-B10 — сравнительная версия. Следующий шаг по линии определяет владелец (класс A).",
        "3": "S-RCK остаётся кандидатом; защита к W5-G не пройдена. Следующий шаг по линии определяет владелец (класс A).",
        "4": "S-RCK остаётся кандидатом-контролем; совместное обучение численно не превзошло S-RCK либо S-B10P (см. B10-DEC). Следующий шаг определяет владелец (класс A).",
        "5": "S-RCK остаётся кандидатом-контролем; совместное обучение не улучшило ни один однокомпонентный ряд. Следующий шаг определяет владелец (класс A)."}


def _h(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def repro_lines(root, cp: dict) -> list:
    rep, B10 = root / "docs/otchety/harj_struct", root / "data/regen/harj_struct/B10"
    r, e = cp["S.B10.registered"], cp["S.B10.eval"]
    lines = (rep / "GATES_B10_IMPL3.md").read_text(encoding="utf-8").splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith("## G-time"))
    cost = [l for l in lines[i + 1:] if l.startswith("- ")][: 20]
    files = ", ".join("%s %s" % (n, tm((B10 / n).stat().st_mtime)) for n in ("b10c.parquet", "b10p.parquet", "b10s.parquet", "b10.parquet", "b10f.parquet", "restarts.parquet"))
    sh = ", ".join("%s %s" % (p.name, _h(p)) for p in sorted(rep.glob("S_B10_*.csv")) if p.name in ("S_B10_DECOMP.csv", "S_B10_COMP.csv", "S_B10_STAB.csv"))
    code = ", ".join("%s %s" % (p.name, _h(p)) for p in sorted((root / "models_v2/s18").glob("b10_comp*.py")))
    return ["- Регистрация S-B10, S-B10P, S-B10F, S-B10C, S-B10S: %s (N = %d, N_wide = %d); файлы рядов: %s; ключ `S.B10.eval`: %s (до таблиц с p)." % (r["registered_at"], r["n"], r["n_wide"], files, e["written_at"]),
            "- Sha256 (первые 16 знаков) таблиц EVAL-2: %s; код EVAL-2: %s." % (sh, code),
            "- Время проходов (из `GATES_B10_IMPL3.md`, раздел G-time, дословно):"] + ["  " + l for l in cost] + ["- Отчёт собирается только из таблиц `S_B10_*.csv`, ключей CHECKPOINT и файлов гейтов (`b10_doc`); `--check` пересобирает и сравнивает, sha256 выходов до и после.", ""]


def b_at_bound(root) -> tuple:
    """S-B10F: число активных месяцев переоценки с b на границе ±3 (b₀, b₁) и всего месяцев — из `B10/b10f.parquet` (S_B10_VERIFY, дефект 4)."""
    df = pd.read_parquet(root / "data/regen/harj_struct/B10/b10f.parquet")
    m = df[df["active"]].groupby("refit_B", sort=True).first()
    return tuple(int((np.abs(np.abs(m[c].to_numpy(float)) - PAR.B_BOUND) < PAR.EPS).sum()) for c in ("b_0", "b_1")) + (len(m),)


def limits_lines(t: dict, d: pd.DataFrame, c: pd.DataFrame, sb: pd.DataFrame, null: pd.DataFrame, g4: str, root=None) -> list:
    st, pw, cn = t["stats"], t["power"], t["conc"]
    m = st[st["kind"] == "main"].iloc[0]
    p = pick(pw, series="S-B10", base="S-B10P", window="D_M")
    sm = lambda it, ser="S-B10": float(sb[(sb["series"] == ser) & (sb["section"] == "summary") & (sb["item"] == it)]["value"].iloc[0])
    dq = lambda it, sec: float(d[(d["series"] == "S-B10") & (d["ref"] == "W5-G") & (d["item"] == it)]["value"].iloc[0])
    nc = null_check(d, null)[0]
    na = lambda ser: int(d[(d["series"] == ser) & (d["ref"] == "W5-G") & (d["item"] == "R_c")]["n"].iloc[0])
    tr = cn[(cn["series"] == "S-B10") & (cn["base"] == "S-RCK") & (cn["item"] == "trim")]["value"].iloc[0]
    return ["1. **M.G4 красный (раздел 1).** %s. Числа гейта — в разделе 1 (EVIDENCE). Значения b, θ не читаются как оценки конкретных величин; опора — только контрасты рядов." % PARAM_NOTE,
            "2. **Статус результата:** исследовательский, на раскрытой истории (D_M t⁺ %s…%s, n = %d), не OOS; гипотеза выбрана после просмотра S-R, S-L, S-Z, S-RCD — история раскрыта, это не независимая проверка." % (EC.FIRST, EC.LAST, EC.N_D),
            "3. **Мощность.** Для наблюдаемого эффекта S-B10 против S-B10P (σ_LR %.5f, эффект %s %%) n для мощности 0,8 при одностороннем α = 0,05 — %.0f дат при n = %d; различия такого порядка статистически не отделяются. Недостаточная мощность не означает, что улучшение невозможно." % (
                p["sigma_lr"], sgn(p["effect_pct"]), p["n_p08"], p["n"]),
            "4. **Шум процедуры.** На синтетике без сигнала Δ_null (S-B10) лежит в [%s; %s] по модулю (5 %% и 95 %%, %s шумов); реальный контраст S-B10 к W5-G на активных датах: %s %% — правило «%s»; R_c: %s (правило «%s»). Вывод справочный." % (nc["квантиль 5 % модуля Δ_null"], nc["квантиль 95 % модуля Δ_null"], int(null["seed"].nunique()), nc["реальный Δ к W5-G (активные даты), %"], nc["правило Δ"], nc["R_c реальный"], nc["правило R_c"]),
            "5. **Состояние доверия заморожено внутри месяца обучения** (приближение первого порядка, разд. 3.1 спецификации); реакция состояния на выпущенные C видна в разложении: Σ Pr = %+.4g, Σ Pb = %+.4g (ln F, активные даты)." % (dq("sum_Pr", "sum"), dq("sum_Pb", "sum")),
            "6. **Включения.** S-B10F включается с 2018-07-02 (%d активных дат), остальные ряды — с %s (%d дат); разница включений входит в эффект R (общее активное окно показано в разделе 5)." % (na("S-B10F"), EC.ACTIVE_FROM, na("S-B10")),
            "7. **Масштаб штрафа ω** уравнивает действие b и θ на ln F, но не кривизну потери; доля активных месяцев с b̂ ≠ 0 — %.3f, с θ̂ ≠ 0 — %.3f (описательно; %s)." % (sm("share_b_nonzero"), sm("share_theta_nonzero"), PARAM_NOTE),
            "8. **Перезапуски.** Пять стартов и повтор 5…9 (доля месяцев с расхождением почти-минимумов по b: %.3g; макс. число различных решений в месяце: %.0f); согласие стартов не заменяет красный M.G4 и не подтверждает идентифицируемость." % (sm("div_share"), sm("n_distinct_max")),
            "9. **Объём.** Один инструмент (SBER), горизонт h = 1, M10, один исторический период; один набор данных для подбора и сравнения; S-B10F и S-B10 различаются включением и протоколом.",
            "10. **Концентрация.** Δ_trim (K = %d) S-B10 к S-RCK: %s %%; концентрация по годам и датам — раздел 6." % (EC.KTRIM, sgn(tr)),
            "11. **Меры разложения** (ρ_PK, R_c, I_Q) описывают вклады частей в ln F и QLIKE, а не причинность; пороги COMP объявлены до счёта и не менялись. Решение по Холму/SPA: N = %d, m = %d." % (m["n_holm"], m["m_family"]),
            "12. **Контроль S-B10F и эффект R.** У S-B10F b лежит на границе ±%g в %d из %d активных месяцев (b₀) и в %d (b₁) — переобучение без R на коротком пуле; поэтому эффект R (S-B10 против S-B10F) частично включает вред b в контроле, а не только пользу R (числа — из `B10/b10f.parquet`)." % (
                (PAR.B_BOUND, bb[0], bb[2], bb[1]) if (bb := b_at_bound(root)) else (0, 0, 0, 0)), ""]


def next_lines(dec: pd.DataFrame) -> list:
    code = str(dec.set_index("id").loc["B10-DEC", "value"])
    return ["- Решение B10-DEC (код %s): %s" % (code, NEXT[code]), "- Отчёт — передача: красный M.G4 остаётся красным (раздел 1); решение о продолжении линии и о статусе кандидата принимает владелец (класс A).",
            "- Отсутствие значимой разницы не доказывает отсутствия эффекта; выбор по минимуму QLIKE и по победам по годам не производился."]
