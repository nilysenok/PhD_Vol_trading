"""Сборка результата листа (кадр, ряды, таблицы, проверки) и текст H22A_DEV.md. Файлов не пишет: запись и сверка — в `outputs`."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from models_v2.gl3v.lgbm_h22a import load, nest, stages, tables

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DIAG_S3 = 4.91  # +4,91 % — diag/D2_sloi.csv (PIT, потолок диагностики); допуск G6 ±0,3 п. п.
G6_TOL = 0.3
SERIES_OUT = ("F3.S1", "F3.S2", "F3.S3", "MON.S3", "S10.S3")  # ряды, которые сохраняются на диск


def code_sha() -> str:
    return hashlib.sha256(b"".join(p.read_bytes() for p in sorted(HERE.glob("*.py")))).hexdigest()[:16]


def build(root, P=None, base_rel: str = load.T3 + "T3c3.F3.h22.s0.parquet") -> dict:
    """Весь расчёт: кадр dev → ряды слоёв → таблицы, вложение, мета. P — панель (для тестов), иначе читается из root."""
    log: list = []
    D = load.build_frame(root, log, P, base_rel)
    C = stages.Ctx(D)
    S, PAR = stages.compute_all(C)
    t = tables.stage_table(D, S)
    q = float(t.loc[t["id"] == "S3", "M17_база"].iloc[0])
    meta = pd.DataFrame([{"строк_dev": len(D), "бумаг": D["ticker"].nunique(), "дата_с": str(D["date"].min().date()), "дата_по": str(D["date"].max().date()),
                          "max_t+": str(D["tp"].max().date()), "M17_dev_F3": round(q, 6), "код_sha": code_sha()}])
    return {"D": D, "S": S, "P": PAR, "stages": t, "params": tables.params_table(D, PAR), "meta": meta, "nest": nest.nesting(C, S),
            "reads": pd.DataFrame(log).drop_duplicates().sort_values("file").reset_index(drop=True)}


def series_frames(R: dict) -> dict:
    D = R["D"]
    return {n: D[["date", "ticker", "rv"]].assign(f=R["S"][n]) for n in SERIES_OUT}


def s3_effect(R: dict) -> float:
    return float(R["stages"].loc[R["stages"]["id"] == "S3", "эффект_%"].iloc[0])


def _md_row(r: pd.Series) -> str:
    z = [f"{r[f'зерно_{s}_%']:+.2f}" if pd.notna(r[f"зерно_{s}_%"]) else "—" for s in load.SEEDS]
    why = r["причина"] if r["итог"] != "—" else r["вид"]
    return (f"| {r['id']} | {r['карточка']} | {r['M17_dev']:.4f} | {r['эффект_%']:+.2f} | {r['лет_лучше']} ({r['худший_год_%']:+.1f}) | {r['бумаг_лучше']} | "
            f"{r['p_DM']:.3f} | {' / '.join(z)} | {r['контроли_эффект_%']} | {r['условия']} | **{r['итог']}**: {why} |")


def render(R: dict) -> str:
    m, t, nst = R["meta"].iloc[0], R["stages"], R["nest"]
    head = "| id | карточка | М17 dev | эффект к базе, % | лет из 5 (худший год, %) | бумаг из 17 | p DM | по зёрнам, % | контроль (эффект, %) | условия R2 | итог |\n|" + "---|" * 11
    st = [_md_row(r) for _, r in t.iterrows()]
    return "\n".join([
        "# H22A_DEV — слои «срез» и «пол» над F3, MON, S10 (лист В2-H22A)", "",
        "Статус чисел: **dev 2017–2021 (t⁺ ≤ 31.12.2021), сохранённые ряды, обучений нет, «потолок / диагностика»**: якоря и порядок слоёв выбраны на dev до записи карточек "
        "(раскрыто в карточках); параметры w, κ внутри ступени — PIT. Генератор: `python3 -m models_v2.gl3v.lgbm_h22a --write --data-root …`; числа — только из рядов.", "",
        f"Строк dev {m['строк_dev']}, бумаг {m['бумаг']}, даты {m['дата_с']} … {m['дата_по']}, max t⁺ {m['max_t+']}, М17 dev F3 {m['M17_dev_F3']}, sha кода {m['код_sha']}.", "",
        f"Вложение: max |Δ| при w = 0 и κ = 0 против входа {nst['w0_floor0']:.1e}; строки до {60} закрытых пар ({nst['early_rows']}) совпадают с входом: {nst['pit_early']:.1e}; "
        f"дрейф среднего ln F по датам после среза (PIT, w = 0,5, w = 1) {nst['market']:.1e}.", "",
        head, *st, "",
        f"Сверка с диагностикой (G6): эффект S3 {s3_effect(R):+.2f} % против {DIAG_S3:+.2f} % (допуск ±{G6_TOL}); S3gd — сетка w диагностики без 0,875, строка устойчивости.", "",
        "Условия R2 по карточкам: (а) эффект ≥ 1,0 %; (б) ≥ 3 лет из 5 и худший год ≥ −5 %; (в) ≥ 10 бумаг из 17; (г) p DM (NW, лаг 21, односторонний) < 0,10; "
        "(д) лучше на каждом из трёх зёрен. Контроль: эффект каждого < половины эффекта ступени (для S3 контроль сам не проходит R2). «н/п» — условие для строки не определено.", "",
        *NOTES])


NOTES = (
    "Толкования (записаны в GATES.md до счёта): сетка w — буквально по карточкам, девять значений 0; 0,125; …; 1 (в диагностике 0,875 нет — строки S2gd, S3gd); срез действует на дате "
    "только на бумагах с конечным якорем и только если их ≥ 12; (д) — слой с собственным PIT на зерне против того же зерна без слоя (S10: слой на S10av против слоя на каждом из трёх зёрен NOES); "
    "ряд S10 — `T3c7.S10av` (геометрическое среднее десяти зёрен: NOES 42–44 и S10 45–51).",
    "Контроли: срез — якорь соседней бумаги, сжатие без якоря (PIT-w, ×0,9, ×0,8); пол — сосед и общий рыночный якорь; S3 — сосед в обоих слоях. У MON1 контроль не требуется карточкой; "
    "его эффект к F3 содержит уровень самой MON — сравнение с MON даёт строка MON2. MON1: кандидатом на ворота ряд становится только при условии 1 (строка MON1); условие 2 — строка MON2.",
    "Все числа — dev, подбор якорей и порядка слоёв сделан на тех же данных до записи карточек: «потолок / диагностика», не результат для диссертации; full не считался и не открывался.")
