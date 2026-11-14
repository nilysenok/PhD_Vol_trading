"""AMD-5 (Ж-269 п. 2; `docs/otchety/harj_struct/AMD_PLAN.md`, разд. 3–6, 9): отчёт `AMD_REPORT.md` из таблицы `AMD_LADDER.csv`; числа не вписываются — только из таблицы.
Статус: DIAGNOSTIC. AM-DEC-0 остаётся; порог допуска и число повторов допуска не обсуждаются; реестр и CHECKPOINT не затрагиваются.
Публичное API: `load(path) -> {key: float | str}`, `render(kv) -> str` (первая строка — ответ «что подавляло эффект в прежней К2»), `numbers_ok(text, kv)`, `source_ok() -> [замечания]` (в генераторе нет вписанных чисел).
Запуск: `python3 -W ignore -m models_v2.s18.amd_doc --write | --check` (`--check` только читает)."""
from __future__ import annotations

from models_v2.s18 import amd_guard as G

G.install()     # первой строкой входа

import ast
import hashlib
import re
import sys
from pathlib import Path

import pandas as pd

H = Path(__file__).resolve().parents[2] / "docs/otchety/harj_struct"
TAB, REPORT = H / "AMD_LADDER.csv", H / "AMD_REPORT.md"
ROOT = Path(__file__).resolve().parents[2]
WATCH = (TAB, REPORT, ROOT / "data/regen/harj_struct/AMD/reps.parquet", ROOT / "docs/otchety/harj_x1/CHECKPOINT.json", ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv")
NAMES = {"priznaki": "признаки (конечная выборка при идеальном оценщике)", "funkciya": "функция обучения R", "lambda": "регуляризация λ", "pravilo": "правило выбора λ и допуска",
         "sloi": "пересчёт слоёв X1/W5 на синтетике"}
CAUSES = tuple(NAMES)
NUM = re.compile(r"(?<![\w\-.,])\d+(?:,\d+)?(?![\w])")


def load(path: Path = TAB) -> dict:
    t = pd.read_csv(path, dtype=str, keep_default_na=False)
    kv = {}
    for k, v in zip(t["key"], t["value"]):
        try:
            kv[k] = float(v)
        except ValueError:
            kv[k] = v
    return kv


def fm(x: float, nd: int) -> str:
    return ("%.*f" % (nd, abs(x))).replace(".", ",") if abs(float(x)) == float(x) else "−" + ("%.*f" % (nd, abs(x))).replace(".", ",")


class R:
    def __init__(self, kv: dict):
        self.kv = kv

    def n(self, k: str, nd: int = 3) -> str:
        return fm(self.kv[k], nd)

    def pc(self, k: str, nd: int = 0) -> str:       # доля g_s в процентах
        return fm(100 * self.kv[k], nd) + " %"

    def iv(self, pre: str, nd: int = 0) -> str:
        return "[%s; %s]" % (fm(100 * self.kv[pre + ".lo"], nd), fm(100 * self.kv[pre + ".hi"], nd))

    def row(self, pre: str, label: str) -> str:
        v = self.kv
        part = self.pc(pre + ".part") if isinstance(v.get(pre + ".part"), float) else "—"
        if part != "—" and v[pre + ".verdict"] != "подавляет":
            part += " (при вердикте «%s»)" % v[pre + ".verdict"]
        return "| %s | %s | %s | %s | %s | %s |" % (label, self.pc(pre + ".mean"), self.pc(pre + ".se"), self.iv(pre), v[pre + ".verdict"], part)


def render(kv: dict) -> str:
    r, v, L = R(kv), kv, []
    main = v["main"]
    if main.startswith("нет"):
        a = "ни одна ступень лестницы не названа «подавляет» по правилу отнесения плана"
    else:
        ks = [c for c in CAUSES if c in main.split(" (")[0].split("+")]
        a = "эффект подавляла ступень «%s»" % "» и «".join(NAMES[c] for c in ks) + " (D̄ = " + "; ".join("%s g_s, {LV} интервал %s" % (r.pc("cause.%s.mean" % c), r.iv("cause.%s" % c)) for c in ks) + ")"
        if len(ks) > 1:
            a += " — главные, неразличимые между собой"
    cave = ("Ступень λ меряется при λ_fix = %s (мода выбора): оценка веса памяти падает с %s (L1) до %s (L2); кривая D-λ: %s. В настоящей процедуре λ выбирает правило блоков с ничьей в пользу большего λ: "
            "правило как целое — %s, но тай-брейк — %s (D = %s g_s, интервал %s); совместно λ + правило (L1 → L3) D̄ = %s g_s, интервал %s, %s. Признаки — %s, функция R — %s, слои — %s."
            % (r.n("lam_fix", 1), r.n("gam_c.L1.mem.mean"), r.n("gam_c.L2.mem.mean"),
               "; ".join("λ = %s → %s" % (r.n("lam.%s" % s), r.pc("sh.%s.fr.mem" % s)) for s in ("D-l2", "D-l1", "L2")),
               v["cause.pravilo.verdict"], v["dtie.verdict"], r.pc("dtie.mean"), r.iv("dtie"), r.pc("joint_L1_L3.mean"), r.iv("joint_L1_L3"), v["joint_L1_L3.verdict"],
               v["cause.priznaki.verdict"], v["cause.funkciya.verdict"], v["cause.sloi.verdict"]))
    L += ["**Ответ: в прежней К2 %s. %s Остальные вердикты — в таблице разложения. Это свойство синтетики одной истины, а не вывод о бесполезности часов активности вообще.**" % (a, cave), ""]
    L += ["# AMD: где подавлялся сигнал памяти в синтетике К2 (диагностика, Ж-269)", "",
          "Статус: диагностика на синтетике К2, реестр отбора не затронут, AM-DEC-0 остаётся (порог допуска и число повторов допуска не обсуждаются). "
          "Таблица — `AMD_LADDER.csv`, вход — `reps.parquet` (хэш входа %s), λ_fix = %s (мода λ* ступени L3, «память», ряд AM)." % (v["in.reps_sha16"], r.n("lam_fix", 1)), "",
          "## Что измерялось", "",
          "Меры — доля эффекта, возвращаемая календарными часами: share = [Q(AMT) − Q(AM)]/g_s, в процентах g_s (g_s = %s). Ступени отличаются одним звеном: L0 — обычная QLIKE, λ без штрафа, всегда допуск; "
          "L1 — функция R; L2 — λ_fix; L3 — правило блоков; L4 — те же прогоны на уровне F (слои X1/W5 пересчитаны на синтетике). Парные разности по %s повторам (те же Z), "
          "{LV} интервал D̄ ± %s·SE, порог δ = %s g_s; правило отнесения записано до счёта и не менялось." % (r.n("in.g_s", 5), r.n("in.n_rep", 0), r.n("in.t95"), r.pc("in.delta")), "",
          "## Разложение по пяти причинам (D = share(ступень) − share(следующая); плюс — подавляет)", "",
          "| причина | D̄ (% g_s) | SE | {LV} интервал | вердикт | доля в подавлении |", "|---|---|---|---|---|---|"]
    L += [r.row("cause.%s" % c, NAMES[c]) for c in CAUSES]
    L += ["", "Доли share по ступеням (среднее по повторам / с. о. между повторами, % g_s): " + "; ".join("%s — %s / %s" % (n, r.pc("lad.%s.share" % n), r.pc("lad.%s.sd" % n)) for n in ("L0", "L1", "L2", "L3", "L4"))
          + ". Первая причина мерится против потолка без шума (%s)." % r.pc("in.share_pop"),
          "Сумма положительных D̄ (объясняемое подавление): %s g_s. Тождество телескопа: расхождение %s (в пределах допуска проверки кодом)." % (r.pc("cause.suppress_sum"), fm(v["tele.diff"], 16)), ""]
    mr = main
    for c in CAUSES:
        mr = mr.replace(c, NAMES[c])
    L += ["Главная причина по правилу: %s. D-ext (только для различимости главной пары): %s." % (mr,"нужен — запуск решает дирижёр" if v["dext.needed"] == "да" else "не требуется"), "",
          "## γ̂ по ступеням (медиана по месяцам, среднее по повторам; истина — верхняя граница)", "",
          "| ступень | γ̂_c | γ̂_p |", "|---|---|---|"]
    L += ["| %s | %s | %s |" % (s, r.n("gam_c.%s.mem.mean" % s), r.n("gam_p.%s.mem.mean" % s)) for s in ("L0", "L1", "L2", "L3")]
    L += ["", "Ступени по γ̂ (порог δ = %s γ): " % r.n("in.delta", 2) + "; ".join("%s: %s — %s (γ_c), %s (γ_p)" % (lab, r.n("gcause.gam_c.%s.mean" % k, 3), v["gcause.gam_c.%s.verdict" % k], v["gcause.gam_p.%s.verdict" % k])
                                                                    for lab, k in (("функция", "funkciya"), ("λ", "lambda"), ("правило", "pravilo"), ("слои", "sloi"))) + ".", "",
          "Фишер: с. о. γ̂_c последнего месяца L0 по повторам %s (отношение к Фишеру %s), γ̂_p — %s (%s); вердикт: %s. Если все повторы на верхней границе γ, с. о. занижено цензурой." %
          (r.n("fisher.gam_c.sd"), r.n("fisher.gam_c.ratio", 2), r.n("fisher.gam_p.sd"), r.n("fisher.gam_p.ratio", 2), v["fisher.verdict"]), "",
          "## Перестановка функции и λ (путь через P1)", "",
          "Функция при λ_fix: D̄ = %s g_s, %s; λ при plain: D̄ = %s g_s, %s; совместная разность L0 − L2: %s g_s. Результат: %s." %
          (r.pc("perm.funkciya_P1.mean"), v["perm.funkciya_P1.verdict"], r.pc("perm.lambda_P1.mean"), v["perm.lambda_P1.verdict"], r.pc("perm.joint"), v["perm.verdict"]), "",
          "## Сравнение с нулевым сценарием", "",
          "Смена «различимо» → «неразличимо»: по доле share — на ступени %s; по γ̂_c — на %s; по γ̂_p — на %s." % (v["null.share.switch"], v["null.gam_c.switch"], v["null.gam_p.switch"]), "",
          "| ступень | share «память» | разность share (память − нулевой), % g_s | интервал | различимость | Δγ̂_c (память − нулевой) | различимость |", "|---|---|---|---|---|---|---|"]
    L += ["| %s | %s | %s | %s | %s | %s | %s |" % (n, r.pc("lad.%s.share" % n), r.pc("null.share.%s.mean" % n), r.iv("null.share.%s" % n), v["null.share.%s.class" % n],
                                                    r.n("null.gam_c.%s.mean" % n), v["null.gam_c.%s.class" % n]) for n in ("L0", "L1", "L2", "L3", "L4")]
    L += [
          "## Диагностические строки (в отнесение не входят)", "",
          "- D-λ, share на F_fr: λ = %s — %s; λ = %s — %s; λ = %s — %s; λ = %s — %s." % tuple(x for s in ("L1", "D-l2", "D-l1", "L2") for x in (r.n("lam.%s" % s), r.pc("sh.%s.fr.mem" % s))),
          "- D-m (обрезка c без свободного уровня m): D̄ против L1 = %s g_s, %s." % (r.pc("dm.mean"), v["dm.verdict"]),
          "- D-tie: тайбрейк «ничья — больший λ» %s (диагностика, в отнесение не входит): D = share(D-tie) − share(L3) = %s g_s, {LV} интервал %s; share D-tie %s против L3 %s." %
          (v["dtie.verdict"], r.pc("dtie.mean"), r.iv("dtie"), r.pc("sh.D-tie.fr.mem"), r.pc("sh.L3.fr.mem")),
          "- Совместно λ + правило (L1 → L3): D̄ = %s g_s, SE %s, {LV} интервал %s, %s (%s)." % (r.pc("joint_L1_L3.mean"), r.pc("joint_L1_L3.se"), r.iv("joint_L1_L3"), v["joint_L1_L3.verdict"], v["joint_L1_L3.note"]),
          "- Слои на L3: X1 — %s g_s (%s), W5 — %s g_s (%s)." % (r.pc("lay.L3.x1.mean"), v["lay.L3.x1.verdict"], r.pc("lay.L3.w5.mean"), v["lay.L3.w5.verdict"]),
          "- λ* на L3 «память» (доли активных месяцев): " + "; ".join("λ = %s — %s" % (fm(float(g), 3), r.pc("lamstar.L3.mem.%s" % g)) for g in ("0.0", "0.001", "0.01", "0.1")) + ".",
          "- Допуск (доля месяцев θ ненулевой) на L3, ряд AM: «память» %s, «нулевой» %s." % (r.pc("adm.L3.mem"), r.pc("adm.L3.null")), "",
          "## Проверки", "",
          "L4 воспроизводит `S_AM_SYN.csv` побитно: ключей %s, максимальное расхождение %s, побитно — %s. Δ(AM − AMT) на L4: «память» %s %%, «нулевой» %s %%." %
          (r.n("repro.n_keys", 0), r.n("repro.max_abs_diff", 1), v["repro.exact"], r.n("dq.L3.F.mem", 2), r.n("dq.L3.F.null", 2)), "",
          "## Ожидание до счёта против факта (план)", "",
          "Ожидалось, что правило «компенсирует»; факт: %s (D̄ = %s g_s, интервал %s). L3 %s L2: %s против %s (если ниже — ожидание ступени правила опровергнуто)." %
          (v["cause.pravilo.verdict"], r.pc("cause.pravilo.mean"), r.iv("cause.pravilo"), "ниже" if v["lad.L3.share"] < v["lad.L2.share"] else "не ниже", r.pc("lad.L3.share"), r.pc("lad.L2.share")), "",
          "## Что не утверждается (план)", "",
          "- Одна истина (эффект памяти только в γ двух признаков, остальные коэффициенты нулевые): выводы о подавлении относятся к этой синтетике и не означают, что часы активности бесполезны (Ж-269).",
          "- Слои — свойство синтетики: истина построена с архивным π X1, а выпуск пересчитывает π и β на Y; ступень L4 мерит и цену пересчёта слоёв на шуме, а не только слабость компоненты.",
          "- Разброс велик: %s повторов дают SE share порядка %s g_s на ступень (L4), интервалы шире порога там, где вердикт «не различимо»; различимость вне интервалов не утверждается." % (r.n("in.n_rep", 0), r.pc("lad.L4.sd")),
          "- Виновной не объявляется «вся процедура R»: вердикты — по ступеням; вывода о допуске нет.", "",
          "## Отступления", "",
          "- После независимой проверки добавлена диагностическая строка `joint_L1_L3` (совместно λ + правило) и изменён знак D-tie на «плюс — подавляет». Первая версия: D = share(L3) − share(D-tie) = %s g_s, "
          "интервал [%s; %s], подпись «компенсирует» — читалась неверно; вторая версия (в этом отчёте): D = share(D-tie) − share(L3) = %s g_s, интервал %s. Правило отнесения и вердикты ступеней не менялись."
          % (fm(-100 * v["dtie.mean"], 0) + " %", fm(-100 * v["dtie.hi"], 0), fm(-100 * v["dtie.lo"], 0), r.pc("dtie.mean"), r.iv("dtie")), ""]
    return "\n".join(L).replace("{LV}", fm(v["in.level"], 0) + " %")


def numbers_ok(text: str, kv: dict) -> list:
    ok = set()
    for x in (v for v in kv.values() if isinstance(v, float)):
        for nd in range(0, 17):
            ok |= {("%.*f" % (nd, abs(y))).replace(".", ",") for y in (x, 100 * x)}
    return sorted({m for m in NUM.findall(text) if m not in ok})


def source_ok() -> list:
    tree, bad = ast.parse(Path(__file__).read_text(encoding="utf-8")), []
    docs = {id(n.body[0].value) for n in ast.walk(tree) if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body and isinstance(n.body[0], ast.Expr)}
    for nd in ast.walk(tree):
        if isinstance(nd, ast.Constant) and isinstance(nd.value, float):
            bad.append("float в генераторе: %r" % nd.value)
        if isinstance(nd, ast.Constant) and isinstance(nd.value, str) and id(nd) not in docs and nd.value.count(" ") > 2 and NUM.search(nd.value):
            bad.append("число в тексте генератора: %r" % nd.value[:50])
    return bad


def _sha() -> dict:
    miss = [str(p) for p in WATCH if p != REPORT and not p.exists()]    # отсутствие отчёта `check` отмечает сам
    if miss:
        raise SystemExit("amd_doc: наблюдаемый путь не существует: %s" % miss)
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in WATCH if p.exists()}


def check() -> list:
    before, bad = _sha(), []
    kv = load()
    text = render(kv)
    if not REPORT.exists() or REPORT.read_text(encoding="utf-8") != text:
        bad.append("AMD_REPORT.md ≠ генерации из AMD_LADDER.csv")
    bad += ["число %s не из таблицы" % m for m in numbers_ok(text, kv)] + source_ok()
    if not text.startswith("**Ответ:"):
        bad.append("первая строка — не ответ")
    if G.leaked():
        bad.append("READ_LOG с rv")
    if _sha() != before:
        bad.append("выходы изменились")
    return bad


def main(argv=None) -> int:
    a = list(sys.argv[1:] if argv is None else argv)
    if a == ["--write"]:
        REPORT.write_text(render(load()), encoding="utf-8")
        print("--write: ok")
        return 0
    if a != ["--check"]:
        print("usage: python3 -W ignore -m models_v2.s18.amd_doc --write | --check")
        return 2
    bad = check()
    print("--check: %s" % ("ok" if not bad else "FAIL " + "; ".join(bad)))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
