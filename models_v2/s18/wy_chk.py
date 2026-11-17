"""W10-Y, проверки до расчёта и единственный скрипт допуска (карточка `docs/otchety/harj_struct/W10/Y/CARD.md`, разд. 7–9; гейты `W10/Y/GATES.md`; seeds — `W10/Y/SEEDS.md`). Образец — `wx_chk`, `wu_chk` (их код не меняется).
Только синтетика над F_A: реальные календарь, F_A (W1-A1), S-RCK и состояние склада K; RV_syn = F_A·exp(ε) (`wk_syn.null`, `ws_syn.redist`, `wy_syn.formw`, `wy_syn.linw` над кадром `wu_walk.load`).
Реальная RV t⁺ сразу заменяется NaN (`_D`): ни подгонки, ни потерь на ней. На реальных датах — только величины построителя (узлы, edf, λ_N по состоянию z без цели) и вложение на пустом пуле.
- `--pre` (seeds разработки 71010…71014): inputs, act (как `wu_chk`), reg (черновик ролей), basis (натуральный сплайн против независимой формулы), worlds (свойство миров П1 / П2),
  ridge (замкнутая форма = прямой минимум), edf (равные edf, λ_N без цели), nest (вложения), level (mean_T A = 1, мутанты), lemma (сдвиг цели), pit (боевой `wy_walk.walk`, мутанты узлов),
  shift (W10-Y1e), scan (`w1_guard.team_scan("Y")`).
- `--smoke` — тот же код условий допуска на seeds разработки (71100…71149, 71200…71219, 71300…71319, 71420…71429); проверка исполнимости, **не допуск**, ничего не пишет.
- `--lock-test` — замок и единственность допуска на временных путях scratchpad `w10/y/lock/` с seeds разработки; боевые `W10/Y/ADMIT.*` не трогаются.
- `--admit` — **один запуск после «зафиксировано»**: при наличии `W10/Y/ADMIT.lock` или `ADMIT.json` — отказ до расчёта; без подключения W10 (команда Y) в таблице волн — отказ до расчёта;
  иначе замок (`"v": "wy-lock-1"`: время, seeds, sha файлов и замыкания) пишется до первого расчёта и не снимается; затем всё из `--pre` + условия допуска на seeds 58000…; результат — `ADMIT.json`.
Условия допуска (все обязательны):
  A-B8: средняя цена ряда к F_A на активных датах вне маски по 5 реализациям нуля (58000…58004) ≤ 0,50 % — для каждого из W10-Y1, W10-Y1l, W10-Y1e;
  A-B8w: то же среднее по 50 (58000…58049) ≤ 0,50 %; разброс — цены по seed, sd, sd среднего 5, 10 групп по 5, число реализаций из первых 5 > 0,50 % — только печать и файл;
  A-P1: мир П1 «верна квадратичная форма» (`ws_syn.redist`, 58100…58119): доля оракула Y1 ≥ 0,40, QLIKE(Y1) < QLIKE(F_A), доля Y1 ≥ доля пути U1n − 0,10, R²_shape ≥ 0,50, min sd-доля ≥ 0,25;
  A-P2: мир П2 «доступный эффект формы» (`wy_syn.formw`, 58200…58219): доля Y1 > доля пути U1n, доля Y1 ≥ 0,40, QLIKE(Y1) < QLIKE(F_A), R²_shape ≥ 0,50, min sd-доля ≥ 0,25;
  A-F: F > 0 и конечен во всех прогонах; плюс всё из `--pre`.
  Справочно (не условие): путь U1n (`y1q`), Y1l, `y1f` на тех же мирах; линейный мир (58300…58309); сопоставимость штрафа (sd h, доля нелинейной части, λ_N).
Запуск: python3 -W ignore -m models_v2.s18.wy_chk --pre | --smoke | --lock-test | --admit"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402

from models_v2.s16 import x1_ya_walk as YA  # noqa: E402
from models_v2.s18 import r_loss as RL  # noqa: E402
from models_v2.s18 import r_walk as RW  # noqa: E402
from models_v2.s18 import w1_guard as GU  # noqa: E402
from models_v2.s18 import w1_reg as REG  # noqa: E402
from models_v2.s18 import w1_reg_w2 as RW2  # noqa: E402
from models_v2.s18 import wf_data as WFD  # noqa: E402
from models_v2.s18 import wk_data as WKD  # noqa: E402
from models_v2.s18 import wk_syn as KS  # noqa: E402
from models_v2.s18 import wk_walk as WK  # noqa: E402
from models_v2.s18 import wp_syn as PS  # noqa: E402
from models_v2.s18 import wq_model as QM  # noqa: E402
from models_v2.s18 import ws_model as SM  # noqa: E402
from models_v2.s18 import ws_syn as SS  # noqa: E402
from models_v2.s18 import ws_walk as SW  # noqa: E402
from models_v2.s18 import wu_chk as UC  # noqa: E402
from models_v2.s18 import wu_walk as UW  # noqa: E402
from models_v2.s18 import wx_walk as XW  # noqa: E402
from models_v2.s18 import wy_model as YM  # noqa: E402
from models_v2.s18 import wy_syn as YS  # noqa: E402
from models_v2.s18 import wy_walk as YW  # noqa: E402

OUTD = WKD.ROOT / "docs/otchety/harj_struct/W10/Y"
ADMIT, LOCK = OUTD / "ADMIT.json", OUTD / "ADMIT.lock"
SCR = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w10/y")
B8_MAX, OR_MIN, SH_MIN, SD_MIN, P1_DELTA = 0.50, 0.40, 0.50, 0.25, 0.10
TOL_SAME, TOL_PROP, TOL_BIG, TOL_MUT, TOL_RIDGE, TOL_BASIS, TOL_LEMMA, TAUT = 1e-12, 1e-12, 1e-8, 1e-6, 1e-10, 1e-12, 1e-10, 1e-8
PRE_NULL, PRE_P1, PRE_PIT, PRE_P2, PRE_LIN = YW.PRE_NULL, YW.PRE_P1, 71012, 71013, 71014
CFG = {
    "admit": dict(null=tuple(range(58000, 58050)), p1=tuple(range(58100, 58120)), p2=tuple(range(58200, 58220)), lin=tuple(range(58300, 58310))),
    "smoke": dict(null=tuple(range(71100, 71150)), p1=tuple(range(71200, 71220)), p2=tuple(range(71300, 71320)), lin=tuple(range(71420, 71430))),
    "lock": dict(null=tuple(range(71600, 71605)), p1=tuple(range(71610, 71612)), p2=tuple(range(71620, 71622)), lin=tuple(range(71630, 71632))),
}
N_B8 = 5
MAIN_ROWS = ("wy1", "wy1l", "wy1e")
ROLES = {"W10-Y1": ("main", None, None), "W10-Y1l": ("abl", "retrain", None), "W10-Y1e": ("ctrl", "retrain", ["W10-Y1"])}
FILES_FIX = ["models_v2/s18/%s.py" % m for m in ("wy_model", "wy_syn", "wy_walk", "wy_chk")] + \
            ["docs/otchety/harj_struct/W10/Y/%s" % f for f in ("CARD.md", "DIFF.md", "REG.json", "GATES.md", "SEEDS.md", "RISKS.md")]
WAVE_NOTE = " (W10 не подключена в таблице волн — под временной строкой \"W10\": \"Y\" только в этом процессе; `--admit` требует подключения)"
_C = {}


def _D() -> dict:
    """Реальные календарь, F_A (F0), S-RCK (FR) и состояние; поле rv — NaN (реальная RV t⁺ не участвует ни в одном расчёте)."""
    if "D" not in _C:
        _C["D"] = YW.syn_frame()
    return _C["D"]


def _sha(p) -> str:
    p = Path(p)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "нет"


def snapshot(outd: Path = OUTD, skip=(ADMIT.name, LOCK.name)) -> dict:
    ds = [WK.OUT, UW.Q2_PATH.parent, UW.A_PATH.parent, UW.OUT, XW.OUT, WKD.ROOT / "docs/otchety/harj_struct/W9/X", WKD.ROOT / "docs/otchety/harj_struct/W8/U", YW.OUT]
    fs = [REG.CKPT, REG.TRIALS, WFD.RCK] + [p for d in ds if d.exists() for p in sorted(d.rglob("*")) if p.is_file()]
    fs += [p for p in sorted(outd.glob("*")) if p.is_file() and p.name not in skip]
    out = {str(p): _sha(p) for p in fs}
    out["выходы W10/Y существуют"] = str(YW.OUT.exists())
    return out


def closure() -> dict:
    """sha256 замыкания импортов из репозитория (модули `models_v2/**` в sys.modules) + склад K + rck + W1-A1 + W6-Q2."""
    base = WKD.ROOT / "models_v2"
    fs = sorted({os.path.realpath(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None) and os.path.realpath(m.__file__).startswith(str(base))})
    out = {os.path.relpath(f, WKD.ROOT): _sha(WKD.ROOT / os.path.relpath(f, WKD.ROOT)) for f in fs}
    out.update({os.path.relpath(p, WKD.ROOT): _sha(p) for p in (WKD.OUT, WFD.RCK, UW.A_PATH, UW.Q2_PATH)})
    return out


def connected() -> bool:
    return "W10" in GU.WAVE_TEAMS and "Y" in GU.WAVE_TEAMS["W10"]


def _with_wave(fn) -> tuple:
    """fn() под строкой W10 таблицы волн: подключена — как есть; нет — временная строка в этом процессе (файл таблицы не меняется), затем восстановление."""
    if connected():
        return fn(), ""
    tabs = (RW2.WAVE_TEAMS, GU.WAVE_TEAMS)
    RW2.WAVE_TEAMS, GU.WAVE_TEAMS = dict(tabs[0], W10="Y"), dict(tabs[1], W10="Y")
    try:
        return fn(), WAVE_NOTE
    finally:
        RW2.WAVE_TEAMS, GU.WAVE_TEAMS = tabs


def _run(D: dict, var: str, **kw) -> pd.DataFrame:
    return YW.assemble(D, var, YW.walk(D, var, **kw))


def _act(df: pd.DataFrame) -> np.ndarray:
    return (df["active"] & ~df["masked"]).to_numpy()


def _worlds(D: dict) -> tuple:
    return (("нуль %d" % PRE_NULL, KS.with_rv(D, KS.null(D, PRE_NULL))), ("П1 %d" % PRE_P1, KS.with_rv(D, SS.redist(D, PRE_P1))),
            ("П2 %d" % PRE_P2, KS.with_rv(D, YS.formw(D, PRE_P2))))


def _pool(D: dict, a: int) -> np.ndarray:
    return np.asarray(RL.pool_of("CK", None, D["x"], a), int)


def _months(D: dict):
    pos = YA.month_starts(D["x"]["d"])
    return list(zip(pos, pos[1:] + [len(D["x"])]))


def k_reg() -> list:
    p = OUTD / "REG.json"
    try:
        r = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return ["REG.json не читается: %s" % e]
    rows = r.get("rows", [])
    got = [(x.get("id"), x.get("role", "main"), x.get("kind"), x.get("vs")) for x in rows]
    want = [(YW.VARS[k]["id"], *ROLES[YW.VARS[k]["id"]]) for k in YW.VARS]
    miss = [x for x in rows if not all(isinstance(x.get(f), str) and x.get(f) for f in ("id", "name", "formula", "params", "status"))]
    card = r.get("card_sha256") == _sha(OUTD / "CARD.md")

    def parse():
        try:
            RW2.rows_roles(r, _sha(p), "Y")       # тот же разбор строк, что у регистратора волн ≥ W4 (только чтение)
            return ""
        except SystemExit as e:
            return str(e)
    perr, note = _with_wave(parse)
    ok = r.get("team") == "Y" and got == want and not miss and card and not perr
    print("reg: команда %s, строк %d; (id, роль, kind, vs) = %s; поля заполнены: %s; card_sha256 = sha CARD.md: %s; разбор регистратора волн: %s%s"
          % (r.get("team"), len(rows), got, not miss, card, perr or "ok", note))
    return [] if ok else ["REG.json: роли %s ≠ %s, пустые поля, card_sha256 ≠ CARD.md или отказ разбора (%s)" % (got, want, perr)]


def _ref_ncs(x: np.ndarray, xi: np.ndarray, f=YM.ncs) -> np.ndarray:
    """Независимая формула: натуральный интерполянт `CubicSpline` по значениям f в узлах внутри [ξ1; ξ3]; вне — линейно по значению и производной на границе."""
    cs = CubicSpline(xi, f(xi, xi), bc_type="natural")
    out = cs(np.clip(x, xi[0], xi[2]))
    lo, hi = x < xi[0], x > xi[2]
    out[lo] = f(xi[:1], xi)[0] + cs(xi[0], 1) * (x[lo] - xi[0])
    out[hi] = f(xi[2:], xi)[0] + cs(xi[2], 1) * (x[hi] - xi[2])
    return out


def k_basis() -> list:
    bad, worst = [], 0.0
    for xi in (np.array([-1.2815515655446004, 0.0, 1.2815515655446004]), np.array([-0.7, 0.1, 2.3]), np.array([-3.1, -2.95, 0.4]), np.array([0.0, 1e-3, 3.9])):
        x = np.r_[np.linspace(xi[0] - 3.0, xi[2] + 3.0, 4001), xi]
        n, ref = YM.ncs(x, xi), _ref_ncs(x, xi)
        err = float(np.max(np.abs(n - ref) / np.maximum(1.0, np.abs(ref))))
        slope = abs(float(CubicSpline(xi, YM.ncs(xi, xi), bc_type="natural")(xi[2], 1)) - 3.0 * (xi[1] - xi[0]))
        left = float(np.max(np.abs(YM.ncs(np.linspace(xi[0] - 5.0, xi[0], 50), xi))))
        worst = max(worst, err, slope / max(1.0, 3.0 * (xi[1] - xi[0])), left)
    mut = lambda x, xi: np.maximum(np.asarray(x, float) - xi[1], 0.0) ** 3  # noqa: E731  мутант: усечённый куб без натуральных ограничений
    xi = np.array([-1.0, 0.2, 1.5])
    x = np.linspace(-4.0, 4.0, 2001)
    merr = float(np.max(np.abs(mut(x, xi) - _ref_ncs(x, xi, mut)) / np.maximum(1.0, np.abs(_ref_ncs(x, xi, mut)))))
    print("basis: N = независимой формуле (CubicSpline natural внутри, линейно вне; 4 набора узлов, вкл. близкие): max отн. ошибка %.1e (≤ %.0e); наклон справа = 3(ξ2 − ξ1), 0 слева; "
          "мутант «усечённый куб без натуральных ограничений» — %.2e (обязан > %.0e)" % (worst, TOL_BASIS, merr, TOL_MUT))
    bad += [] if worst <= TOL_BASIS else ["N ≠ независимой формуле (%.1e)" % worst]
    bad += [] if merr > TOL_MUT else ["проверка базиса слепа к мутанту"]
    rng = np.random.default_rng(PRE_NULL)
    ZT, ZR = rng.standard_normal((700, 3)), rng.standard_normal((20, 3))
    ZT[:, 1], ZR[:, 1] = 2.5, 2.5                       # константный признак
    ZT[:600, 2] = 0.0                                    # совпадение узлов 10 % и 50 %
    XT, XR = np.hstack([np.ones((700, 1)), ZT]), np.hstack([np.ones((20, 1)), ZR])
    NT, NR, info = YM.basis(XT, XR)
    degok = bool(info["deg"].tolist() == [False, True, True] and not NT[:, 1:].any() and not NR[:, 1:].any())
    c0 = NT[:, 0]
    orth = max(abs(float(c0.mean())), abs(float(np.corrcoef(c0, XT[:, 1])[0, 1])), abs(float(c0.std(ddof=1)) - 1.0))
    print("basis: вырожденные входы — константный признак и совпадение узлов → столбец 0 на T и R, deg = %s: %s; ортогонализация N⊥ к [1, z̃]: max(|mean|, |corr|, |sd − 1|) = %.1e"
          % (info["deg"].tolist(), degok, orth))
    bad += [] if degok else ["правило вырожденных входов не сработало"]
    D = _D()
    a0 = next(a for a, b in _months(D) if len(_pool(D, a)) >= RW.MIN_POOL)
    m_ = YW.month(D, "wy1", a0, a0 + 1, _pool(D, a0))
    N = m_["QT"][:, 4:]
    X = m_["XT"]
    ro = max(max(abs(float(N[:, j].mean())), abs(float(N[:, j] @ (X[:, 1 + j] - X[:, 1 + j].mean()))) / len(N), abs(float(N[:, j].std(ddof=1)) - 1.0)) for j in range(3))
    print("basis: реальное состояние z первого активного месяца (без RV): N⊥ — среднее 0, ортогонален z̃_j, sd 1 на T: max отклонение %.1e (≤ 1e-12)" % ro)
    return bad + ([] if orth <= 1e-12 and ro <= 1e-12 else ["N⊥ не ортогонален / не единичной sd (%.1e, %.1e)" % (orth, ro)])


def _r2(Xc: np.ndarray, g: np.ndarray) -> float:
    r = g - Xc @ np.linalg.lstsq(Xc, g, rcond=None)[0]
    return 1.0 - float(r @ r) / float(((g - g.mean()) ** 2).sum())


def k_worlds() -> list:
    """Свойство миров (без шума и без процедуры): R² проекции g на квадратичный класс [1, z̃, z̃²] и на класс сплайна [1, z̃, N(z̃)] (узлы — квантили 10/50/90 z̃ генератора)."""
    D = _D()
    ok = ~D["mask"]
    z = KS.zgen(D)[ok]
    XQ = PS.xq(D)[ok]
    XS = np.hstack([np.ones((len(z), 1)), z, np.column_stack([YM.ncs(z[:, j], YM.knots(z[:, j])) for j in range(3)])])
    rows, r = [], {}
    for name, g in (("П1", SS.g_red(D)[ok]), ("П2", YS.g_form(D)[ok]), ("линейный", YS.g_lin(D)[ok])):
        r[name] = (_r2(XQ, g), _r2(XS, g))
        rows.append("%s: sd g %.4f, R² квадратичный %.6f, сплайн %.6f" % (name, float(g.std()), *r[name]))
    print("worlds: " + "; ".join(rows))
    bad = [] if r["П1"][0] >= 1.0 - 1e-12 and r["П1"][1] < r["П1"][0] else ["П1: квадратичный класс не точен или не выше сплайна"]
    return bad + ([] if r["П2"][1] > r["П2"][0] else ["П2: сплайн не выше квадратичного класса — мир не «эффект новой формы»"])


def k_ridge() -> list:
    D, bad = _D(), []
    _, Ds = _worlds(D)[1]
    U = Ds["rv"] / Ds["F0"]
    for v in YW.VARS:
        parts, wd, wg, nm = YW.walk(Ds, v), 0.0, 0.0, 0
        for a, b, r in parts:
            if not r["active"]:
                continue
            m_ = YW.month(Ds, v, a, b, _pool(Ds, a))
            Q, e, lv = m_["QT"], np.log(U[m_["T"]]), m_["lam"]
            n = len(e)
            b1 = QM.fit_ln(Q, e, lv)
            if b1.tobytes() != r["p"][: len(b1)].tobytes():
                bad.append("%s: b̂ проверки ≠ b̂ прохода" % v)
                break
            A = np.vstack([Q / np.sqrt(n), np.diag(np.sqrt(2.0 * lv))])
            b2 = np.linalg.lstsq(A, np.r_[e / np.sqrt(n), np.zeros(len(lv))], rcond=None)[0]
            g = -Q.T @ (e - Q @ b1) / n + 2.0 * lv * b1
            wd, wg, nm = max(wd, float(np.max(np.abs(b1 - b2)))), max(wg, float(np.max(np.abs(g)))), nm + 1
        print("ridge [%s]: %s — месяцев %d; замкнутая форма против прямого минимума (расширенный МНК, lstsq): max |Δb| = %.1e; max |∇ цели| = %.1e (≤ %.0e)"
              % (_worlds(D)[1][0], YW.VARS[v]["id"], nm, wd, wg, TOL_RIDGE))
        bad += [] if wd <= TOL_RIDGE and wg <= TOL_RIDGE else ["%s: гребень ≠ прямому минимуму (%.1e, %.1e)" % (v, wd, wg)]
    return bad


def k_edf() -> list:
    D, bad = _D(), []
    for v in ("wy1", "wy1e"):
        L, E, EU, F, E05, deg, rho, mono = [], [], [], 0, [], 0, [], True
        for a, b in _months(D):
            P = _pool(D, a)
            if len(P) < RW.MIN_POOL:
                continue
            m_ = YW.month(D, v, a, b, P)
            L.append(m_["lam_n"])
            E.append(m_["edf"])
            EU.append(m_["edf_U"])
            F += m_["flag"]
            E05.append(YM.edf(m_["QT"], YM.lam("ncs", 0.5)))
            deg += int(m_["info"]["deg"].sum())
            for j in range(3):
                if not m_["info"]["deg"][j]:
                    rho.append(float(np.corrcoef(m_["XT"][:, 1 + j], YM.ncs(m_["XT"][:, 1 + j], m_["info"]["xi"][j]))[0, 1]))
            ed = [YM.edf(m_["QT"], YM.lam("ncs", lv)) for lv in (1e-3, 0.1, 0.5, 2.0, 100.0)]
            mono &= all(x > y for x, y in zip(ed, ed[1:]))
        L, E, EU, E05 = (np.array(x) for x in (L, E, EU, E05))
        dmax = float(np.max(np.abs(E - EU)))
        print("edf [реальное состояние z, без RV]: %s — месяцев %d; edf_U (U1 на том же T) [%.4f; %.4f; %.4f]; λ_N [%.4g; %.4g; %.4g]; max |edf_Y − edf_U| = %.1e; флагов %d; "
              "вырожденных столбцов %d; edf Y1 при λ_N = 0,5 (тот же номер, что λ_Q) — медиана %.4f (против %.4f у U1); corr(z̃_j, N_j сырой) медиана %.3f [%.3f; %.3f]; edf убывает по λ_N: %s"
              % (YW.VARS[v]["id"], len(L), EU.min(), np.median(EU), EU.max(), L.min(), np.median(L), L.max(), dmax, F, deg, np.median(E05), np.median(EU),
                 np.median(rho), np.min(rho), np.max(rho), mono))
        bad += [] if dmax <= YM.TOL_EDF and F == 0 and mono else ["%s: равенство edf не выполнено (%.1e, флагов %d) или edf не монотонна" % (v, dmax, F)]
    for name, Ds in _worlds(D)[1:]:
        for v in ("wy1", "wy1e"):
            b = YW.edf_bad(YW.walk(Ds, v), v)
            bad += ["[%s] %s %s" % (name, v, x) for x in b[:3]]
            print("edf [%s]: %s — равные edf на каждом активном месяце: %s" % (name, YW.VARS[v]["id"], not b))
    _, Dp = _worlds(D)[1]
    C = dict(Dp, rv=Dp["rv"] * np.exp(np.random.default_rng(PRE_PIT).normal(0.0, 1.0, len(Dp["rv"]))))
    l0 = np.array([r["lam_n"] for _, _, r in YW.walk(Dp, "wy1") if r["active"]])
    l1 = np.array([r["lam_n"] for _, _, r in YW.walk(C, "wy1") if r["active"]])
    same = l0.tobytes() == l1.tobytes()
    print("edf: порча RV всех пар (П1) не меняет λ_N ни одного месяца побитно (λ_N — только X_T): %s" % same)
    return bad + ([] if same else ["λ_N зависит от RV"])


def k_nest() -> list:
    D, bad, n = _D(), [], len(_D()["d"])
    empty = lambda a: np.array([], int)  # noqa: E731
    for v in list(YW.VARS) + list(YW.CHK):
        df = _run(D, v, pool=empty)
        same = np.array_equal(df["d"].to_numpy("datetime64[ns]"), D["d"]) and df["F"].to_numpy().tobytes() == D["F0"].tobytes()
        bad += [] if same else ["%s: пустой пул — F ≠ F_A побитно" % v]
    print("nest: пустой пул (реальные входы, rv = NaN, без подгонки) → F = F_A побитно у %d вариантов: %s" % (len(YW.VARS) + len(YW.CHK), not bad))
    W0 = _worlds(D)
    _, Dn = W0[0]
    okc = True
    for v in YW.VARS:
        for c in (0.0, 0.37, -1.2):
            fit = lambda Q, e, lv, c=c: np.r_[c, np.zeros(Q.shape[1] - 1)]  # noqa: E731
            ok = _run(Dn, v, fit=fit)["F"].to_numpy().tobytes() == Dn["F0"].tobytes()
            okc &= ok
            bad += [] if ok else ["%s: h ≡ %.2f — F ≠ F_A побитно" % (v, c)]
    print("nest [%s]: h ≡ константа (наклоны 0, свободный член 0; 0,37; −1,2) → F = F_A побитно у 3 рядов: %s" % (W0[0][0], okc))
    for name, Ds in W0[:2]:
        y1, y1l, y1e = YW.walk(Ds, "wy1"), YW.walk(Ds, "wy1l"), YW.walk(Ds, "wy1e")
        dbig = float(np.max(np.abs(YW._lnA(YW.walk(Ds, "y1big"), n) - YW._lnA(y1l, n))))
        q = YW._lnA(YW.walk(Ds, "y1q"), n).tobytes() == XW._lnA(XW.walk(Ds, "wx1n"), n).tobytes()
        u1l, u1, u1e = UW.walk(Ds, "u1l"), UW.walk(Ds, "wu1"), UW.walk(Ds, "wu1e")
        lin = all((rl["p"][:4].tobytes() == ru["p"][:4].tobytes() and rl["sha"] == ru["sha"]) if ru["active"] else not rl["active"] for (_, _, rl), (_, _, ru) in zip(y1l, u1l))
        sh = all(r["sha"] == ru["sha"] and r["nT"] == ru["nT"] for (_, _, r), (_, _, ru) in zip(y1, u1)) and all(r["sha"] == ru["sha"] for (_, _, r), (_, _, ru) in zip(y1e, u1e))
        print("nest [%s]: λ_N = 1e12 → Y1l: max |Δ ln A| = %.1e (≤ %.0e); y1q (квадраты, λ_Q = 0,5) = wx_walk wx1n (W9-U1n) побитно: %s; b̂ и T Y1l = wu_walk u1l побитно: %s; "
              "T, X_T, X_R Y1 / Y1e = wu_walk wu1 / wu1e побитно: %s" % (name, dbig, TOL_BIG, q, lin, sh))
        bad += [] if dbig <= TOL_BIG else ["[%s] y1big ≠ Y1l (%.1e)" % (name, dbig)]
        bad += [] if q and lin and sh else ["[%s] вложение в W9-U1n / u1l / T пути U1 нарушено" % name]
    _, Dq = W0[1]
    l1, lq, ll = (YW._lnA(YW.walk(Dq, v), n) for v in ("wy1", "y1q", "wy1l"))
    t1, t2, t3 = float(np.max(np.abs(l1 - lq))), float(np.max(np.abs(l1 - ll))), float(np.max(np.abs(l1)))
    print("nest [%s]: нетавтологичность — max |ln A(Y1) − ln A(U1n)| = %.4f, |ln A(Y1) − ln A(Y1l)| = %.4f, |ln A(Y1)| = %.4f (все > %.0e)" % (W0[1][0], t1, t2, t3, TAUT))
    return bad + ([] if min(t1, t2, t3) > TAUT else ["Y1 совпадает с U1n, Y1l или F_A — проверка слепа"])


def k_level() -> list:
    D, bad = _D(), []
    for name, Ds in _worlds(D):
        for v in YW.VARS:
            parts = YW.walk(Ds, v)
            b = SW._prop_bad(Ds, parts)
            bad += ["[%s] %s %s" % (name, v, x) for x in b]
            print("level [%s] %s" % (name, SW._summary(YW.VARS[v]["id"], SW.levels(Ds, parts))))
    _, Dr = _worlds(D)[1]
    U = Dr["rv"] / Dr["F0"]
    worst, mut_a, mut_k = 0.0, [], []
    for a, b, r in YW.walk(Dr, "wy1"):
        if not r["active"]:
            continue
        m_ = YW.month(Dr, "wy1", a, b, _pool(Dr, a))
        hT = m_["QT"] @ r["p"][:7]
        hc = hT - hT.mean()
        mut_a.append(abs(float(np.mean(np.exp(np.clip(hc, hc.min(), hc.max())))) - 1.0))
        kT = float(np.log(np.mean(U[m_["T"]] * np.exp(-hT))))
        mut_k.append(abs(float(np.mean(np.exp(kT + hT))) - 1.0))
        worst = max(worst, abs(float(np.mean(np.exp(SM.final(hT, hT)[0]))) - 1.0))
    print("level: мутант (а) clip(h − mean_T h) — max |mean_T A − 1| = %.2e; мутант «k_T применён» — %.2e (оба обязаны > %.0e); конечная функция Y1 на том же T — %.1e"
          % (max(mut_a), max(mut_k), TOL_MUT, worst))
    return bad + ([] if max(mut_a) > TOL_MUT and max(mut_k) > TOL_MUT and worst <= TOL_PROP else ["проверка свойства слепа к мутанту (а) или «k_T применён»"])


def k_lemma() -> list:
    D = _D()
    _, Dr = _worlds(D)[1]
    e_all = np.log(Dr["rv"] / Dr["F0"])
    out = []
    for v in ("wy1", "wy1l"):
        ds, dl, dm, nm = 0.0, 0.0, 0.0, 0
        for a, b, r in YW.walk(Dr, v):
            if not r["active"]:
                continue
            m_ = YW.month(Dr, v, a, b, _pool(Dr, a))
            if not m_["okR"].any():
                continue
            Q, QR, lv, e = m_["QT"], m_["QR"], m_["lam"], e_all[m_["T"]]
            b0 = QM.fit_ln(Q, e, lv)
            if b0.tobytes() != r["p"][: len(b0)].tobytes():
                return ["lemma: b̂ ≠ b̂ прохода (%s)" % v]
            lm = lv.copy()
            lm[0] = 0.1                                  # мутант: свободный член штрафуется
            bm0 = QM.fit_ln(Q, e, lm)
            nm += 1
            for c in (-0.3, 0.7):
                bc = QM.fit_ln(Q, e + c, lv)
                ds = max(ds, float(np.max(np.abs(bc[1:] - b0[1:]))))
                dl = max(dl, float(np.max(np.abs(SM.final(Q @ bc, QR @ bc)[0] - SM.final(Q @ b0, QR @ b0)[0]))))
                bmc = QM.fit_ln(Q, e + c, lm)
                dm = max(dm, float(np.max(np.abs(SM.final(Q @ bmc, QR @ bmc)[0] - SM.final(Q @ bm0, QR @ bm0)[0]))))
        print("lemma: %s — месяцев %d; сдвиг цели ε_A → ε_A + c (c = −0,3; 0,7): max |Δ наклонов| = %.1e, max |Δ ln A после нормировки| = %.1e (≤ %.0e); "
              "мутант «свободный член штрафуется» — max |Δ ln A| = %.2e (обязан > %.0e)" % (YW.VARS[v]["id"], nm, ds, dl, TOL_LEMMA, dm, TOL_MUT))
        out += [] if ds <= TOL_LEMMA and dl <= TOL_LEMMA and dm > TOL_MUT else ["%s: лемма нарушена или проверка слепа (%.1e, %.1e, %.1e)" % (v, ds, dl, dm)]
    return out


def k_pit() -> list:
    D, bad = _D(), []
    Ds = KS.with_rv(D, SS.redist(D, PRE_PIT))
    mk = D["masks"]["main"]
    muts = {"узлы по всей выборке": lambda a, T, R: np.where(~mk)[0], "узлы по строкам R": lambda a, T, R: R if len(R) else T}      # месяц из одной строки маски — R пуст
    base = {v: _run(Ds, v)["F"].to_numpy() for v in YW.VARS}
    mbase = {k: _run(Ds, "wy1", ksrc=f)["F"].to_numpy() for k, f in muts.items()}
    rng = np.random.default_rng(PRE_PIT)
    pos = YA.month_starts(D["x"]["d"])
    act = [a for a in pos if len(_pool(D, a)) >= RW.MIN_POOL]
    caught = {k: 0 for k in muts}
    for i in (act[10] + 5, act[40] + 3, act[70] + 9):
        ds = D["d"][i]
        C = dict(Ds, rv=Ds["rv"].copy(), F0=Ds["F0"].copy(), FR=Ds["FR"].copy(), Z={k: z.copy() for k, z in Ds["Z"].items()})
        fut_t, fut_d = Ds["tp"] > ds, Ds["d"] > ds
        C["rv"][fut_t] *= np.exp(rng.normal(0, 1.5, fut_t.sum()))
        C["F0"][fut_d] *= np.exp(rng.normal(0, 1.0, fut_d.sum()))
        C["FR"][fut_d] *= np.exp(rng.normal(0, 1.0, fut_d.sum()))
        for z in C["Z"].values():
            z[fut_d] += rng.normal(0, 2.0, z[fut_d].shape)
        ok = True
        for v in YW.VARS:
            if _run(C, v)["F"].to_numpy()[: i + 1].tobytes() != base[v][: i + 1].tobytes():
                ok = False
                bad.append("%s: порча после %s меняет прогноз ≤ d*" % (v, pd.Timestamp(ds).date()))
        det = {}
        for k, f in muts.items():
            det[k] = _run(C, "wy1", ksrc=f)["F"].to_numpy()[: i + 1].tobytes() != mbase[k][: i + 1].tobytes()
            caught[k] += int(det[k])
        a = max(p for p in pos if p <= i)
        P = _pool(D, a)
        j = int(P[np.argmax(D["tp"][P])])
        seen = {}
        for what, key in (("RV", "rv"), ("F_A", "F0"), ("S-RCK", "FR")):
            C2 = dict(Ds, **{key: Ds[key].copy()})
            C2[key][j] *= 50.0
            seen[what] = _run(C2, "wy1")["F"].to_numpy()[a: i + 1].tobytes() != base["wy1"][a: i + 1].tobytes()
        print("pit: d* = %s — 3 ряда ≤ d* побитно при порче будущих RV, F_A, S-RCK, z: %s; мутанты пойманы той же проверкой: %s; пара пула t⁺ = %s: порча RV меняет Y1 %s, F_A %s, S-RCK %s (ожидается False)"
              % (pd.Timestamp(ds).date(), ok, det, pd.Timestamp(D["tp"][j]).date(), seen["RV"], seen["F_A"], seen["S-RCK"]))
        bad += [] if seen["RV"] and seen["F_A"] else ["проверка PIT слепа (порча пары пула не меняет Y1) при d* = %s" % pd.Timestamp(ds).date()]
        bad += [] if not seen["S-RCK"] else ["Y1 зависит от S-RCK пары пула (d* = %s)" % pd.Timestamp(ds).date()]
    bad += ["мутант «%s» пойман %d раз из 3" % (k, c) for k, c in caught.items() if c != 3]
    mut = lambda a: np.append(RL.pool_of("CK", None, D["x"], a), a) if a < len(D["d"]) else RL.pool_of("CK", None, D["x"], a)  # noqa: E731  «закрыто + 1»: пара дня D
    for v in YW.VARS:
        try:
            _run(Ds, v, pool=mut)
            bad.append("%s: мутант «закрыто + 1» не отказан" % v)
        except SystemExit:
            print("pit: %s — мутант пула «закрыто + 1» отказан сторожем: True" % YW.VARS[v]["id"])
    return bad


def k_shift() -> list:
    D, bad = _D(), []
    src, pos, sdt = D["src"], D["pos"], D["sdates"]
    exact = bool((src == pos - WK.SHIFT).all() and (src >= 0).all() and (src < pos).all())
    lag = np.searchsorted(sdt, D["d"]) - src
    df = _run(KS.with_rv(D, KS.null(D, PRE_NULL)), "wy1e")
    same_mask = bool((df["masked"].to_numpy() == D["masks"]["shift"]).all())
    v, n = YW.spec("wy1e"), YW.spec("wy1")
    rest = v["z"] == WK.VARS["wk1e"]["z"] == UW.VARS["wu1e"]["z"] and {k: x for k, x in v.items() if k not in ("id", "z")} == {k: x for k, x in n.items() if k not in ("id", "z")}
    print("shift: источник x W10-Y1e = позиция − 252 сессии склада, без переноса: %s; лаг min/max %d/%d; маска = K1e (%d строк): %s; процедура = Y1, z = K1e / U1e: %s"
          % (exact, lag.min(), lag.max(), int(D["masks"]["shift"].sum()), same_mask, rest))
    bad += [] if exact and lag.min() == lag.max() == WK.SHIFT else ["сдвиг не ровно 252 сессии или с переносом"]
    return bad + ([] if same_mask and rest else ["маска, вход или процедура W10-Y1e ≠ K1e / Y1"])


def k_scan() -> list:
    b, note = _with_wave(lambda: GU.team_scan("Y"))
    print("scan: w1_guard.team_scan(Y): %s%s" % (b or "пусто", note))
    return b


def _cost(Ds: dict, df: pd.DataFrame) -> tuple:
    a, F = _act(df), df["F"].to_numpy()
    fin = bool(np.isfinite(F).all() and (F > 0).all())
    return 100.0 * (KS.qlike(Ds["rv"][a], F[a]) / KS.qlike(Ds["rv"][a], Ds["F0"][a]) - 1.0), fin, a


def _null(cfg: dict, res: dict) -> list:
    D, bad = _D(), []
    rows = MAIN_ROWS + ("y1q", "y1f")
    cost = {v: [] for v in rows}
    for sd in cfg["null"]:
        Ds = KS.with_rv(D, KS.null(D, sd))
        for v in rows:
            c, fin, _ = _cost(Ds, _run(Ds, v))
            cost[v].append(c)
            bad += [] if fin else ["%s: F не конечен или ≤ 0 (нуль, seed %d)" % (v, sd)]
    for v, c in cost.items():
        c = np.array(c)
        nb = min(N_B8, len(c))
        g = c[: len(c) // nb * nb].reshape(-1, nb).mean(1)
        r = dict(b8=float(c[:nb].mean()), b8_seeds=list(cfg["null"][:nb]), first5_over=int((c[:nb] > B8_MAX).sum()), mean_all=float(c.mean()), n_all=len(c),
                 sd=float(c.std(ddof=1)) if len(c) > 1 else float("nan"), sd5=float(c.std(ddof=1) / np.sqrt(nb)) if len(c) > 1 else float("nan"),
                 groups_over=int((g > B8_MAX).sum()), groups=len(g), group_min=float(g.min()), group_max=float(g.max()), per_seed=[round(float(x), 6) for x in c])
        res["null_" + v] = r
        tag = "A-B8/A-B8w" if v in MAIN_ROWS else "справочно"
        name = YW.VARS[v]["id"] if v in YW.VARS else v
        print("%s %s: B8 (seeds %d…%d) = %.3f %% (≤ %.2f); среднее по %d = %.3f %%; разброс (не условие): sd %.3f, sd среднего 5 %.3f, реализаций из первых 5 > %.2f — %d; "
              "групп по 5 с B8 > %.2f — %d из %d [min %.3f; max %.3f]" % (tag, name, cfg["null"][0], cfg["null"][nb - 1], r["b8"], B8_MAX, r["n_all"], r["mean_all"], r["sd"], r["sd5"],
                                                                          B8_MAX, r["first5_over"], B8_MAX, r["groups_over"], r["groups"], r["group_min"], r["group_max"]))
        if v in MAIN_ROWS:
            bad += [] if r["b8"] <= B8_MAX else ["A-B8 %s: %.3f %% > %.2f %%" % (name, r["b8"], B8_MAX)]
            bad += [] if r["mean_all"] <= B8_MAX else ["A-B8w %s: %.3f %% > %.2f %%" % (name, r["mean_all"], B8_MAX)]
    return bad


def _world(cfg: dict, wn: str, gen, gfun, res: dict) -> list:
    D, bad = _D(), []
    lo = gfun(D)
    vs = ("wy1", "y1q", "wy1l", "y1f")
    q, sh, sdr, lev, sdh, nls, lns = ({v: [] for v in vs} for _ in range(7))
    q0, qo = [], []
    for sd in cfg[wn]:
        Ds = KS.with_rv(D, gen(D, sd))
        for v in vs:
            parts = YW.walk(Ds, v)
            df = YW.assemble(Ds, v, parts)
            _, fin, a = _cost(Ds, df)
            la, o = df["lnA"].to_numpy()[a], lo[a]
            q[v].append(KS.qlike(Ds["rv"][a], df["F"].to_numpy()[a]))
            sh[v].append(1.0 - float(np.var(la - o)) / float(np.var(o)))
            sdr[v].append(float(np.std(la)) / float(np.std(o)))
            lev[v].append(float(np.mean(la - o)))
            act = [r for _, _, r in parts if r["active"]]
            sdh[v].append(float(np.mean([r["sd_h"] for r in act])))
            nls[v].append(float(np.mean([(r["sd_hN"] / r["sd_h"]) ** 2 if r["sd_h"] > 0 else 0.0 for r in act])))
            lns[v].append(float(np.median([r["lam_n"] for r in act])))
            bad += [] if fin else ["%s: F не конечен или ≤ 0 (%s, seed %d)" % (v, wn, sd)]
        q0.append(KS.qlike(Ds["rv"][a], Ds["F0"][a]))
        qo.append(KS.qlike(Ds["rv"][a], (Ds["F0"] * np.exp(lo))[a]))
    m0, mo = float(np.mean(q0)), float(np.mean(qo))
    share = {v: (m0 - float(np.mean(q[v]))) / (m0 - mo) for v in vs}
    for v in vs:
        mv = float(np.mean(q[v]))
        r = dict(seeds=[cfg[wn][0], cfg[wn][-1]], q_FA=m0, q_orc=mo, q=mv, share_oracle=share[v], r2_shape=float(np.mean(sh[v])), r2_shape_min=float(np.min(sh[v])),
                 sd_ratio_mean=float(np.mean(sdr[v])), sd_ratio_min=float(np.min(sdr[v])), level_err=float(np.mean(lev[v])), vs_FA_pct=100 * (mv / m0 - 1),
                 sd_h_T=float(np.mean(sdh[v])), nl_share=float(np.mean(nls[v])), lam_n_median=float(np.median(lns[v])))
        res["%s_%s" % (wn, v)] = r
        cond = v == "wy1" and wn in ("p1", "p2")
        name = YW.VARS[v]["id"] if v in YW.VARS else v
        print("%s [%s] %s: доля оракула %.3f; R²_shape %.3f (min %.3f); sd(ln A)/sd(ln A*) %.3f (min %.3f); ошибка уровня %+.4f; к F_A %.2f %%; сопоставимость: sd h_T %.4f, доля нелинейной части %.3f, λ_N (медиана) %.4g"
              % ({"p1": "A-P1", "p2": "A-P2"}.get(wn, "справочно") if cond else "справочно", wn, name, r["share_oracle"], r["r2_shape"], r["r2_shape_min"], r["sd_ratio_mean"],
                 r["sd_ratio_min"], r["level_err"], r["vs_FA_pct"], r["sd_h_T"], r["nl_share"], r["lam_n_median"]))
    y = res["%s_wy1" % wn]
    base_ok = y["share_oracle"] >= OR_MIN and y["q"] < m0 and y["r2_shape"] >= SH_MIN and y["sd_ratio_min"] >= SD_MIN
    if wn == "p1":
        ok = base_ok and share["wy1"] >= share["y1q"] - P1_DELTA
        print("A-P1: доля Y1 %.3f ≥ 0,40 и ≥ доля U1n %.3f − %.2f; QLIKE < F_A; R²_shape ≥ 0,50; min sd-доля ≥ 0,25: %s" % (share["wy1"], share["y1q"], P1_DELTA, ok))
        bad += [] if ok else ["A-P1 W10-Y1: доля %.3f (U1n %.3f), R²_shape %.3f, min sd-доля %.3f" % (share["wy1"], share["y1q"], y["r2_shape"], y["sd_ratio_min"])]
    elif wn == "p2":
        ok = base_ok and share["wy1"] > share["y1q"]
        print("A-P2: доля Y1 %.3f > доля U1n %.3f; ≥ 0,40; QLIKE < F_A; R²_shape ≥ 0,50; min sd-доля ≥ 0,25: %s" % (share["wy1"], share["y1q"], ok))
        bad += [] if ok else ["A-P2 W10-Y1: доля %.3f (U1n %.3f), R²_shape %.3f, min sd-доля %.3f" % (share["wy1"], share["y1q"], y["r2_shape"], y["sd_ratio_min"])]
    else:
        d = 100.0 * (float(np.mean(q["wy1"])) / float(np.mean(q["wy1l"])) - 1.0)
        res["lin_y1_vs_y1l_pct"] = d
        print("справочно [lin]: цена нелинейных ст. св. Y1 против Y1l, когда нелинейности нет: %+.3f %% QLIKE" % d)
    return bad


def syn(cfg: dict) -> tuple:
    """-> (bad, res): условия A-B8, A-B8w (3 ряда), A-P1, A-P2, A-F и справочный линейный мир."""
    res = {}
    bad = _null(cfg, res) + _world(cfg, "p1", SS.redist, SS.g_red, res) + _world(cfg, "p2", YS.formw, YS.g_form, res) + _world(cfg, "lin", YS.linw, YS.g_lin, res)
    return bad, res


CHECKS = dict(inputs=UC.k_inputs, act=UC.k_act, reg=k_reg, basis=k_basis, worlds=k_worlds, ridge=k_ridge, edf=k_edf, nest=k_nest, level=k_level, lemma=k_lemma,
              pit=k_pit, shift=k_shift, scan=k_scan)


def _pre() -> dict:
    out = {}
    for k, f in CHECKS.items():
        b = f()
        out[k] = b
        print("%s: %s" % (k, "ok" if not b else "FAIL " + "; ".join(b)), flush=True)
    return out


def _shas() -> dict:
    return {"files": {f: _sha(WKD.ROOT / f) for f in FILES_FIX}, "closure": closure()}


def admit(cfg: dict, out: Path, lock: Path, pre=None) -> int:
    """Единственный допуск: отказ до расчёта при замке, результате или без подключения W10 (команда Y); замок — до первого расчёта, не снимается; результат — `out`.
    `pre` — подмена набора проверок (только для `--lock-test`)."""
    if out.exists() or lock.exists():
        raise SystemExit("%s или %s уже есть — допуск один, повторный запуск отказан до расчёта" % (out.name, lock.name))
    if pre is None and not connected():
        raise SystemExit("W10 (команда Y) не подключена в таблице волн (раздел I) — допуск отказан до расчёта, замок не пишется")
    lock.write_text(json.dumps({"v": "wy-lock-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "seeds": {k: [v[0], v[-1]] for k, v in cfg.items()}, "sha256": _shas()},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    print("замок %s записан до расчёта" % lock.name)
    before = snapshot(out.parent, (out.name, lock.name))
    bad = (pre or _pre)()
    print("ДОПУСК: seeds %s" % {k: "%d…%d" % (v[0], v[-1]) for k, v in cfg.items()})
    b, res = syn(cfg)
    bad["syn"] = b
    ro = snapshot(out.parent, (out.name, lock.name)) == before
    ok = ro and not any(bad.values())
    print("только чтение (sha реестра, rck, склада и рядов K, W6-Q, W1-A, W8-U, W9-X, документов W8/U, W9/X и W10/Y кроме ADMIT.*; выходов W10/Y нет) до и после равны: %s" % ro)
    rec = {"v": "wy-admit-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "admitted": ok, "fail": {k: x for k, x in bad.items() if x}, "read_only": ro,
           "sha256": _shas(), "seeds": {k: [v[0], v[-1]] for k, v in cfg.items()}, "result": res}
    out.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print("записан %s" % out.name)
    print("admit: %s" % ("ok" if ok else "FAIL " + ", ".join(k for k, x in bad.items() if x)))
    return 0 if ok else 1


def lock_test() -> list:
    """Замок и единственность на временных путях scratchpad (seeds разработки `CFG["lock"]`); проверки `--pre` заменены пустым набором (их проверяет `--pre`)."""
    d = SCR / "lock"
    d.mkdir(parents=True, exist_ok=True)
    out, lock, bad = d / "ADMIT.json", d / "ADMIT.lock", []
    for p in (out, lock):
        if p.exists():
            p.unlink()
    order = []
    rc = admit(CFG["lock"], out, lock, pre=lambda: order.append(lock.exists()) or {})
    rec = json.loads(out.read_text(encoding="utf-8"))
    lk = json.loads(lock.read_text(encoding="utf-8"))
    bad += [] if order == [True] else ["замок не существовал к началу расчёта"]
    bad += [] if lk["v"] == "wy-lock-1" and lk["seeds"]["null"] == [71600, 71604] and "closure" in lk["sha256"] else ["содержимое замка"]
    bad += [] if rec["v"] == "wy-admit-1" and "null_wy1" in rec["result"] and "p2_wy1" in rec["result"] and lock.stat().st_mtime <= out.stat().st_mtime else ["содержимое результата или порядок записи"]
    for what in ("замок и результат", "только замок"):
        if what == "только замок":
            out.unlink()
        t0, b0 = time.time(), out.exists()
        try:
            admit(CFG["lock"], out, lock, pre=lambda: bad.append("расчёт начат при существующем %s" % what) or {})
            bad.append("повтор при существующем %s не отказан" % what)
        except SystemExit as e:
            print("lock-test: повтор при существующем %s отказан до расчёта (%.2f с): %s" % (what, time.time() - t0, e))
        bad += [] if out.exists() == b0 else ["повтор изменил наличие результата (%s)" % what]
    for p in (out, lock):
        if p.exists():
            p.unlink()
    lock2, out2 = d / "ADMIT2.lock", d / "ADMIT2.json"

    def boom():
        raise RuntimeError("исключение в середине допуска (подложено)")
    try:
        admit(CFG["lock"], out2, lock2, pre=boom)
    except RuntimeError:
        pass
    bad += [] if lock2.exists() and not out2.exists() else ["исключение в середине: замок снят или записан результат"]
    try:
        admit(CFG["lock"], out2, lock2, pre=lambda: bad.append("расчёт после исключения") or {})
        bad.append("повтор после исключения не отказан")
    except SystemExit:
        print("lock-test: после исключения в середине замок остался, результата нет, повтор отказан: True")
    lock2.unlink()
    lock3, out3 = d / "ADMIT3.lock", d / "ADMIT3.json"
    if not connected():
        try:
            admit(CFG["lock"], out3, lock3)
            bad.append("допуск без подключения W10 не отказан")
        except SystemExit as e:
            print("lock-test: без подключения W10 допуск отказан до расчёта, замок не записан (%s): %s" % (not lock3.exists(), e))
        bad += [] if not lock3.exists() and not out3.exists() else ["без подключения W10 записан замок или результат"]
    print("lock-test: первый допуск rc %d; замок до расчёта %s; боевые %s, %s существуют: %s" % (rc, order == [True], ADMIT.name, LOCK.name, ADMIT.exists() or LOCK.exists()))
    return bad + (["боевой ADMIT.* существует"] if ADMIT.exists() or LOCK.exists() else [])


def main(argv) -> int:
    mode = next((m for m in ("pre", "smoke", "lock-test", "admit") if "--" + m in argv), None)
    if mode is None:
        print(__doc__)
        return 2
    if mode == "admit":
        return admit(CFG["admit"], ADMIT, LOCK)
    before = snapshot()
    if mode == "pre":
        bad = _pre()
    elif mode == "smoke":
        print("ПРОВЕРКА ИСПОЛНИМОСТИ (seeds разработки, не допуск): seeds %s" % {k: "%d…%d" % (v[0], v[-1]) for k, v in CFG[mode].items()})
        bad = {"syn": syn(CFG[mode])[0]}
    else:
        bad = {"lock": lock_test()}
    ro = snapshot() == before
    ok = ro and not any(bad.values())
    print("только чтение (sha реестра, rck, склада и рядов K, W6-Q, W1-A, W8-U, W9-X, документов W8/U, W9/X и W10/Y кроме ADMIT.*; выходов W10/Y нет) до и после равны: %s" % ro)
    print("%s: %s" % (mode, "ok" if ok else "FAIL " + ", ".join(k for k, b in bad.items() if b)))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
