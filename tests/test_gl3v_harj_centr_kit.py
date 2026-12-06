"""HARJ-CENTR, инструменты тестов: синтетическая панель с ИЗВЕСТНЫМ ответом (цель строки точно равна степенной λ-функции признаков клетки; лаги скачка — сдвиги `jump` внутри бумаги), независимые счёты
(обучающие пары, границы фильтра), временный каталог круга и git-репозиторий. Здесь же проверка самих инструментов (тест на известном ответе движка с лагами)."""
from __future__ import annotations

import json
import subprocess

import numpy as np
import pandas as pd

from models_v2.gl3v.harj_centr import ct_dvizhok as CD, ct_setka as ST, ct_shagi as SH, ct_spec as S
from tests.s_harj_pod_kit import coef, killed, mean_rows, month_floor, tr  # noqa: F401


def load_mutant(mod_name: str, old: str, new: str, tag: str):
    """Копия модуля `mod_name` с единственной заменой `old` → `new` (исполняется в памяти, на диск не пишется); на время исполнения зарегистрирована в `sys.modules` (нужно dataclass). Замена — ровно одно вхождение."""
    import importlib
    import importlib.util
    import sys
    from pathlib import Path

    mod = importlib.import_module(mod_name)
    src = Path(mod.__file__).read_text(encoding="utf-8")
    if src.count(old) != 1:
        raise AssertionError(f"мутация {tag}: фрагмент встречается {src.count(old)} раз в {mod_name}")
    name = f"{mod_name}__mut_{tag}"
    m = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader=None))
    m.__package__, m.__file__ = mod.__package__, mod.__file__
    sys.modules[name] = m
    try:
        exec(compile(src.replace(old, new), mod.__file__, "exec"), m.__dict__)
    finally:
        sys.modules.pop(name, None)
    return m

TOL = 1e-6
RULE = "## Правило выбора\n\n1. Допустимая клетка — HAR-J.\n2. Клетка без планки 0 кандидатом не становится.\n"


def killed_assert(check, *args, **kw) -> bool:
    """Мутант убит, если проверка упала именно утверждением (а не случайной ошибкой кода)."""
    try:
        check(*args, **kw)
    except AssertionError:
        return True
    return False


def must_raise(exc, fn, *args, **kw) -> None:
    """Вызов `fn` обязан отказать исключением `exc`; иначе AssertionError (годится для проверок, которые прогоняют на мутантах)."""
    try:
        fn(*args, **kw)
    except exc:
        return
    raise AssertionError(f"{getattr(fn, '__name__', fn)}: отказа {getattr(exc, '__name__', exc)} не было")


def cell(lam: float = 0.5, lagi: tuple = (1, 2), okno: int = 66, k: float = 1.0, cid: str = "K99.T") -> S.Kl:
    return S.Kl(cid, lam, tuple(lagi), okno, k)


def synth(lam: float = 0.5, lagi: tuple = (1, 2), end: str = "2019-12-31", seed: int = 11, spike: tuple | None = None, tickers=None) -> pd.DataFrame:
    """Панель в формате `D.load_panel`: y{h} = (α + β·(RV^d, RV^w, RV^m)^λ + γ·(J_t, лаги)^λ)^(1/λ); лаг k — `jump`, сдвинутый на k строк бумаги. spike = (бумага, дата): RV ×60 на 4 дня."""
    rng, days, parts = np.random.default_rng(seed), pd.bdate_range("2014-06-09", end), []
    for k, t in enumerate(tickers or S.TICKERS):
        n = len(days)
        rv, J = np.exp(rng.uniform(np.log(1e-4), np.log(4e-3), n)), rng.uniform(1e-5, 1e-3, n)
        if spike and spike[0] == t:
            j = int(np.searchsorted(days, pd.Timestamp(spike[1])))
            rv[j:j + 4] *= 60.0
        sh = lambda k_: np.concatenate([np.full(k_, np.nan), J[:n - k_]])  # noqa: E731
        d = pd.DataFrame({"date": days, "ticker": t, "rv": rv, "close": 100.0, "jump": J, "jump_annualized": rng.uniform(1e-5, 1e-3, n), "jump_lag1": sh(1), "jump_lag5": sh(5), "jump_lag22": sh(22)})
        Xr = tr(np.column_stack([rv, mean_rows(rv, 4, 0), mean_rows(rv, 21, 0)]), lam)
        Jm = tr(np.column_stack([J] + [sh(x) for x in lagi]), lam)
        a, b, g = coef(k, 1 + len(lagi))
        for h in S.HORIZONS:
            tp = pd.Series(days).shift(-h)
            with np.errstate(all="ignore"):
                z = Xr @ b + Jm @ g + a
            y = np.where(tp.notna().to_numpy() & (z > 0), np.abs(z) ** (1.0 / lam), np.nan)
            d[f"y{h}"], d[f"yc{h}"], d[f"tp{h}"] = y, y, tp.to_numpy()
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def n_expected(p: pd.DataFrame, c: S.Kl, h: int, t: str, d: pd.Timestamp) -> int:
    """Пар бумаги t в обучении якоря d: дата в [D − 1 год − окно (месяцы), D − 1 год), строка ≥ 21 (окна полны), цель есть. Независимо от движка (месяцы — арифметикой)."""
    q = p[p["ticker"] == t].reset_index(drop=True)
    lo = month_floor(d, 1, c.okno_mes)
    m = (q["date"] < month_floor(d, 1)) & (q["date"] >= lo) & (np.arange(len(q)) >= max(21, max(c.lagi, default=0))) & q[f"y{h}"].notna()
    return int(m.sum())


def train_hi(p: pd.DataFrame, c: S.Kl, h: int, t: str, d: pd.Timestamp) -> tuple:
    """(min, max) цели обучения в шкале формы y^λ — независимо от движка."""
    q = p[p["ticker"] == t].reset_index(drop=True)
    m = (q["date"] < month_floor(d, 1)) & (q["date"] >= month_floor(d, 1, c.okno_mes)) & (np.arange(len(q)) >= max(21, max(c.lagi, default=0))) & q[f"y{h}"].notna()
    y = q.loc[m, f"y{h}"].to_numpy() ** c.lam
    return float(y.min()), float(y.max())


def check_exact(E, p: pd.DataFrame, c: S.Kl, h: int = 5, scope: str = "dev") -> pd.DataFrame:
    """Прогноз клетки совпадает с фактом (до 1e-6) на всех строках без замены фильтром; замен меньше 5 %."""
    fr, _ = E.forecast(p, c, h, scope)
    ok = ~fr["repl"].to_numpy()
    assert len(fr) > 5000 and ok.mean() > 0.95, f"строк {len(fr)}, без замены {ok.mean():.3f}"
    rel = np.abs(fr["f"].to_numpy()[ok] / fr["rv"].to_numpy()[ok] - 1.0).max()
    assert rel < TOL, f"{c.id}: прогноз ≠ факту, max отн. расхождение {rel:.2e}"
    return fr


def git(root, *args) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=root, capture_output=True, text=True, check=False)


def make_circle(monkeypatch, root, n: int = 12, plane: dict | None = None, commit: bool = True) -> tuple:
    """Временный каталог круга (карточка, SETKA.json, KLETKI.csv — развёрнутые) в git-репозитории `root`; пути пакета подменены. Возвращает (клетки, каталог круга)."""
    docs = root / "docs/plany/harj/CENTR"
    for name, val in (("ROOT", root), ("DOCS", docs), ("OUT", root / "data/CENTR"), ("POD_REF", root / "pod_ref"), ("POD_STUPENI", root / "nope.csv")):
        monkeypatch.setattr(S, name, val)
    d = docs / f"K{n}"
    d.mkdir(parents=True)
    plane = plane or {"imya": "T", "forma": [0.5], "lagi": [[1, 2], []], "okno_mes": [66], "k_up": [1.0]}
    (d / "SETKA.json").write_text(json.dumps({"krug": n, "ploskosti": [plane]}), encoding="utf-8")
    (d / "KARTOCHKA.md").write_text("# карточка\n\n" + RULE, encoding="utf-8")
    cells = ST.expand(ST.read_setka(n))
    (d / "KLETKI.csv").write_text(S.kletki_text(cells), encoding="utf-8")
    if commit:
        git(root, "init", "-q")
        git(root, "add", ".")
        git(root, "commit", "-q", "-m", "card")
    SH.reset()
    return cells, d


def test_known_answer_new_lags():
    """Движок с лагами 2, 3, 10 и без лагов восстанавливает цель точно (синтетика с известным ответом)."""
    for lagi in ((2,), (1, 3, 10), (), (22,)):
        c = cell(0.5, lagi)
        check_exact(CD, synth(0.5, lagi), c)
