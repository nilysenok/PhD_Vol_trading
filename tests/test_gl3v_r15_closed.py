"""Л21-Т (R15): закрытые этапы не зависят от живого манифеста `FIX_h*.json` — имитация заморозки R15 без записи в дерево.

Имитация: копия живых манифестов в `tmp_path` с подменой (выпуск 15, роли «точная» ↔ «простая», ряды версий сдвинуты по кругу, `n_inputs` +1, id канала гибрида +`.R15`,
лишний файл в ряде гибрида); `series.FIX` указывает на копию (monkeypatch, после теста — исходное состояние). Потребители: `t4map` (кадры, пины входов), `t4c6/t4c7.rep_cmp`,
`t4c8.rep_full`, `t4k1u.rep`. Два слоя: (1) проводка — какой манифест видит расчёт (заглушки тяжёлых функций; мутанты «снова живой»); (2) настоящие данные — выход равен записанным файлам.
Не переведённые на R15 (`t4k1/inp.py`, `t4c7/inputs.py`) — `xfail(strict=True)`: после шага R15 они станут зелёными (`L21K_PLAN_R15.md`).
"""
from __future__ import annotations

import contextlib
import importlib
import json
import sys
import types

import pandas as pd
import pytest

from models_v2.gl3v.common import fixrel
from models_v2.gl3v.common.data import ROOT
from models_v2.gl3v.stat import series as S
from models_v2.gl3v.t4c9 import repfix9 as FX

HS = (1, 5, 22)
FIXDIR = ROOT / "docs/otchety/gl3v/FIX"
R15_REASON = "шаг R15, перерегистрация — `docs/otchety/gl3v/FIX/R14_TRIAGE/L21K_PLAN_R15.md`: модуль в `code_sha` зарегистрированных пар, в Л21-К не правился"


def _sig(vs: list) -> list:
    return [(v["series_id"], v["kl"], v.get("role"), bool(v.get("recommended")), v.get("n_inputs"), tuple(sorted((v.get("series") or {}).items()))) for v in vs]


def _r15(h: int) -> dict:
    """Живой манифест после «R15»: всё, что закрытый этап мог бы прочитать, иное."""
    m = json.loads((FIXDIR / f"FIX_h{h}.json").read_text(encoding="utf-8"))
    vs = m["versions"]
    rot = [v["series"] for v in vs]
    for v, s in zip(vs, rot[1:] + rot[:1]):
        v["series"], v["n_inputs"] = s, int(v.get("n_inputs") or 0) + 1
    for model in {v["model"] for v in vs}:
        ex = [v for v in vs if v["model"] == model and v["role"] == "exact"]
        si = [v for v in vs if v["model"] == model and v["role"] == "simple"]
        if ex and si:
            ex[0]["role"], si[0]["role"] = si[0]["role"], ex[0]["role"]
    m["release"], m["commit"] = 15, "15151515" + "0" * 32
    if m.get("hybrid"):
        m["hybrid"]["id"] += ".R15"
        m["hybrid"]["series"] = dict(m["hybrid"]["series"]) | {"data/regen/gl3v/T4/R15.parquet": "0" * 64}
    return m


def _clear_caches() -> None:
    """`lru_cache` загрузчиков (`t4k1.inp`, `t4k1u.data`) маскирует мутанта чтением кэша честного прогона и, наоборот, сохраняет данные мутанта для чужих тестов (класс № 43/110)."""
    for name, m in list(sys.modules.items()):
        if name.startswith("models_v2.gl3v") and m is not None:
            for v in list(vars(m).values()):
                if callable(getattr(v, "cache_clear", None)):
                    v.cache_clear()


@pytest.fixture(autouse=True)
def fresh_caches():
    _clear_caches()
    yield
    _clear_caches()


@pytest.fixture
def r15_live(tmp_path, monkeypatch):
    d = tmp_path / "FIX"
    d.mkdir()
    for h in HS:
        (d / f"FIX_h{h}.json").write_text(json.dumps(_r15(h)), encoding="utf-8")
    monkeypatch.setattr(S, "FIX", d)
    return d


def test_r15_imitation_is_effective_and_boevoy_manifests_untouched(r15_live):
    """Имитация действует (иначе тесты ниже ничего не доказывают) и не трогает боевые манифесты."""
    for h in HS:
        real = json.loads((FIXDIR / f"FIX_h{h}.json").read_text(encoding="utf-8"))
        assert _sig(S.fix_versions(h)) != _sig(real["versions"])
        assert {(v["series_id"], v["kl"]) for v in S.fix_versions(h) if v["role"] == "exact"} != {(v["series_id"], v["kl"]) for v in real["versions"] if v["role"] == "exact"}
        assert S._live(h)["hybrid"]["id"] == real["hybrid"]["id"] + ".R15" and S._live(h)["release"] == 15
    assert str(S.FIX) != str(FIXDIR) and S._SNAP is None


# ---------------------------------------------------------------- t4map

def _t4map_view() -> dict:
    from models_v2.gl3v.t4map import frames as Fr  # noqa: PLC0415

    def fp(fr):
        return [(len(f), int(pd.util.hash_pandas_object(f, index=False).sum() % (2 ** 61))) for f in fr]

    jobs = {"hyb5": lambda: [Fr.hybrid_dev(5)], "hyb22": lambda: [Fr.hybrid_dev(22)], "lgb5": lambda: Fr.opponent_frames("LightGBM", 5),
            "xgb5": lambda: Fr.opponent_frames("XGBoost", 5), "hj22": lambda: Fr.opponent_frames("HAR-J", 22)}
    out = {}
    for k, fn in jobs.items():
        try:
            out[k] = fp(fn())
        except (Exception, SystemExit) as e:  # noqa: BLE001 — отказ тоже «иной результат»
            out[k] = ("EXC", type(e).__name__)
    return out


@pytest.fixture(scope="module")
def t4map_base() -> dict:
    v = _t4map_view()
    assert all(isinstance(x, list) for x in v.values()), v
    return v


def test_t4map_frames_unchanged_after_r15(r15_live, t4map_base):
    assert _t4map_view() == t4map_base


def test_t4map_mutant_reading_live_is_caught(r15_live, t4map_base, monkeypatch):
    """Мутант: `frames` снова читает живой манифест (`fixrel.load/snapshot` → живые) — под имитацией R15 кадры иные или отказ."""
    from models_v2.gl3v.t4map import frames as Fr  # noqa: PLC0415
    monkeypatch.setattr(Fr, "fixrel", types.SimpleNamespace(load=lambda h, *a, **k: S._live(h), snapshot=lambda *a, **k: S.take_snapshot()))
    assert _t4map_view() != t4map_base


def test_t4map_input_pins_are_archive_and_hold(r15_live, monkeypatch):
    """Пины входов R12 — sha архива (не живого): сверка зелёная при любом живом манифесте; мутант «пин на живой файл» краснеет под имитацией R15."""
    from models_v2.gl3v.t4map import inputs as In  # noqa: PLC0415
    assert In.sha_problems() == [] and not [k for k in In.INPUTS if "FIX_h" in k and "arhiv" not in k]
    live_pins = {k.replace("arhiv/", "").replace("_ac7437be", ""): v for k, v in In.INPUTS.items()}
    assert len(In.sha_problems(table=live_pins)) >= 2, "мутант (пин на живой FIX_h*.json) не пойман"


# ---------------------------------------------------------------- C6 / C7 / C8: проводка

def _arch(tmp_path, monkeypatch) -> str:
    d = tmp_path / "arhiv"
    d.mkdir()
    for h in HS:
        v = {"h": h, "model": "M", "role": "exact", "series_id": f"ARCH.{h}", "kl": "KL1", "recommended": False, "n_inputs": 3, "series": {}, "numbers": {"m17_dev": 0.5}}
        (d / f"FIX_h{h}_r15t.json").write_text(json.dumps({"release": 7, "commit": "c0ffee00", "versions": [v]}), encoding="utf-8")
    monkeypatch.setattr(FX, "ARH", d)
    return FX.sha_of(FX.archive_paths("r15t"))


def _spy(seen):
    def look():
        seen["snap"] = S._SNAP
        seen["ids"] = {h: [v["series_id"] for v in S.fix_versions(h)] for h in HS}
    return look


def _wire(pkg: str, tmp_path, monkeypatch):
    """(модуль, seen, rec): отчёт записан при выпуске `rec` (архив), живой sha иной; тяжёлые расчёты — заглушки, фиксирующие видимый манифест."""
    rec, seen = _arch(tmp_path, monkeypatch), {}
    doc = tmp_path / "doc"
    doc.mkdir()
    if pkg == "t4c8":
        mod = importlib.import_module("models_v2.gl3v.t4c8.rep_full")
        monkeypatch.setattr(mod, "series_of", lambda h, *a: None)
        monkeypatch.setattr(mod, "stat_rows", lambda: (_spy(seen)(), [])[1])
        monkeypatch.setattr(mod, "stat_table", lambda rs: pd.DataFrame({"x": [1]}))
        monkeypatch.setattr(mod, "md_of", lambda sts, tls, srs, fsha: f"FIX на момент записи: sha {fsha}.\n")
        monkeypatch.setattr(mod, "_csv", lambda tls, sts: {"C8_FULL_STATS.csv": "x\n1\n"})
        (doc / "C8_FULL_STATS.csv").write_text("x\n1\n", encoding="utf-8")
        (doc / "C8_FULL.md").write_text(f"FIX на момент записи: sha {rec}.\n", encoding="utf-8")
    else:
        mod = importlib.import_module(f"models_v2.gl3v.{pkg}.rep_cmp")
        monkeypatch.setattr(mod, "rows", lambda: (_spy(seen)(), [dict(h=5, model="m", kind="точная", p1=0.5, p_boot=0.4)])[1])
        monkeypatch.setattr(mod, "fix_sha", lambda: rec)
        for n, t in mod.outputs(check=False).items():
            (doc / n).write_text(t, encoding="utf-8")
        seen.clear()
    monkeypatch.setattr(mod, "DOC", doc)
    monkeypatch.setattr(mod, "fix_sha", lambda: "newfix")
    return mod, seen, rec


PKGS = ["t4c6", "t4c7", "t4c8"]
ARCH_IDS = {1: ["ARCH.1"], 5: ["ARCH.5"], 22: ["ARCH.22"]}


@pytest.mark.parametrize("pkg", PKGS)
def test_closed_check_sees_release_archive_not_live(pkg, r15_live, tmp_path, monkeypatch):
    mod, seen, rec = _wire(pkg, tmp_path, monkeypatch)
    out = mod.outputs(check=True)
    assert seen["ids"] == ARCH_IDS and seen["snap"] is not None and S._SNAP is None
    assert any(f"sha {rec}" in t for t in out.values()) and not any("newfix" in t for t in out.values())


@pytest.mark.parametrize("pkg", PKGS)
@pytest.mark.parametrize("mutant", ["resolve_live", "no_snapshot", "snapshot_live"])
def test_closed_check_mutants_reading_live_are_caught(pkg, mutant, r15_live, tmp_path, monkeypatch):
    """Мутанты «модуль снова читает живой манифест»: выпуск = живые пути / снимок пуст / снимок из `take_snapshot`. Предикат честной версии (`ids == архив`) ложен."""
    mod, seen, _ = _wire(pkg, tmp_path, monkeypatch)
    if mutant == "resolve_live":
        monkeypatch.setattr(mod.FX, "resolve", lambda sha: FX.live_paths())
    elif mutant == "no_snapshot":
        monkeypatch.setattr(mod.S, "use_snapshot", lambda snap: contextlib.nullcontext())
    else:
        monkeypatch.setattr(mod.FX, "snapshot_of", lambda paths: S.take_snapshot())
    mod.outputs(check=True)
    assert seen["ids"] != ARCH_IDS and seen["ids"][5] == [v["series_id"] for v in S.fix_versions(5)]


@pytest.mark.parametrize("pkg", PKGS)
def test_closed_check_refuses_without_release_archive(pkg, r15_live, tmp_path, monkeypatch):
    mod, _, _ = _wire(pkg, tmp_path, monkeypatch)
    (tmp_path / "empty").mkdir()
    monkeypatch.setattr(FX, "ARH", tmp_path / "empty")
    with pytest.raises(FX.FixNotFound):
        mod.outputs(check=True)


# ---------------------------------------------------------------- K1U: проводка

def _k1u(monkeypatch):
    mod = importlib.import_module("models_v2.gl3v.t4k1u.rep")
    seen = {}

    def compute_stub():
        seen["sig"] = {h: _sig(S.fix_versions(h)) for h in HS}
        return {"ok": 1}

    monkeypatch.setattr(mod, "_compute", compute_stub)
    return mod, seen


def test_k1u_compute_sees_r13_archive_not_live(r15_live, monkeypatch):
    mod, seen = _k1u(monkeypatch)
    assert mod.RG.FIX_REL == "9010324d" and mod.compute() == {"ok": 1}
    want = fixrel.snapshot("9010324d", release=13)
    assert seen["sig"] == {h: _sig(want[str(h)]["versions"]) for h in HS} and S._SNAP is None
    assert seen["sig"][5] != _sig(S.fix_versions(5)), "и это не живой манифест имитации R15"


@pytest.mark.parametrize("mutant", ["snapshot_live", "no_snapshot"])
def test_k1u_mutants_reading_live_are_caught(mutant, r15_live, monkeypatch):
    """Мутанты: `fixrel.snapshot` заменён живым `take_snapshot`; `use_snapshot` пуст. Расчёт видит живой манифест: предикат «видит R13» ложен."""
    mod, seen = _k1u(monkeypatch)
    want = {h: _sig(fixrel.snapshot("9010324d", release=13)[str(h)]["versions"]) for h in HS}
    if mutant == "snapshot_live":
        monkeypatch.setattr(mod, "fixrel", types.SimpleNamespace(snapshot=lambda *a, **k: S.take_snapshot()))
    else:
        monkeypatch.setattr(mod.SR, "use_snapshot", lambda snap: contextlib.nullcontext())
    mod.compute()
    assert seen["sig"] != want and seen["sig"] == {h: _sig(S.fix_versions(h)) for h in HS}


# ---------------------------------------------------------------- настоящие данные: выход равен записанному

@pytest.mark.parametrize("pkg", PKGS)
def test_real_closed_reports_equal_stored_under_r15(pkg, r15_live):
    """Настоящие данные: `--check` пересчитывает под архивом выпуска (живой — имитация R15) и получает ровно записанные файлы (побитно)."""
    mod = importlib.import_module("models_v2.gl3v.t4c8.rep_full" if pkg == "t4c8" else f"models_v2.gl3v.{pkg}.rep_cmp")
    out = mod.outputs(check=True)
    assert out
    for n, t in out.items():
        assert (mod.DOC / n).read_text(encoding="utf-8") == t, f"{pkg}: {n} расходится с записанным"


@pytest.mark.parametrize("pkg", PKGS)
def test_real_closed_reports_mutant_without_snapshot_differs_from_stored(pkg, r15_live, monkeypatch):
    """Мутант на настоящих данных: пересчёт без снимка (под имитацией R15) даёт иные числа или отказ — детектор «равно записанному» это ловит."""
    mod = importlib.import_module("models_v2.gl3v.t4c8.rep_full" if pkg == "t4c8" else f"models_v2.gl3v.{pkg}.rep_cmp")
    monkeypatch.setattr(mod.S, "use_snapshot", lambda snap: contextlib.nullcontext())
    try:
        out = mod.outputs(check=True)
    except (Exception, SystemExit) as e:  # noqa: BLE001 — отказ тоже «не равно»
        print(f"{pkg}: мутант без снимка → отказ {type(e).__name__}: {str(e)[:100]}")
        return
    bad = [n for n, t in out.items() if (mod.DOC / n).read_text(encoding="utf-8") != t]
    print(f"{pkg}: мутант без снимка → расходятся {bad}")
    assert bad


def test_real_k1u_report_equals_stored_under_r15(r15_live):
    mod = importlib.import_module("models_v2.gl3v.t4k1u.rep")
    built = mod.build(mod.compute())
    assert built
    for n, t in built.items():
        assert (mod.OUT / n).read_text(encoding="utf-8") == t, f"K1U: {n} расходится с пересчётом под R13"


def test_real_k1u_mutant_without_snapshot_differs_from_stored(r15_live, monkeypatch):
    mod = importlib.import_module("models_v2.gl3v.t4k1u.rep")
    monkeypatch.setattr(mod.SR, "use_snapshot", lambda snap: contextlib.nullcontext())
    try:
        built = mod.build(mod.compute())
    except (Exception, SystemExit) as e:  # noqa: BLE001 — отказ тоже «не равно»
        print(f"K1U: мутант без снимка → отказ {type(e).__name__}: {str(e)[:100]}")
        return
    bad = [n for n, t in built.items() if (mod.OUT / n).read_text(encoding="utf-8") != t]
    print(f"K1U: мутант без снимка → расходятся {bad}")
    assert bad


# ---------------------------------------------------------------- не переведено на R15: xfail(strict)

def _k1_seen(monkeypatch, wrap=None) -> tuple:
    """(какие версии видит `FR.base_frames` внутри `inp.model_frames`, ожидаемые версии R13); `wrap` — модель правки плана R15 п. 2а (вызов под снимком)."""
    from models_v2.gl3v.t4k1 import inp  # noqa: PLC0415
    seen = {}

    def base_frames(h, model, scope, which):
        seen[h] = _sig(S.fix_versions(h))
        return [], "x"

    monkeypatch.setattr(inp.FR, "base_frames", base_frames)
    key = pd.DataFrame({"date": pd.to_datetime([]), "ticker": [], "y": []})
    call = inp.model_frames if wrap is None else wrap(inp.model_frames)
    for h in HS:
        call(h, "HARJ", key, "dev")
    return seen, {h: _sig(fixrel.snapshot("9010324d", release=13)[str(h)]["versions"]) for h in HS}


@pytest.mark.xfail(strict=True, reason=R15_REASON)
def test_k1_inp_model_frames_sees_r13_archive_not_live(r15_live, monkeypatch):
    """`t4k1.inp.model_frames` (K1, K1s, K1U: расчёт) выбирает версии модели из манифеста R13, не из живого: сейчас под R15 молча берёт живой."""
    seen, want = _k1_seen(monkeypatch)
    assert seen == want


def test_k1_property_is_satisfiable_by_plan_r15_step_a_model(r15_live, monkeypatch):
    """Модель правки плана п. 2а (вызов `FR.base_frames` под `use_snapshot(fixrel.snapshot("9010324d", release=13))`): свойство выше выполняется, значит xfail станет зелёным после шага R15,
    а различающая способность — настоящая (без обёртки видит живой имитации R15)."""
    def wrap(f):
        def g(*a, **k):
            with S.use_snapshot(fixrel.snapshot("9010324d", release=13)):
                return f(*a, **k)
        return g

    seen, want = _k1_seen(monkeypatch, wrap)
    assert seen == want
    seen0, want0 = _k1_seen(monkeypatch)
    assert seen0 != want0


@pytest.mark.xfail(strict=True, reason=R15_REASON)
def test_c7_inputs_live_versions_come_from_pin_archive(r15_live, monkeypatch):
    """`t4c7.inputs.live_versions` (проверка ядра C7: `NotFrozen`, `NoJumpBlock`) читает манифест выпуска PIN (архив `5f5e6188`, коммит `fa467fc5`), не живой."""
    from models_v2.gl3v.t4c7 import inputs  # noqa: PLC0415
    monkeypatch.setattr(inputs, "FIX", r15_live)
    for h in HS:
        assert inputs.live_versions(h) == fixrel.load(h, "5f5e6188", commit="fa467fc5")["versions"]
