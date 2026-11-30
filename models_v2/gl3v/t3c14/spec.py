"""T3, цикл C14 (Р7-L14), LightGBM h = 1: межгоризонтные признаки и состав групп. Ступени, пути, ключи (Д5), регистрация до счёта.

Карточка `docs/otchety/gl3v/T3/C14/CARD.md`. Основа — `T3c2.RG4` (K1p в ряду; `T3/C2/chain_h1.json`: mix_nan, P-деление, годовые HP, ES по блоку Y−1, три зерна).
Ступень меняет только перечисленное: набор признаков (23 собственных / 15 входов h5), добавленные столбцы g5 = ln f5 и g22 = ln f22 (собственные прогнозы LightGBM других горизонтов),
год Y−1 в обучении (TR). Закрытые модули `t3.*`, `t3c3.fit`, `t3c5.fit`, `t3c12.*`, `t3c13.fit`, `kal.*`, `t2s4.*` только импортируются. После регистрации spec/fit/cal/chain не правятся.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from models_v2.gl3v.common import data, reestr, wf
from models_v2.gl3v.t2s4 import reg
from models_v2.gl3v.t3 import core, eng, keys

ROOT = core.ROOT
DOC, OUT = ROOT / "docs/otchety/gl3v/T3/C14", core.OUT
CARD, DECISIONS = DOC / "CARD.md", DOC / "C14_DECISIONS.json"
CHAIN1 = ROOT / "docs/otchety/gl3v/T3/C2/chain_h1.json"
PREFIX, CYCLE, H, GOAL = "T3c14", "C14", 1, 0.370
SEEDS, CTRL_SEED, N_PERM = (42, 43, 44), 42, 19
SCOPES = {"dev": wf.STEPS["dev"], "full": tuple(y for y in wf.STEPS["full"] if y <= 2025)}  # ряды h5 и h22 с g кончаются 2025: шаг 2026 не считается (карточка, разд. 5)
BASE = {"dev": "T3c2.RG4", "full": "T3c5.RG4f.full"}  # ряды основы по зёрнам (h1, K1p); итог full — `T3c5.F2f.full` (геом. среднее)
F2F_FULL = "T3c5.F2f.full"
H5_FILES = {"dev": OUT / "T3S3.h5.S1.h5.s42.parquet", "full": OUT / "T3S3.h5.S1.full.h5.s42.parquet"}  # прогноз h5 (КЛ0): dev 2017–2021, добавка 2022–2025
H5_META = {"dev": OUT / "T3S3.h5.S1.h5.s42.json", "full": OUT / "T3S3.h5.S1.full.h5.s42.json"}
G22_STEM = {"dev": "T3c3.NOES", "full": "T3c3.NOES.full"}  # прогноз h22 по зёрнам 42–44: dev 2017–2021 (до 2021-11-30), full 2017–2025
CALS = ("K1p", "KL1", "KL2", "KL3", "KL4", "KL6", "KL6b")  # простое → сложное (карточка, разд. 5)
OWN15 = ("rv", "rsv_pos", "rsv_neg", "rv_morning", "rv_midday", "rv_evening", "jump", "rv_d", "rv_w", "rv_2w", "rv_m", "rv_q", "jump_lag1", "jump_lag5", "jump_lag22")
N_OWN = 23
EPS = 1e-10
FEATS = ("all", "own", "own15")
# id → (признаки, добавленные столбцы, год Y−1 в обучении, родитель TR, текст)
STAGES = {
    "F23": ("own", (), False, None, "RG4 на 23 собственных признаках"),
    "F15": ("own15", (), False, None, "RG4 на 15 входах h5 `T3S4.h5.S1`"),
    "G5": ("all", ("g5",), False, None, "RG4 (234) + ln прогноза LightGBM h5 (g5)"),
    "G22": ("all", ("g22",), False, None, "RG4 (234) + ln прогноза LightGBM h22 (g22)"),
    "G522": ("all", ("g5", "g22"), False, None, "RG4 (234) + g5 и g22"),
    "TRF23": ("own", (), True, "F23", "F23 + год Y−1 в обучении (финальная модель на всех закрытых парах)"),
    "TRF15": ("own15", (), True, "F15", "F15 + год Y−1 в обучении"),
    "TRG5": ("all", ("g5",), True, "G5", "G5 + год Y−1 в обучении"),
    "TRG22": ("all", ("g22",), True, "G22", "G22 + год Y−1 в обучении"),
    "TRG522": ("all", ("g5", "g22"), True, "G522", "G522 + год Y−1 в обучении"),
}
FIRST = ("F23", "F15", "G5", "G22")  # безусловные ступени
ORDER = FIRST + ("G522", "TRF23", "TRF15", "TRG5", "TRG22", "TRG522")
SOURCES = FIRST + ("G522",)  # кандидаты в родители TR


@dataclass(frozen=True)
class Cfg:
    feats: str
    extra: tuple
    refit: bool
    seeds: tuple


def cfg_of(k: str) -> Cfg:
    feats, extra, refit = STAGES[k][:3]
    assert feats in FEATS
    return Cfg(feats, extra, refit, SEEDS)


def own_names(cols: list, feats: str) -> list:
    """Индексы столбцов матрицы основы для набора: all — все 234; own — 23 собственных; own15 — 15 входов h5. Порядок — как в матрице."""
    if feats == "all":
        return list(range(len(cols)))
    assert len(data.OWN_FEATURES) == N_OWN, "собственных признаков не 23"
    names = set(data.OWN_FEATURES if feats == "own" else OWN15)
    idx = [i for i, c in enumerate(cols) if c in names]
    assert len(idx) == len(names) == (N_OWN if feats == "own" else len(OWN15)),f"в матрице найдено {len(idx)} из {len(names)} признаков набора {feats}"
    return idx


def stem(k: str, scope: str, seed: int, perm: bool = False) -> str:
    return f"{PREFIX}.{k}" + (".perm" if perm else "") + (".full" if scope == "full" else "") + f".h{H}.s{seed}"


def files(k: str, scope: str, seeds: tuple = SEEDS, perm: bool = False) -> list:
    return [OUT / f"{stem(k, scope, s, perm)}.parquet" for s in seeds]


def es_files(k: str, scope: str, seeds: tuple = SEEDS, perm: bool = False) -> list:
    return [OUT / f"{stem(k, scope, s, perm).replace(f'.h{H}.', f'.h{H}.es.')}.parquet" for s in seeds]


def meta_path(k: str, scope: str, seed: int, perm: bool = False) -> Path:
    return OUT / f"{stem(k, scope, seed, perm)}.json"


def label(k: str) -> str:
    return f"{PREFIX}.{k}"


def base_files(scope: str = "dev") -> list:
    return [OUT / f"{BASE[scope]}.h{H}.s{s}.parquet" for s in SEEDS]


def g22_files(scope: str) -> list:
    return [OUT / f"{G22_STEM[scope]}.h22.s{s}.parquet" for s in SEEDS]


def g22_meta(scope: str) -> list:
    return [OUT / f"{G22_STEM[scope]}.h22.s{s}.json" for s in SEEDS]


def code_files() -> list:
    d = Path(__file__).parent
    return [d / "spec.py", d / "fit.py", d / "cal.py", d / "chain.py"]


def code_sha() -> str:
    from models_v2.gl3v.t3 import c2core, post
    from models_v2.gl3v.t3c5 import fit as f5
    from models_v2.gl3v.t3c12 import cal as c12cal, fit as f12
    from models_v2.gl3v.t3c13 import fit as f13
    return reg.sha_obj([reg.sha_files(code_files()), eng.code_sha(eng.__file__, core.__file__, post.__file__, c2core.__file__, f5.__file__, f12.__file__, f13.__file__, c12cal.__file__)])


def cal_code_sha() -> str:
    from models_v2.gl3v.kal import spec as kspec
    return reg.sha_obj([kspec.files_sha(("pit.py", "spec.py", "calc.py", "evalu.py")), reg.sha_files(code_files())])


def g_sha(extra: tuple, scope: str) -> dict:
    """Хэши рядов g, которые читает ступень (Д5); ступень без g — пусто."""
    out = {}
    if "g5" in extra:
        out["h5"] = {s: reg.sha_files([H5_FILES[s]]) for s in H5_FILES if s == "dev" or scope == "full"}
    if "g22" in extra:
        out["h22"] = reg.sha_files(g22_files("dev" if scope == "dev" else "full"))
    return out


def params_sha(k: str, cfg: Cfg, scope: str = "dev") -> str:
    """Ключ ряда (Д5): id, полная конфигурация, спецификация основы, область и шаги, sha карточки и данных, ряды g, параметры json h1, число N_OWN и набор OWN15."""
    from models_v2.gl3v.t3c14 import fit
    return reg.sha_obj({"id": k, "cfg": asdict(cfg), "spec": fit.spec_of(scope), "scope": scope, "years": SCOPES[scope], "card": reg.sha_files([CARD]), "data": keys.data_sha(),
                        "g": g_sha(cfg.extra, scope), "params": core.load_params(H), "own15": OWN15, "parent": STAGES[k][3]})


def cal_params_sha(k: str, cfg: Cfg, v: str) -> str:
    return reg.sha_obj({"series": label(k), "variant": v, "rule": "(24)", "h": H, "params": params_sha(k, cfg)})


def _reg_rows(rows: list) -> int:
    n, have = 0, reg.have(H)
    for i, sc, c, p, note in rows:
        if i not in have:
            reestr.register(i, "T3", CYCLE, sc, c, p, note, h=H)
            n += 1
    return n


def register(k: str, cfg: Cfg) -> int:
    """До счёта: карточка (при первой), ряд dev и семь калибровочных пар ступени. Повтор — не ошибка."""
    cs = reg.sha_files([CARD])
    rows = [(f"{PREFIX}.CARD", "dev", cs, cs, f"карточка `{CARD.name}`; не конфигурация"), (label(k), "dev", code_sha(), params_sha(k, cfg), STAGES[k][4] + "; dev 2017–2021, h1")]
    rows += [(f"{label(k)}.{v}", "dev", cal_code_sha(), cal_params_sha(k, cfg, v), f"калибровка {v} на собственном ряде {label(k)} (37)") for v in CALS]
    return _reg_rows(rows)


def register_control(k: str, cfg: Cfg) -> int:
    return _reg_rows([(f"{label(k)}.perm", "dev", code_sha(), reg.sha_obj([params_sha(k, cfg), "perm"]), f"контроль к2: добавленные столбцы блочно переставлены ({k}); dev")])


def register_full(k: str, cfg: Cfg) -> int:
    return _reg_rows([(f"{label(k)}.full", "full", code_sha(), params_sha(k, cfg, "full"), f"full 2017–2025 принятой ступени {k}; не выбор (70)")])


def registered(k: str, cfg: Cfg, scope: str = "dev", suffix: str = "") -> None:
    i = (k if scope == "dev" else f"{k}.full") + suffix
    p = params_sha(k, cfg, scope) if not suffix else reg.sha_obj([params_sha(k, cfg, scope), suffix.lstrip(".")])
    reg.registered(PREFIX, i, H, p, code_sha())
