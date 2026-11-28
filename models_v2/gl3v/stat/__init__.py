"""Статистика главы 3 (Ж-314, лист Р4-STAT): D_t по М17, DM, бутстрап, Холм, не меньшая эффективность. Карточка — `docs/otchety/gl3v/STAT/STAT_CARD.md`."""
from .boot import boot_m17, ni_upper  # noqa: F401
from .core import dm_m17  # noqa: F401
from .family import holm_family, status  # noqa: F401
