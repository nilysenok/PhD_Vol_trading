# Источники к `PRAVILO_FILTRA.md`

Дата обращения ко всем адресам: 04.12.2026. Статус: справка, разработка. Код и данные проекта не менялись.

Способ чтения: PDF скачаны `curl`, текст извлечён внешними конвертерами (r.jina.ai, markdown.new) — это автоматическое извлечение; цитаты в `PRAVILO_FILTRA.md` взяты из него, переносы строк и дефисы переноса убраны. Страницы — по колонтитулам издания, где они есть.

| работа | что открылось | URL | нашлось про фильтр |
|---|---|---|---|
| Bollerslev, Patton, Quaedvlieg (2016), JoE 192(1), 1–18 | издательская вёрстка JoE, 18 с. | https://public.econ.duke.edu/~ap172/BPQ_Exploiting_Errors_JoE_2016.pdf (то же: https://public.econ.duke.edu/~boller/Published_Papers/joe_16.pdf) | сноска 17, с. 9, раздел 3.3 — цитата дословно в `PRAVILO_FILTRA.md` |
| то же, онлайн-приложение | текст, 10 КБ | https://public.econ.duke.edu/~ap172/BPQ_Exploiting_Errors_sep15_APPENDIX.pdf | слов «insanity», «filter» нет |
| Swanson, White (1995), JBES 13(3) | **рабочая версия** «February 1993, revised: October 1994» (копия сайта автора в Wayback) | http://web.archive.org/web/2012id_/http://econweb.rutgers.edu/nswanson/papers/Selec3.pdf | раздел 4, с. 13 — введение «insanity filter»; журнальная версия не открывалась |
| Swanson, White (1997), REStat 79(4) | рабочая версия «March 1995», 39 с. | https://econwpa.ub.uni-muenchen.de/econ-wp/mac/papers/9503/9503004.pdf | раздел 4: фильтр из (1995) в этой работе не используется |
| то же | ревизия «April 1996» | http://web.archive.org/web/2012id_/http://econweb.rutgers.edu/nswanson/papers/modsel.pdf | поиск «insanity», «wild», «overfit», «unreasonable» — нет |
| Swanson, White (1997), IJF 13(4) — работа, на которую ссылается BPQ | черновик «March 1997» (PostScript, текст из строк `show`) | http://web.archive.org/web/2012id_/http://econweb.rutgers.edu/nswanson/papers/selijf2.ps | поиск «insanity», «ignorance», «craz», «wild», «filter» (с лигатурой fi) — нет; скан `selijf2all.pdf` без текстового слоя — не читался |
| Patton, Sheppard (2015), REStat 97(3), 683–697 | издательская вёрстка, 15 с. | https://public.econ.duke.edu/~ap172/Patton_Sheppard_REStat_2015.pdf | с. 694: подрезка до минимума реализаций окна, только снизу |
| Clements, Preve (2021), JBF 133, 106285 | рабочая версия NCER WP 120 (2019) | http://web.archive.org/web/2020id_/http://www.ncer.edu.au/papers/documents/WP120.pdf | раздел 3.2, с. 11: «Following Bollerslev et al. (2016), a simple “insanity filter” is applied to all forecasts, see Swanson and White (1995)»; определение не повторено |
| Bollerslev, Hood, Huss, Pedersen (2018), RFS 31(7) | издательская вёрстка, 45 с. | https://public.econ.duke.edu/~boller/Published_Papers/rfs_18.pdf | поиск «insanity», «outside the range», «unconditional mean», «implausib», «winsor» — нет |
| Bollerslev, Patton, Quaedvlieg (2018), JoE (многомерный HARQ) | текст | https://public.econ.duke.edu/~ap172/BPQ_MV_HARQ_2018_JoE.pdf | поиск «insanity», «outside the range» — нет (слово «filter» — только EWMA) |

# Не открылось или не сверено

- Журнальные тексты: Swanson, White (1995) JBES; (1997) REStat; (1997) IJF; Clements, Preve (2021) JBF — только рабочие/черновые версии или ничего. Совпадение рабочей и журнальной формулировок **не подтверждено**.
- Выходные данные Swanson–White (тома и страницы JBES, IJF) — по памяти, не сверены; REStat — также по памяти, DOI 10.1162/003465397557123 взят из OpenAlex.
- SSRN, ScienceDirect, OUP (academic.oup.com), researchgate — отдали 403 / проверку браузера; текст не открылся.
- «Текст не открылся» для ранее названных в задании Swanson–White (1995, 1997) как журнальных версий: сказано выше; BPQ ссылается именно на IJF (1997), где в открытом черновике слов фильтра нет.
- Для BPQ недельные и месячные прогнозы (раздел 3.5): применяется ли фильтр, статья не говорит; для Bollerslev et al. (2018 RFS) отсутствие фильтра — по поиску слов, не по чтению целиком.
- Первичные тексты в `/tmp/filtr_src/` (вне репозитория, временные).
