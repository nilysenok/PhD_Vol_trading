**Вывод: правило проекта совпадает с BPQ (2016) по существу, но не дословно; с Swanson–White (1995) — только по идее («безумный» прогноз заменяется «незнанием»), по форме расходится.** Расхождения с BPQ: (1) шкала — проект сравнивает в шкале формы (корень), BPQ — в единицах RV; (2) замена в корне даёт F = (среднее √RV)², а не среднее RV; (3) у ln-формы фильтра нет, в BPQ логарифмических моделей нет вовсе; (4) границы проекта фиксированы на якорь (год), у BPQ — пересчитываются ежедневно с окном оценки. Swanson–White: фильтр односторонний (только «выше максимума изменения»), в изменениях ставки, только для нейросетей, заменитель — прогноз модели с одной константой.

Статус: справка, разработка; без чисел теста. Проверено 04.12.2026 (все обращения к сети — эта дата). Код и данные проекта не менялись. Источники и что не открылось — `ISTOCHNIKI.md`.

# 1. Правило проекта («как в карточке») — что именно

- Карточка: `docs/plany/harj/LESTNICA_KRUG3.md:77` — «Прогноз в шкале формы вне [min, max] цели обучения **своей бумаги и своего якоря** (уже без дефектных пар) или не конечный заменяется средним этой цели. Число замен по бумаге и году пишется в выход. У ln-ступеней фильтра нет. После счёта правило не меняется.»
- Код: `models_v2/gl3v/harj_k3/k3_dvizhok.py:126-128` (`filt`) → `models_v2/gl3v/harj_h1/calc.py:80-84` (`filter_levels`): `bad = ~isfinite(yhat) | (yhat < lo) | (yhat > hi)`; замена `mean`; границы строгие, то есть значения ровно `lo`/`hi` остаются. Вызов по бумаге: `k3_dvizhok.py:142` (`yt[i].min()`, `.max()`, `.mean()` по обучающим строкам бумаги `i`); для `form == "ln"` не вызывается (`:141`, `:149`).
- Шкала формы: `target_form` (`k3_dvizhok.py:67-69`): `lvl` — RV, `sqrt` — √RV, `ln` — ln(RV+EPS); обратно `to_f` (`:72-74`): для `sqrt` F = ŷ². Значит замена в корне даёт F = (mean √RV)². Выбранная версия `K5.k1-N-W6` — корневая форма (`ITOG/ryady/README.md`, строка «Спецификация»).
- Расхождение код / карточка, не относящееся к выбранной версии: в ветке пула (`_fit_pool`, `k3_dvizhok.py:150`) границы и среднее берутся по всему пулу обучения, а не по бумаге (в карточке — «своей бумаги»; тест T10 карточки ловит именно «границы по всем бумагам»). Режим по умолчанию в `forecast` — `mode="ticker"` (`:154`), ветка по бумаге. Какая ветка вызвана в других ступенях круга 3, не проверялось.
- Явной проверки «ŷ ≤ 0» в коде нет; при min цели > 0 её заменяет условие `ŷ < lo`. Что min цели > 0 на всех бумагах и якорях, мной не проверялось. README рядов (`ITOG/ryady/README.md`, таблица, строка `repl`) называет «ŷ ≤ 0» заменой.
- Факты применения (`docs/plany/harj/ITOG/ITOG.md`, раздел 4; `ITOG/FILTR_ZAMENY.csv`): замен на full — h1 46, h5 27, h22 5; на dev — 0 при всех h.

# 2. Дословные цитаты

Тексты извлечены автоматически из PDF; переносы строк и дефисы переноса убраны, слова не менялись. Страницы — по колонтитулам изданий там, где они есть.

**BPQ (2016)** — T. Bollerslev, A. J. Patton, R. Quaedvlieg, «Exploiting the errors: A simple approach for improved volatility forecasting», *Journal of Econometrics* 192(1), 1–18. Раздел 3.3 «Out-of-sample forecast results», **сноска 17, с. 9** (сноска привязана к описанию табл. 4 и дневных прогнозов HAR-семейства):

> «17 Due to the estimation errors in RQ, the HARQ models may on are occasions produce implausibly large or small forecasts. Thus, to make our forecast analysis more realistic, we apply an “insanity filter” to the forecasts; see, e.g., Swanson and White (1997). If a forecast is outside the range of values of the target variable observed in the estimation period, the forecast is replaced by the unconditional mean over that period: “insanity” is replaced by “ignorance”. This same filter is applied to all of the benchmark models. In practice this trims fewer than 0.1% of the forecasts for any of the series, and none for many.»

(«may on are occasions» — опечатка в тексте издания, оставлена как есть.) URL: https://public.econ.duke.edu/~ap172/BPQ_Exploiting_Errors_JoE_2016.pdf (издательская вёрстка JoE 192 (2016) 1–18, не препринт); дата обращения 04.12.2026.
Там же, рядом (с. 9, тот же раздел): «The forecast are based on re-estimating the parameters of the different models each day with a fixed length Rolling Window (RW) comprised of the previous 1000 days, as well as an Increasing Window (IW) using all of the available observations.» Модели HAR-семейства (AR, HAR, HAR-J, CHAR, SHAR, ARQ, HARQ, HARQ-F) заданы в уровнях RV (раздел 2.3, уравнения HAR/HARQ; в статье нет логарифмических моделей), потери MSE и QLIKE считаются по прогнозу F в уровнях (раздел 2.4, определения MSE и QLIKE; раздел 3.3). Для недельных и месячных прогнозов (раздел 3.5) слова «filter» / «insanity» в тексте нет — применяется ли фильтр там, статья не говорит.

**Swanson, White (1995, JBES)** — «A Model-Selection Approach to Assessing the Information in the Term Structure Using Linear Models and Artificial Neural Networks», *Journal of Business & Economic Statistics* 13(3), 265–275 (выходные данные — по памяти, с журнала не сверены). Открыта **рабочая версия «February 1993, revised: October 1994»**, раздел 4 «Estimation and Model Selection Procedures», с. 13 рабочей версии. Это первое найденное место, где введён «insanity filter»:

> «Interestingly, even this fairly conservative procedure did not entirely eliminate the tendency for the neural network model to overfit, as evidenced by occasional totally wild one-step forecasts from network models that fit very nicely in sample. Accordingly, we impose a simple “insanity filter” on the network forecasts: if a one-step ahead predicted change exceeds the maximum change observed during the estimation window, then the forecast from Model 1.1 (or Model 2.1) - which includes only a constant - is used instead. Thus, we substitute ignorance for craziness.»

URL (копия Wayback сайта автора): http://web.archive.org/web/2012id_/http://econweb.rutgers.edu/nswanson/papers/Selec3.pdf; дата обращения 04.12.2026. Журнальная версия (JBES 1995) не открывалась: совпадение её текста с рабочей — не подтверждено. Что «Model 1.1 contains only a constant term» — там же, раздел 5 («Recall that Model 1.1 contains only a constant term»); то, что прогноз такой модели есть среднее зависимой переменной (изменения ставки) в окне оценки, — мой вывод из МНК с одной константой, в тексте слова «mean» нет.

**Swanson, White (1997, REStat)** — «A Model Selection Approach to Real-Time Macroeconomic Forecasting Using Linear Models and Artificial Neural Networks», *Review of Economics and Statistics* 79(4), 540–550 (выходные данные — по памяти и DOI 10.1162/003465397557123 из OpenAlex). Открыта рабочая версия «March 1995» (econwpa, 39 с.), раздел 4 «Estimation and Model Selection Procedures»: фильтр здесь **не применяется**, а лишь упомянут как введённый в 1995 г.:

> «Interestingly, in Swanson and White (1995) even this fairly conservative procedure did not entirely eliminate the tendency for the neural network model to overfit, as evidenced there by occasional totally wild 1-step forecasts of interest rate differentials from network models that fit very nicely in-sample. In forecasting the 9 macroeconomic series, however, we have come across no cases where resulting forecasts are unreasonable, so that the “insanity filter” placed on the network forecasts in Swanson and White (1995) is not used in our current analysis, …»

URL: https://econwpa.ub.uni-muenchen.de/econ-wp/mac/papers/9503/9503004.pdf; 04.12.2026. В ревизии «April 1996» (http://web.archive.org/web/2012id_/http://econweb.rutgers.edu/nswanson/papers/modsel.pdf) поиск по словам «insanity», «wild», «overfit», «unreasonable» ничего не нашёл — абзаца там нет. Журнальный текст REStat 1997 не открывался.

**Swanson, White (1997, IJF)** — «Forecasting economic time series using flexible versus fixed specification and linear versus nonlinear econometric models», *International Journal of Forecasting* 13(4), 439–461 (страницы — по памяти) — именно на эту работу ссылается BPQ. Открыт черновик «this revision: March 1997» (PostScript с сайта автора, http://web.archive.org/web/2012id_/http://econweb.rutgers.edu/nswanson/papers/selijf2.ps): поиск по словам «insanity», «ignorance», «craz», «wild», «filter» (в т.ч. с лигатурой «fi») по извлечённому тексту **ничего не нашёл**. Вывод: ссылка BPQ на (1997) в открытой версии не подтверждается; первоисточник термина — Swanson, White (1995). Журнальный текст IJF не открывался; скан-версия `selijf2all.pdf` без текстового слоя — не читалась.

**Patton, Sheppard (2015)** — «Good volatility, bad volatility: Signed jumps and the persistence of volatility», *Review of Economics and Statistics* 97(3), 683–697 (издательская вёрстка), с. 693–694 (фраза проходит через разрыв страницы, часть про фильтр — с. 694):

> «No restrictions on the parameters are imposed and forecasts are occasionally negative (approximately .004%), so an “insanity filter” is used to ensure that the forecasts were no smaller than the smallest realization observed in the estimation window.»

URL: https://public.econ.duke.edu/~ap172/Patton_Sheppard_REStat_2015.pdf; 04.12.2026. Это третий вариант: подрезка к нижней границе (не замена средним), только снизу.

**Clements, Preve (2021, JBF; рабочая версия NCER WP 120, 2019)** — «A practical guide to harnessing the HAR volatility model», раздел 3.2 «Out-of-sample results», с. 11 рабочей версии:

> «Following Bollerslev et al. (2016), a simple “insanity filter” is applied to all forecasts, see Swanson and White (1995).»

Определение (диапазон, чем заменяется) не повторено, только ссылка. URL: http://web.archive.org/web/2020id_/http://www.ncer.edu.au/papers/documents/WP120.pdf; 04.12.2026. Журнальный текст JBF 133 (2021) 106285 не открывался.

**Bollerslev, Hood, Huss, Pedersen (2018, RFS)** «Risk everywhere» — открыт текст (https://public.econ.duke.edu/~boller/Published_Papers/rfs_18.pdf, 45 с.): поиск по «insanity», «outside the range», «unconditional mean», «implausib», «winsor» совпадений не дал — фильтра в тексте нет (проверено поиском по словам, не чтением целиком).
**Bollerslev, Patton, Quaedvlieg (2018, JoE)** «Modeling and forecasting (un)reliable realized covariances» (многомерный HARQ) — поиск по «insanity», «outside the range» совпадений не дал.

# 3. Сравнение по признакам

| признак | Swanson–White 1995 (JBES, рабочая версия) | BPQ 2016 (JoE), сноска 17 | Patton–Sheppard 2015 | проект (карточка и код) |
|---|---|---|---|---|
| что сравнивается | предсказанное **изменение** ставки (ANN) | прогноз («the forecast») | прогноз | ŷ — прогноз в шкале формы |
| с каким диапазоном | выше максимума изменения в окне оценки (односторонне) | вне диапазона значений целевой величины («target variable») в периоде оценки (двусторонне) | ниже минимума реализаций в окне оценки (односторонне, снизу) | вне [min, max] цели обучения бумаги и якоря; не конечный (двусторонне) |
| чем заменяется | прогноз модели «только константа» (Model 1.1 / 2.1) — по выводу из МНК это среднее изменения в окне | безусловное среднее за тот же период («unconditional mean over that period») | подрезка до минимума реализаций (не среднее) | среднее цели обучения (в шкале формы) |
| в какой шкале | изменения процентной ставки | уровни RV (HAR-семейство в уровнях, QLIKE в уровнях) | уровни RV (подгонка WLS, дисперсия) | шкала формы: `lvl` — RV, `sqrt` — √RV; `ln` — фильтра нет; F = ŷ² |
| по какой выборке | окно оценки (скользящее) | окно оценки: RW 1000 дней или IW; повторная оценка каждый день, значит границы сдвигаются ежедневно | окно оценки, 1004 наблюдения, обновление ежедневно | обучающие пары бумаги в якоре (год); без дефектных пар; границы одни на весь год прогнозов |
| к каким моделям | только ANN | ко всем, включая HAR («the benchmark models») | в тексте не уточнено (сказано про «the forecasts») | всем `lvl`/`sqrt` ступеням; `ln` — нет |
| доля замен (по тексту) | «occasional» | < 0,1 % по каждому ряду | ≈ 0,004 % отрицательных | h1 0,117 %, h5 0,068 %, h22 0,013 % строк пула full (46, 27, 5 из 39 492) |

Эквивалентность шкал (мой вывод, не из статьи): при ŷ ≥ 0 проверка «ŷ вне [min √RV, max √RV]» совпадает с проверкой «F = ŷ² вне [min RV, max RV]», потому что √ монотонен. Разница — только при ŷ < 0 (проект заменяет, при F = ŷ² в уровнях RV прогноз мог бы остаться в диапазоне) и в значении замены: (mean √RV)² ≤ mean RV (неравенство Йенсена). Сколько из замененных строк проекта (в ITOG: ŷ ≤ 0 — 1 / 0 / 3 на h1 / h5 / h22) остались бы при чтении в уровнях RV, не пересчитывалось.

# 4. ПРАВИЛО ДЛЯ ВСЕХ ЧАТОВ (бустинги, гибрид)

Совпадает с карточкой `LESTNICA_KRUG3.md:77` и кодом `calc.py:80-84`; ничего не добавляет по существу, кроме явных уточнений (помечены «уточнение»). После счёта не менять.

1. **Вход.** ŷ — прогноз модели в шкале формы её цели (до обратного преобразования; `lvl`: RV, `sqrt`: √RV), для каждой строки прогноза бумаги `b` на якоре `a`; `y_tr` — цель обучения этой бумаги на этом якоре в той же шкале, **после исключения дефектных пар**. Если у модели есть только F в единицах RV: для `sqrt` ŷ = √F при F > 0, а F ≤ 0 заменяется сразу (уточнение).
2. **Шкала сравнения** — шкала формы цели; `ln` — фильтра нет.
3. **Границы:** lo = min(y_tr), hi = max(y_tr) этой бумаги на этом якоре (не по пулу, не по всем бумагам, не по строкам оценки); mu = mean(y_tr) там же.
4. **Условие замены:** ŷ не конечен, или ŷ ≤ 0 (уточнение: явно; при lo > 0 включено в «ŷ < lo»), или ŷ < lo, или ŷ > hi (строго; значения ровно lo, hi остаются).
5. **Значение замены:** mu в шкале формы; затем F = ŷ² (`sqrt`) или F = ŷ (`lvl`), то есть для `sqrt` F = mu².
6. **Модель в логарифмах:** фильтра нет (как в карточке; HAR-J-ln проекта — без фильтра). Это расхождение с BPQ, у которых логарифмических моделей нет и вопрос не обсуждается; в статьях правила для ln не найдено. *Предложение, решает владелец:* для ln-моделей не вводить фильтр в этом круге (оставить «как в карточке») и вести строку «без фильтра» как единственную; если фильтр нужен ln-моделям — отдельным решением и предрегистрацией до счёта, в шкале уровней RV (F = exp(ŷ) против [min RV, max RV], замена mean RV).
7. **Обязательные выходы:** (а) ряд прогнозов с булевым флагом `repl` (как `ITOG/ryady`); (б) число замен по бумаге и году, отдельно «выше max / ниже min (ŷ > 0) / ŷ ≤ 0 / не конечен»; (в) рядом строка «без фильтра» — вариант А (замена только ŷ ≤ 0 и не конечных — чтобы потеря была определена) и вариант Б (без замен вообще; где потеря не определена — не считать и написать), как в `ITOG.md`, раздел 4; обе строки — в таблице устойчивости.
8. **Запреты:** не подбирать границы и значение замены по результатам; не менять правило после счёта; не применять к dev иначе, чем к full.

Псевдокод:
```
def filtr(yh, form, y_tr):            # yh: прогнозы бумаги на якоре в шкале формы; y_tr: цель обучения бумаги и якоря
    if form == "ln":                  # фильтра нет
        return yh, np.zeros(len(yh), bool)
    lo, hi, mu = y_tr.min(), y_tr.max(), y_tr.mean()
    bad = ~np.isfinite(yh) | (yh <= 0) | (yh < lo) | (yh > hi)
    yh = np.where(bad, mu, yh)
    return yh, bad                    # bad -> столбец repl
F = yh**2 if form == "sqrt" else yh   # после фильтра
# строки "без фильтра": А — bad = ~isfinite | (yh <= 0); Б — bad = пусто
```

# 5. Оговорка по фактам проекта (без рекомендаций)

- Замены сосредоточены в 2022 г.: h1 — 44 из 46, h5 — все 27; по столбцу `date` рядов `ITOG/ryady/HARJ_K5.k1-N-W6_h{1,5}.csv` с `repl = True` — пять дат прогноза: 24.02, 25.02, 24.03, 25.03, 28.03.2022 (h1: 13 / 11 / 10 / 5 / 5; h5: 6 / 5 / 8 / 4 / 4). Остальные h1: по одной в 2024 и 2025. На h22 замен 5, все в 2024–2025 (2 и 3), в 2022 нет.
- Влияние на М17 full (`ITOG.md`, раздел 4): h1 с фильтром 0,4596, без (вариант А) 0,3941, то есть фильтр добавляет 0,0655 (≈ 0,066) к М17; h5 0,7075 против 0,6976 (+0,0099); h22 0,8667 против 5,1232 — здесь без фильтра результат на порядок хуже. На dev замен нет, числа равны.
- Назначение в статьях: защита от «implausibly large or small forecasts» (BPQ), от «totally wild» прогнозов нейросети (Swanson–White 1995), от отрицательных прогнозов (Patton–Sheppard); доля срабатываний в BPQ — менее 0,1 % по каждому ряду. В проекте доля на h1 — 0,117 % строк пула (по бумагам не считалась). Фильтр на h22 срабатывает на малые прогнозы (ŷ ниже min, ŷ ≤ 0) и убирает потерю в 168 тысяч в одной строке (IRAO, 09.06.2025: QLIKE 168 078 без фильтра, 0,270 с фильтром; `ITOG.md`, топ-10 h22); на h1 и h5 он срабатывает на большие прогнозы в конце февраля — марте 2022 г. и ухудшает М17: по рядам `ryady` в 45 из 46 замен на h1 и во всех 27 на h5 факт RV больше прогноза после замены (на h22 — в 1 из 5). Вывод о том, правильно ли это, не делается.
- Сверка с ITOG выполнена по файлам `ITOG/FILTR_ZAMENY.csv`, `ITOG/FILTR_M17.csv`, `ITOG/ryady/*.csv` на 04.12.2026.
