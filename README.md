# Dota 2 Win Predictor — прогноз исхода матча по драфту

Прикладной мини-проект (1 недельный цикл): собрать датасет любительских матчей Dota 2,
обучить две модели классификации (логистическая регрессия + ансамбль деревьев) и
представить результаты на дашборде Streamlit.

## Постановка задачи

**Бинарная классификация до начала матча:** победит ли команда Radiant, зная только
драфт (10 героев), ранги игроков и агрегированную мета-статистику (паб- и про-винрейты
героев, матрицу контр-пиков). Пост-матчевые данные (киллы, золото, длительность)
не используются — это утечка целевой переменной.

## Источник данных

[OpenDota API](https://docs.opendota.com) — матчи, герои, мета-статистика и
про-статистика без регистрации. Запасной вариант: [Dota2 Games Results Dataset (UCI)](https://archive.ics.uci.edu/dataset/369/dota2+games+results).
Подробности — в [docs/PLAN.md](docs/PLAN.md).

## Структура репозитория

```
dota2-win-predictor/
├── data/       # CSV: сырые матчи, снапшоты мета-статистики, признаки
├── src/
│   ├── 01_collect_data.py     # сбор матчей через OpenDota Explorer + heroStats/matchups
│   ├── 02_prepare_features.py # очистка, one-hot, синергии/контры, про-приоры
│   └── 03_train_models.py     # бейзлайны, логрег, лес/бустинг, CV, абляции
├── app.py      # дашборд Streamlit
├── models/     # сохранённые модели (.joblib) + metrics.json
├── docs/       # PLAN.md (полный план), схема данных, записка
├── requirements.txt
└── README.md
```

## Быстрый старт

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/01_collect_data.py       # → data/raw_matches.csv, data/hero_stats.csv
python src/02_prepare_features.py   # → data/features.csv
python src/03_train_models.py       # → models/*.joblib, models/metrics.json
streamlit run app.py
```

## Статус

- [x] План работы ([docs/PLAN.md](docs/PLAN.md))
- [ ] День 1 — сбор данных (10–20 тыс. любительских матчей)
- [ ] День 2 — очистка, EDA, схема данных
- [x] День 3 — инженерия признаков (`data/features.csv`: 305 признаков, группы для абляций)
- [x] День 4 — обучение и сравнение моделей (`models/metrics.json`; лучшая модель — логрег на 6 фичах качества, CV 0.568)
- [x] День 5 — дашборд Streamlit (`streamlit run app.py`: Инсайты / Данные / Модели / Draft Advisor)
- [ ] День 6 — пояснительная записка (6–8 стр.) и список литературы
- [ ] День 7 — буфер, README, скриншоты
