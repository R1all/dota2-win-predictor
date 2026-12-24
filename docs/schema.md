# Схема данных (ER / описание таблиц)

![ER-диаграмма схемы данных](figures/fig_11_er_diagram.png)

Дата снапшота мета-статистики: 2026-12-21. Источник - OpenDota API
(docs.opendota.com). Файлы в `data/` - выгрузки таблиц; логическая
нормализованная схема ниже.

## От источника к таблице

| Эндпоинт OpenDota | Файл | Что содержит |
|---|---|---|
| `GET /publicMatches` (пагинация) | `raw_matches.csv` | Любительские ranked-матчи (game_mode 22, lobby_type 7) |
| `GET /heroes` | `heroes.csv` | Справочник героев |
| `GET /heroStats` | `hero_stats.csv` | Паб- и про-статистика героев (снапшот на дату сбора) |
| `GET /heroes/{id}/matchups` | `matchups.csv` | Матрица контр-пиков (head-to-head по парам героев) |
| `collection_meta.json` | - | Дата снапшота, параметры сбора, контрольные числа |

## Логическая схема (нормализованная форма)

```
matches ──1:N── match_heroes ──N:1── heroes ──1:1── hero_stats_bracket
                                            │
                                            └──N:M (через hero_matchups)──┘
```

### `matches` - один матч (PK: `match_id`)

| Поле | Тип | Описание |
|---|---|---|
| `match_id` | bigint, PK | Идентификатор матча Valve |
| `start_time` | int | Unix-время начала (сек) |
| `duration` | int | Длительность, сек (в датасете > 900) |
| `radiant_win` | 0/1 | **Целевая переменная**: 1 = победила Radiant |
| `avg_rank_tier` | int | Средний ранг матча, шкала 10 (Herald) … 80 (Immortal); кратен 10 у «круглых» медалей |
| `game_mode` | int | 22 = Ranked All Pick (фильтр сбора) |
| `lobby_type` | int | 7 = ranked (фильтр сбора) |

### `match_heroes` - состав матча (PK: `match_id, slot`)

| Поле | Тип | Описание |
|---|---|---|
| `match_id` | bigint, FK → matches | |
| `side` | enum | `radiant` / `dire` |
| `slot` | int 1-10 | Позиция в составе |
| `hero_id` | int, FK → heroes | |

В сыром файле составы денормализованы: `radiant_team`/`dire_team` - строки
из 5 id через запятую (`"54,121,103,60,111"`). Нормализация в `match_heroes`
выполняется на шаге признаков (02_prepare_features.py) - физически отдельная
таблица не нужна, модель consumes матрицу признаков.

### `heroes` - справочник (PK: `hero_id`)

| Поле | Тип | Описание |
|---|---|---|
| `hero_id` | int, PK | Внутренний id (разреженный: 1…155 при 128 героях) |
| `name` | text | Техническое имя (`npc_dota_hero_axe`) |
| `localized_name` | text | Отображаемое имя (`Axe`) |
| `primary_attr` | text | Основной атрибут: `str`/`agi`/`int`/`all` |
| `attack_type` | text | `Melee` / `Ranged` |
| `roles` | text | Роли через `;`: `Carry;Escape;Support;Nuker;Disabler;Jungler;Durable;Initiator;Pusher` |

### `hero_stats_bracket` - снапшот мета-статистики (PK: `hero_id`; файл `hero_stats.csv`)

| Поле | Описание |
|---|---|
| `pub_pick`, `pub_win` | Число пиков/побед в публичных матчах (агрегат OpenDota) |
| `pro_pick`, `pro_win`, `pro_ban` | Пики/победы/баны в про-матчах - **про-приоры для признаков** |
| `turbo_pick`, `turbo_win` | Статистика Turbo (для сравнения, в модель не идёт) |
| `bracket_{1..8}_pick`, `bracket_{1..8}_win` | Пики/победы по 8 рейт-брекетам (1 = Herald … 8 = Immortal) - база для винрейта героя «в своём» брекете |

Снапшот на дату `collection_meta.json → collected_at_utc`: OpenDota
пересчитывает эти агрегаты постоянно, поэтому фиксация даты обязательна
(мета дрейфует между патчами).

### `hero_matchups` - матрица контр-пиков (PK: `hero_a, hero_b`)

| Поле | Описание |
|---|---|
| `hero_a`, `hero_b` | FK → heroes; строка = «A против B» |
| `games_played` | Число матчей пары в выборке OpenDota |
| `wins` | Победы `hero_a` в этих матчах |
| `advantage` | Перевес по шкале OpenDota (×100; стандартизируется на шаге признаков) |

Матрица симметрична: `adv(A,B) ≈ −adv(B,A)` (проверено на данных,
медианное зеркальное отклонение 0.0000). `h2h-винрейт` пары считается как
`wins / games_played`.

## Ограничения целостности

- `match_id` уникален (дубликаты исключены при сборе и проверены: 0);
- каждый матч содержит ровно 5+5 героев, все id > 0 и присутствуют в `heroes`;
- `radiant_win`, `avg_rank_tier` без пропусков (unranked без ранга отфильтрован);
- `game_mode = 22` и `lobby_type = 7` enforced в `row_to_record` обеих веток сбора.
