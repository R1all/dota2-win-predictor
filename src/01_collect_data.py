#!/usr/bin/env python3
"""
01_collect_data.py — День 1: сбор сырых данных с OpenDota API.

Что делает:
  1) Собирает любительские рейтинговые матчи (--target валидных, по умолчанию 20 000):
     - основной путь: пагинация /publicMatches по 100 матчей на запрос (стабильно ~1 c
       на страницу); свежая «голова» ленты нераспарсена (составы из нулей) — она
       пролистывается автоматически и в цель не идёт;
     - запасной путь: SQL к OpenDota Explorer (таблица public_matches) — быстрее
       по числу запросов, но их сканы иногда виснут под нагрузкой.
  2) Сохраняет снапшот мета-статистики на дату сбора:
     - data/heroes.csv     — справочник героев (/heroes);
     - data/hero_stats.csv — паб- и про-статистика героев (/heroStats);
     - data/matchups.csv   — матрица контр-пиков (/heroes/{id}/matchups, ~127 запросов).
  3) Пишет data/collection_meta.json — дата снапшота, параметры сбора, контрольные числа.

Повторный запуск продолжает прошлый сбор: если data/raw_matches.csv уже существует,
скрипт докачивает матчи с последнего собранного match_id, а не начинает с нуля.

Запуск:
  python src/01_collect_data.py                                  # полный сбор (~10 мин)
  python src/01_collect_data.py --target 2000 --skip-matchups    # быстрый прогон

Лимиты OpenDota (free): 60 запросов/мин, 2000/день. Ключ не обязателен;
если есть, подхватывается из переменной окружения OPENDOTA_API_KEY.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

log = logging.getLogger("collect")

API = "https://api.opendota.com/api"
DATA_DIR = Path(__file__).resolve().parents[1] / "data"

# Поля heroStats, которые кладём в hero_stats.csv (вместе с брекетами 1..8).
HERO_STAT_FIELDS = (
    "pro_pick", "pro_win", "pro_ban",
    "pub_pick", "pub_win",
    "turbo_pick", "turbo_win",
)

SQL_TEMPLATE = """
SELECT match_id, start_time, duration, radiant_win, radiant_team, dire_team,
       avg_rank_tier, game_mode, lobby_type
FROM public_matches
WHERE game_mode = {game_mode}
  AND lobby_type = {lobby_type}
  AND duration > {min_duration}
  AND avg_rank_tier IS NOT NULL
  AND match_id < {last_id}
ORDER BY match_id DESC
LIMIT {limit}
"""


class ThrottledSession:
    """requests-сессия с паузой между запросами и ретраями на 429/5xx/сеть."""

    def __init__(self, min_interval: float = 1.05, max_tries: int = 5, timeout: int = 120):
        self.session = requests.Session()
        # Без этого urllib3 переиспользует соединения, сброшенные сервером по таймауту,
        # и первый запрос на каждой странице виснет до полного timeout.
        self.session.headers.update({"Connection": "close"})
        self.min_interval = min_interval
        self.max_tries = max_tries
        self.timeout = timeout
        self._last_call = 0.0
        self.api_key = os.environ.get("OPENDOTA_API_KEY")

    def get_json(self, url: str, params: dict | None = None, timeout: int | None = None,
                 max_tries: int | None = None) -> dict | list:
        params = dict(params or {})
        if self.api_key:
            params.setdefault("api_key", self.api_key)
        effective_timeout = timeout or self.timeout
        effective_tries = max_tries or self.max_tries
        for attempt in range(1, effective_tries + 1):
            pause = self._last_call + self.min_interval - time.monotonic()
            if pause > 0:
                time.sleep(pause)
            try:
                resp = self.session.get(url, params=params, timeout=effective_timeout)
            except requests.RequestException as exc:
                self._last_call = time.monotonic()
                if attempt == effective_tries:
                    raise
                wait = min(2 ** attempt, 30)
                log.warning("Сбой сети (%s), повтор %s/%s через %s c",
                            exc.__class__.__name__, attempt, self.max_tries, wait)
                time.sleep(wait)
                continue
            self._last_call = time.monotonic()
            if resp.status_code == 429:
                wait = int(resp.headers.get("Retry-After") or 30)
                log.warning("429 rate limit, пауза %s c", wait)
                time.sleep(wait)
                continue
            if resp.status_code >= 500:
                wait = min(2 ** attempt, 30)
                log.warning("HTTP %s, повтор через %s c", resp.status_code, wait)
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp.json()
        raise RuntimeError(f"Не удалось получить {url} за {self.max_tries} попыток")


def parse_team(value) -> list[int]:
    """radiant_team/dire_team приходят либо списком int, либо строкой '8,12,26,41,74'."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):#?
        return [int(x) for x in value]#?
    if isinstance(value, str):
        parts = value.strip().strip("{}[]").replace(" ", "").split(",")
        return [int(float(p)) for p in parts if p != ""]
    return []


def row_to_record(r: dict, min_duration: int, game_mode: int, lobby_type: int) -> dict | None:
    """Валидный распарсенный матч -> словарь записи; иначе None."""
    radiant, dire = parse_team(r.get("radiant_team")), parse_team(r.get("dire_team"))
    if len(radiant) != 5 or len(dire) != 5 or min(radiant + dire) <= 0:
        return None  # нераспарсенный матч: составы ещё нулевые
    if r.get("radiant_win") is None or r.get("avg_rank_tier") is None:
        return None
    duration = r.get("duration")
    if duration is None or duration <= min_duration:
        return None
    if r.get("game_mode") != game_mode or r.get("lobby_type") != lobby_type:
        return None  # только Ranked All Pick в ranked-лобби: turbo (23), ability draft (18) и т.п. мимо
    return {
        "match_id": r["match_id"],
        "start_time": r["start_time"],
        "duration": duration,
        "radiant_win": int(bool(r["radiant_win"])),
        "avg_rank_tier": r["avg_rank_tier"],
        "game_mode": r.get("game_mode"),
        "lobby_type": r.get("lobby_type"),
        "radiant_team": ",".join(map(str, radiant)),#?
        "dire_team": ",".join(map(str, dire)),#?
    }


def rows_to_frame(records: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame.from_records(records).drop_duplicates("match_id")
    df["start_time_utc"] = pd.to_datetime(df["start_time"], unit="s", utc=True)#?
    columns = ["match_id", "start_time", "start_time_utc", "duration", "radiant_win",
               "avg_rank_tier", "game_mode", "lobby_type", "radiant_team", "dire_team"]
    return df[columns].reset_index(drop=True)#?


def collect_matches_public(sess: ThrottledSession, target: int, min_duration: int,
                           head_skip: int, initial: list[dict] | None = None,
                           start_id: int | None = None,
                           game_mode: int = 22, lobby_type: int = 7) -> list[dict]:
    """Основной путь: /publicMatches по 100 матчей, идём вниз по ленте, пока не
    наберём target ВАЛИДНЫХ матчей. Голова ленты нераспарсена (парсинг отстаёт на
    часы), поэтому после первой страницы прыгаем сразу на head_skip матчей назад.
    initial + start_id — режим докачки: продолжить с уже собранного среза CSV
    (курсор = минимальный собранный match_id), прыжок через голову не нужен."""
    records: list[dict] = list(initial or [])
    seen_ids: set[int] = {r["match_id"] for r in records}
    last_id = start_id          # None -> старт с самых свежих, иначе докачка
    scanned = 0
    first_page = start_id is None
    last_saved = len(records)
    while len(records) < target:
        params = {"less_than_match_id": last_id} if last_id else None
        page = sess.get_json(f"{API}/publicMatches", params, timeout=45)
        if not page:
            log.info("publicMatches: лента кончилась, собрано %s", len(records))
            break
        scanned += len(page)
        page_min = min(r["match_id"] for r in page)
        for r in page:
            if r["match_id"] in seen_ids:
                continue
            seen_ids.add(r["match_id"])
            rec = row_to_record(r, min_duration, game_mode, lobby_type)
            if rec:
                records.append(rec)
        # прыгок через нераспарсенную голову делаем один раз, после первой страницы
        last_id = page_min - (head_skip if first_page else 0)
        first_page = False
        log.info("publicMatches: просмотрено %s, валидных %s/%s (match_id=%s)",
                 scanned, len(records), target, last_id)
        if len(records) - last_saved >= 2000:  # периодическое сохранение прогресса
            rows_to_frame(records).to_csv(DATA_DIR / "raw_matches.csv", index=False)
            last_saved = len(records)
    return records


def collect_matches_explorer(sess: ThrottledSession, target: int, args) -> list[dict]:
    """Запасной путь: листаем public_matches по match_id вниз."""
    records: list[dict] = []
    seen_ids: set[int] = set()
    last_id = 10**12
    scanned = 0
    while len(records) < target:
        sql = SQL_TEMPLATE.format(game_mode=args.game_mode, lobby_type=args.lobby_type,
                                  min_duration=args.min_duration, last_id=last_id,
                                  limit=min(args.page_size, target - len(records)))
        page = sess.get_json(f"{API}/explorer", {"sql": sql}).get("rows") or []
        if not page:
            log.info("Explorer: выборка исчерпана, собрано %s", len(records))
            break
        scanned += len(page)
        last_id = min(r["match_id"] for r in page)
        for r in page:
            if r["match_id"] in seen_ids:
                continue
            seen_ids.add(r["match_id"])
            rec = row_to_record(r, args.min_duration, args.game_mode, args.lobby_type)
            if rec:
                records.append(rec)
        log.info("Explorer: просмотрено %s, валидных %s/%s (match_id=%s)",
                 scanned, len(records), target, last_id)
    return records


def save_heroes(sess: ThrottledSession) -> pd.DataFrame:
    heroes = sess.get_json(f"{API}/heroes")
    return pd.DataFrame([{
        "hero_id": h["id"],
        "name": h["name"],
        "localized_name": h["localized_name"],
        "primary_attr": h.get("primary_attr"),
        "attack_type": h.get("attack_type"),
        "roles": ";".join(h.get("roles") or []),
    } for h in heroes]).sort_values("hero_id")


def save_hero_stats(sess: ThrottledSession) -> pd.DataFrame:
    """Тяжёлый эндпоинт (~2 МБ JSON); периодически лежит целиком. Отвечает либо
    за секунды, либо никак — поэтому короткий таймаут вместо долгого ожидания."""
    stats = sess.get_json(f"{API}/heroStats", timeout=30)
    records = []
    for h in stats:
        rec = {
            "hero_id": h.get("id"),
            "localized_name": h.get("localized_name"),
            "primary_attr": h.get("primary_attr"),
            "attack_type": h.get("attack_type"),
            "roles": ";".join(h.get("roles") or []),
        }
        for field in HERO_STAT_FIELDS:
            rec[field] = h.get(field)
        for bracket in range(1, 9):  # паб-статистика по 8 рейт-брекетам
            rec[f"bracket_{bracket}_pick"] = h.get(f"{bracket}_pick")
            rec[f"bracket_{bracket}_win"] = h.get(f"{bracket}_win")
        records.append(rec)
    return pd.DataFrame(records).sort_values("hero_id")


def save_matchups(sess: ThrottledSession, hero_ids: list[int],
                  out_path: Path) -> tuple[pd.DataFrame, int]:
    """Матрица контр-пиков: wins/advantage — с точки зрения hero_a против hero_b.
    Отказ одного героя не рушит остальные; пишем на диск каждые 20 героев.
    Возвращает (таблица, число героев, по которым данные не получены)."""
    rows: list[dict] = []
    failed = 0
    for done, hero_id in enumerate(hero_ids, start=1):
        try:
            page = sess.get_json(f"{API}/heroes/{hero_id}/matchups",
                                 timeout=30, max_tries=3)
        except Exception as exc:
            failed += 1
            log.warning("matchups героя %s не получены (%s), пропускаю", hero_id, exc)
            continue
        for m in page:
            rows.append({
                "hero_a": hero_id,
                "hero_b": m["hero_id"],
                "games_played": m.get("games_played"),
                "wins": m.get("wins"),
                "advantage": m.get("advantage"),
            })
        if done % 20 == 0:  # периодическое сохранение, чтобы не потерять всё при сбое
            pd.DataFrame(rows).to_csv(out_path, index=False)
            log.info("matchups: %s/%s героев", done, len(hero_ids))
    return pd.DataFrame(rows), failed


def main() -> None:
    parser = argparse.ArgumentParser(description="Сбор данных OpenDota")#?
    parser.add_argument("--target", type=int, default=20000, help="целевое число валидных матчей")#add_argument?
    parser.add_argument("--source", choices=["auto", "public", "explorer"], default="auto",
                        help="public — стабильный REST; explorer — 1 запрос, но бывает виснет")
    parser.add_argument("--game-mode", type=int, default=22, help="22 = Ranked All Pick")
    parser.add_argument("--lobby-type", type=int, default=7, help="7 = ranked")
    parser.add_argument("--min-duration", type=int, default=900, help="отбросить короче, сек")
    parser.add_argument("--head-skip", type=int, default=1000000,
                        help="прыжок через нераспарсенную голову ленты (матчей от свежей записи)")
    parser.add_argument("--page-size", type=int, default=20000, help="LIMIT в SQL-запросе (explorer)")
    parser.add_argument("--skip-matchups", action="store_true", help="не тянуть матрицу контр-пиков")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    sess = ThrottledSession()

    meta = {
        "collected_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "target": args.target,
        "filters": {"game_mode": args.game_mode, "lobby_type": args.lobby_type,
                    "min_duration": args.min_duration},
        "partial": False,
    }

    # 1. Матчи (если есть прошлый сбор — продолжаем с него, а не начинаем заново)
    records: list[dict] = []
    start_id = None
    raw_path = DATA_DIR / "raw_matches.csv"
    if raw_path.exists():
        prev = pd.read_csv(raw_path)
        if len(prev):
            records = prev.to_dict("records")
            start_id = int(prev["match_id"].min())
            meta["resumed_from_rows"] = len(records)
            log.info("Продолжаю прошлый сбор: %s матчей, курсор match_id=%s",
                     len(records), start_id)

    if args.source == "explorer":
        records = collect_matches_explorer(sess, args.target, args)
        meta["source"] = "explorer"
    else:
        meta["source"] = "publicMatches"
        for attempt in (1, 2, 3):
            try:
                records = collect_matches_public(sess, args.target, args.min_duration,
                                                 args.head_skip, initial=records,
                                                 start_id=start_id,
                                                 game_mode=args.game_mode,
                                                 lobby_type=args.lobby_type)
                break
            except Exception as exc:
                log.warning("Попытка %s/3 не удалась: %s", attempt, exc)
                if attempt < 3 and raw_path.exists():
                    prev = pd.read_csv(raw_path)  # откат к последнему сохранённому срезу
                    records = prev.to_dict("records")
                    start_id = int(prev["match_id"].min())
        if not records:  # API мёртв и собранного ничего нет — последний шанс, Explorer
            log.warning("publicMatches так и не ответил, пробую Explorer")
            records = collect_matches_explorer(sess, args.target, args)
            meta["source"] = "explorer"
        elif len(records) < args.target:
            meta["matches_partial"] = True
            log.warning("Собрано %s из %s матчей — работаем с частичным срезом",
                        len(records), args.target)

    matches_df = rows_to_frame(records)
    matches_df.to_csv(DATA_DIR / "raw_matches.csv", index=False)
    meta["n_matches_valid"] = len(matches_df)

    # 2. Снапшот мета-статистики: каждый файл докачивается независимо,
    #    уже существующие не перекачиваются (повторный запуск просто дозаполняет пробелы)
    meta.setdefault("snapshot_errors", {})
    hero_ids: list[int] = []
    if (DATA_DIR / "heroes.csv").exists():
        hero_ids = pd.read_csv(DATA_DIR / "heroes.csv")["hero_id"].tolist()
    else:
        try:
            heroes_df = save_heroes(sess)
            heroes_df.to_csv(DATA_DIR / "heroes.csv", index=False)
            hero_ids = heroes_df["hero_id"].tolist()
        except Exception as exc:
            meta["snapshot_errors"]["heroes"] = str(exc)
            log.warning("Справочник героев не получен: %s", exc)

    if not (DATA_DIR / "hero_stats.csv").exists():
        try:
            save_hero_stats(sess).to_csv(DATA_DIR / "hero_stats.csv", index=False)
        except Exception as exc:
            meta["snapshot_errors"]["hero_stats"] = str(exc)
            log.warning("hero_stats не получен: %s (OpenDota иногда кладёт этот "
                        "эндпоинт целиком — повторите запуск позже)", exc)

    if not args.skip_matchups and hero_ids and not (DATA_DIR / "matchups.csv").exists():
        matchups_path = DATA_DIR / "matchups.csv"
        matchups_df, failed_heroes = save_matchups(sess, hero_ids, matchups_path)
        if len(matchups_df):
            matchups_df.to_csv(matchups_path, index=False)
        if failed_heroes:
            meta["snapshot_errors"]["matchups"] = f"не получены matchup'ы для {failed_heroes} героев"
            log.warning("Матрица контр-пиков неполная: пропущено героев %s/%s",
                        failed_heroes, len(hero_ids))

    meta["partial"] = bool(meta["snapshot_errors"])
    (DATA_DIR / "collection_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # 3. Контрольные числа
    existing_files = sorted(f.name for f in DATA_DIR.glob("*.csv"))
    log.info("--- Итог ---")
    log.info("Матчей: %s (источник: %s%s)", len(matches_df), meta["source"],
             ", частично" if meta.get("matches_partial") else "")
    if len(matches_df):
        log.info("Винрейт Radiant: %.1f%%", 100 * matches_df["radiant_win"].mean())
        log.info("avg_rank_tier: %s..%s",
                 matches_df["avg_rank_tier"].min(), matches_df["avg_rank_tier"].max())
    log.info("Файлы в %s: %s", DATA_DIR, ", ".join(existing_files))


if __name__ == "__main__":
    main()
