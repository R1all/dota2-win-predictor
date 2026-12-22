#!/usr/bin/env python3
"""
03_prepare_features.py — День 3: сборка матрицы признаков.

Вход:  data/raw_matches.csv, data/heroes.csv, data/hero_stats.csv,
       data/matchups.csv, data/collection_meta.json
Выход: data/features.csv (match_id, radiant_win, ~300 признаков)
       data/features_meta.json (группы признаков, параметры усадки, дата снапшота)

Группы признаков (перечислены в features_meta.json — День 4 может исключать
группы целиком для абляций):
  one_hot    — 2×128 индикаторов «герой в команде Radiant/Dire»
  quality    — сглаженные паб-винрейты героев: брекет-специфичные (по рангу матча)
               и общие, усреднённые по составу
  pro        — сглаженные про-приоры (pro_win/pro_pick из снапшота)
  popularity — log10(pub_pick) героев
  roles      — счётчики ролей и melee/ranged по составам (+ разницы)
  synergy    — средняя усаженная winrate пар ВНУТРИ команды (наша выборка, α=100)
  counter    — средняя усаженная winrate ПРОТИВОСТОЯЩИХ пар (OpenDota, α=300)
  context    — avg_rank_tier матча

Анти-утечка: только предматчевая информация — драфт, ранг, внешние агрегаты
снапшота. duration/start_time в фичи не идут.

Запуск: python src/03_prepare_features.py
"""

from __future__ import annotations

import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

# Параметры байесовской усадки (обоснование — docs/eda_summary.md, День 3)
ALPHA_BRACKET = 200   # брекетные агрегаты OpenDota: счётчики десятки тысяч
ALPHA_PUB = 200       # общий паб-винрейт героя
ALPHA_PRO = 100       # про-матчи: у части героев счётчики ~десятки
ALPHA_SYNERGY = 100   # синергии из нашей выборки: медиана 15 игр на пару
ALPHA_COUNTER = 300   # матрица matchup'ов OpenDota: медиана 37 игр на пару

ROLES = ("Carry", "Support", "Nuker", "Disabler", "Durable",
         "Escape", "Pusher", "Initiator", "Jungler")


def log(msg: str) -> None:
    print(msg, flush=True)


def bracket_of(tier: float) -> int:
    """avg_rank_tier -> номер брекета heroStats (1=Herald … 8=Immortal).
    Медаль занимает 10 единиц (Herald 10–15, Guardian 20–25, …): 45 -> 4, 51 -> 5."""
    return min(8, max(1, math.ceil((tier - 5) / 10)))


def main() -> None:
    raw = pd.read_csv(DATA / "raw_matches.csv")
    heroes = pd.read_csv(DATA / "heroes.csv")
    stats = pd.read_csv(DATA / "hero_stats.csv")
    matchups = pd.read_csv(DATA / "matchups.csv")
    meta_src = json.loads((DATA / "collection_meta.json").read_text(encoding="utf-8"))

    hero_ids = heroes["hero_id"].tolist()
    pos_of = {hid: i for i, hid in enumerate(hero_ids)}
    log(f"матчей: {len(raw)} | героев в справочнике: {len(hero_ids)}")

    # ---------- Справочники по героям ----------
    stats_idx = stats.set_index("hero_id")
    base_wr, pro_wr, log_pop = {}, {}, {}
    bracket_wr = {hid: {} for hid in hero_ids}
    for hid in hero_ids:
        if hid not in stats_idx.index:
            base_wr[hid] = 0.5
            pro_wr[hid] = 0.5
            log_pop[hid] = 0.0
            for b in range(1, 9):
                bracket_wr[hid][b] = 0.5
            continue
        row = stats_idx.loc[hid]
        pub_pick = float(row.get("pub_pick") or 0)
        pub_win = float(row.get("pub_win") or 0)
        base = (pub_win + ALPHA_PUB * 0.5) / (pub_pick + ALPHA_PUB)
        base_wr[hid] = base
        pro_pick = float(row.get("pro_pick") or 0)
        pro_win = float(row.get("pro_win") or 0)
        pro_wr[hid] = (pro_win + ALPHA_PRO * 0.5) / (pro_pick + ALPHA_PRO)
        log_pop[hid] = math.log10(pub_pick + 1)
        for b in range(1, 9):
            bpick = float(row.get(f"bracket_{b}_pick") or 0)
            bwin = float(row.get(f"bracket_{b}_win") or 0)
            bracket_wr[hid][b] = (bwin + ALPHA_BRACKET * base) / (bpick + ALPHA_BRACKET)

    roles_of: dict[int, set[str]] = {}
    melee_of: dict[int, bool] = {}
    for _, h in heroes.iterrows():
        roles_of[h.hero_id] = set(str(h.roles).split(";"))
        melee_of[h.hero_id] = str(h.attack_type) == "Melee"

    # ---------- Синергии (наша выборка) и контры (OpenDota), усаженные ----------
    syn_games: Counter = Counter()
    syn_wins: Counter = Counter()
    for _, r in raw.iterrows():
        rad = [int(x) for x in r.radiant_team.split(",")]
        dire = [int(x) for x in r.dire_team.split(",")]
        for team, win in ((rad, r.radiant_win), (dire, 1 - r.radiant_win)):
            for i in range(5):
                for j in range(i + 1, 5):
                    key = (min(team[i], team[j]), max(team[i], team[j]))
                    syn_games[key] += 1
                    syn_wins[key] += win
    syn_shrunk = {p: (syn_wins[p] + ALPHA_SYNERGY * 0.5) / (g + ALPHA_SYNERGY)
                  for p, g in syn_games.items()}

    opp: dict[tuple[int, int], tuple[int, int]] = {}
    for _, row in matchups.iterrows():
        opp[(row.hero_a, row.hero_b)] = (row.games_played, row.wins)

    log("справочники готовы: брекетные/общие/про-винрейты, синергии, контры")

    # ---------- Сборка признаков ----------
    n = len(raw)
    X_hot = np.zeros((n, 2 * len(hero_ids)), dtype=np.int8)
    hot_cols = [f"r_h{hid}" for hid in hero_ids] + [f"d_h{hid}" for hid in hero_ids]

    scalars: dict[str, list[float]] = {}
    def acc(col: str, val: float) -> None:
        scalars.setdefault(col, []).append(val)

    matches = raw.to_dict("records")
    for i, r in enumerate(matches):
        rad = [int(x) for x in r["radiant_team"].split(",")]
        dire = [int(x) for x in r["dire_team"].split(",")]
        b = bracket_of(r["avg_rank_tier"])

        for hid in rad:
            X_hot[i, pos_of[hid]] = 1
        for hid in dire:
            X_hot[i, len(hero_ids) + pos_of[hid]] = 1

        # quality: средний сглаженный винрейт состава (брекет матча + общий)
        q_rad_b = float(np.mean([bracket_wr[h][b] for h in rad]))
        q_dire_b = float(np.mean([bracket_wr[h][b] for h in dire]))
        acc("radiant_hero_wr_bracket", q_rad_b)
        acc("dire_hero_wr_bracket", q_dire_b)
        acc("diff_hero_wr_bracket", q_rad_b - q_dire_b)
        q_rad_p = float(np.mean([base_wr[h] for h in rad]))
        q_dire_p = float(np.mean([base_wr[h] for h in dire]))
        acc("radiant_hero_wr_pub", q_rad_p)
        acc("dire_hero_wr_pub", q_dire_p)
        acc("diff_hero_wr_pub", q_rad_p - q_dire_p)

        # pro-приоры и популярность
        pr_rad = float(np.mean([pro_wr[h] for h in rad]))
        pr_dire = float(np.mean([pro_wr[h] for h in dire]))
        acc("radiant_pro_wr", pr_rad)
        acc("dire_pro_wr", pr_dire)
        acc("diff_pro_wr", pr_rad - pr_dire)
        pop_rad = float(np.mean([log_pop[h] for h in rad]))
        pop_dire = float(np.mean([log_pop[h] for h in dire]))
        acc("radiant_log_pop", pop_rad)
        acc("dire_log_pop", pop_dire)
        acc("diff_log_pop", pop_rad - pop_dire)

        # роли состава
        rad_roles = Counter()
        dire_roles = Counter()
        rad_melee = dire_melee = 0
        for h in rad:
            rad_roles.update(roles_of[h])
            rad_melee += melee_of[h]
        for h in dire:
            dire_roles.update(roles_of[h])
            dire_melee += melee_of[h]
        for role in ROLES:
            acc(f"radiant_n_{role.lower()}", rad_roles[role])
            acc(f"dire_n_{role.lower()}", dire_roles[role])
            acc(f"diff_n_{role.lower()}", rad_roles[role] - dire_roles[role])
        acc("radiant_n_melee", rad_melee)
        acc("dire_n_melee", dire_melee)
        acc("diff_n_melee", rad_melee - dire_melee)

        # синергия: средняя усаженная winrate 10 пар внутри команды.
        # Leave-one-out: агрегат пары НЕ включает текущий матч, иначе популярные
        # пары «предсказывают» свой же исход (resubstitution-утечка).
        def team_syn(team: list[int], team_win: float) -> float:
            vals = []
            for i2 in range(5):
                for j2 in range(i2 + 1, 5):
                    key = (min(team[i2], team[j2]), max(team[i2], team[j2]))
                    g = syn_games.get(key, 0)
                    w = syn_wins.get(key, 0.0)
                    vals.append((w - team_win + ALPHA_SYNERGY * 0.5)
                                / (g - 1 + ALPHA_SYNERGY))
            return float(np.mean(vals))

        s_rad = team_syn(rad, r["radiant_win"])
        s_dire = team_syn(dire, 1 - r["radiant_win"])
        acc("radiant_synergy", s_rad)
        acc("dire_synergy", s_dire)
        acc("diff_synergy", s_rad - s_dire)

        # контры: средняя усаженная winrate 25 противостоящих пар
        def team_counter(team: list[int], foes: list[int]) -> float:
            vals = []
            for a in team:
                for d in foes:
                    g, w = opp.get((a, d), (0, 0))
                    vals.append((w + ALPHA_COUNTER * 0.5) / (g + ALPHA_COUNTER))
            return float(np.mean(vals))

        c_rad = team_counter(rad, dire)
        c_dire = team_counter(dire, rad)
        acc("radiant_counter", c_rad)
        acc("dire_counter", c_dire)
        acc("diff_counter", c_rad - c_dire)

        # контекст
        acc("avg_rank_tier", r["avg_rank_tier"])
        if i % 5000 == 0:
            log(f"  обработано {i}/{n}")

    scal_df = pd.DataFrame(scalars)
    feature_cols = hot_cols + scal_df.columns.tolist()
    X = np.hstack([X_hot, scal_df.to_numpy(dtype=float)])
    features = pd.DataFrame(X, columns=feature_cols)
    features.insert(0, "radiant_win", raw["radiant_win"].to_numpy(dtype=np.int8))
    features.insert(0, "match_id", raw["match_id"].to_numpy(dtype=np.int64))

    features.to_csv(DATA / "features.csv", index=False)

    # ---------- Метаданные (для абляций и дашборда) ----------
    groups = {
        "one_hot": hot_cols,
        "quality": [c for c in scal_df.columns if "wr" in c],
        "pro": [c for c in scal_df.columns if "pro" in c],
        "popularity": [c for c in scal_df.columns if "pop" in c],
        "roles": [c for c in scal_df.columns if "n_" in c],
        "synergy": [c for c in scal_df.columns if "synergy" in c],
        "counter": [c for c in scal_df.columns if "counter" in c],
        "context": ["avg_rank_tier"],
    }
    meta = {
        "built_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "snapshot_date_utc": meta_src.get("collected_at_utc"),
        "n_matches": len(features),
        "n_features": len(feature_cols),
        "smoothing": {"ALPHA_BRACKET": ALPHA_BRACKET, "ALPHA_PUB": ALPHA_PUB,
                      "ALPHA_PRO": ALPHA_PRO, "ALPHA_SYNERGY": ALPHA_SYNERGY,
                      "ALPHA_COUNTER": ALPHA_COUNTER,
                      "prior": 0.5, "formula": "(wins + a*prior)/(games + a)"},
        "synergy_leave_one_out": True,
        "bracket_mapping": "bracket = ceil((avg_rank_tier - 5)/10), клип 1..8",
        "groups": {k: len(v) for k, v in groups.items()},
        "group_columns": groups,
    }
    (DATA / "features_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------- Контрольные числа ----------
    log("--- Итог ---")
    log(f"features.csv: {features.shape[0]} строк × {features.shape[1]} колонок "
        f"(признаков: {len(feature_cols)})")
    nan_total = int(features[feature_cols].isna().sum().sum())
    log(f"NaN в признаках: {nan_total}")
    y = features["radiant_win"]
    for col in ("diff_hero_wr_bracket", "diff_synergy", "diff_counter", "avg_rank_tier"):
        corr = np.corrcoef(features[col], y)[0, 1]
        log(f"corr({col}, radiant_win) = {corr:+.4f}")
    for col in ("diff_synergy", "diff_counter"):
        log(f"{col}: mean {features[col].mean():+.4f}, std {features[col].std():.4f}")
    log(f"файлы: features.csv, features_meta.json в {DATA}")


if __name__ == "__main__":
    main()
