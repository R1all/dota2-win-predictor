#!/usr/bin/env python3
"""
draft_advisor.py — чистая логика Draft Advisor (без Streamlit).

Строит признак-вектор синтетического драфта «9 известных героев + кандидат»
точно по формулам 03_prepare_features.py (те же α усадки, тот же порядок
колонок features.csv) и ранжирует кандидатов по P(win) модели histgb.joblib.

Используется app.py (вкладка Draft Advisor) и тестами.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"

ROLES = ("Carry", "Support", "Nuker", "Disabler", "Durable",
         "Escape", "Pusher", "Initiator", "Jungler")


def bracket_of(tier: float) -> int:
    """Аналог 03_prepare_features.py: медаль = 10 единиц (Herald 10–15, …)."""
    return min(8, max(1, math.ceil((tier - 5) / 10)))


class Advisor:
    """Загружает справочники и модель; рекомендует героя для последнего пика."""

    def __init__(self) -> None:
        fmeta = json.loads((DATA / "features_meta.json").read_text(encoding="utf-8"))
        a = fmeta["smoothing"]
        self.a_bracket, self.a_pub = a["ALPHA_BRACKET"], a["ALPHA_PUB"]
        self.a_pro, self.a_syn, self.a_ctr = (a["ALPHA_PRO"], a["ALPHA_SYNERGY"],
                                              a["ALPHA_COUNTER"])

        cols_all = pd.read_csv(DATA / "features.csv", nrows=0).columns.tolist()
        self.feature_cols = [c for c in cols_all if c not in ("match_id", "radiant_win")]

        heroes = pd.read_csv(DATA / "heroes.csv")
        self.hero_ids = heroes["hero_id"].tolist()
        self.name_of = dict(zip(heroes.hero_id, heroes.localized_name))
        self.id_of = {v: k for k, v in self.name_of.items()}
        self.roles_of = {h.hero_id: set(str(h.roles).split(";"))
                         for _, h in heroes.iterrows()}
        self.melee_of = {h.hero_id: str(h.attack_type) == "Melee"
                         for _, h in heroes.iterrows()}

        stats = pd.read_csv(DATA / "hero_stats.csv").set_index("hero_id")
        self.base_wr, self.pro_wr, self.log_pop, self.bracket_wr = {}, {}, {}, {}
        for hid in self.hero_ids:
            if hid not in stats.index:
                self.base_wr[hid] = 0.5
                self.pro_wr[hid] = 0.5
                self.log_pop[hid] = 0.0
                self.bracket_wr[hid] = {b: 0.5 for b in range(1, 9)}
                continue
            row = stats.loc[hid]
            pub_pick = float(row.get("pub_pick") or 0)
            pub_win = float(row.get("pub_win") or 0)
            base = (pub_win + self.a_pub * 0.5) / (pub_pick + self.a_pub)
            self.base_wr[hid] = base
            self.pro_wr[hid] = ((float(row.get("pro_win") or 0) + self.a_pro * 0.5)
                                / (float(row.get("pro_pick") or 0) + self.a_pro))
            self.log_pop[hid] = math.log10(pub_pick + 1)
            self.bracket_wr[hid] = {}
            for b in range(1, 9):
                bpick = float(row.get(f"bracket_{b}_pick") or 0)
                bwin = float(row.get(f"bracket_{b}_win") or 0)
                self.bracket_wr[hid][b] = ((bwin + self.a_bracket * base)
                                           / (bpick + self.a_bracket))

        raw = pd.read_csv(DATA / "raw_matches.csv")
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
        # для синтетического драфта «текущего матча» нет — LOO не нужен
        self.syn_shrunk = {p: (syn_wins[p] + self.a_syn * 0.5) / (g + self.a_syn)
                           for p, g in syn_games.items()}

        matchups = pd.read_csv(DATA / "matchups.csv")
        self.opp = {(r.hero_a, r.hero_b): (r.games_played, r.wins)
                    for _, r in matchups.iterrows()}

        self.model = joblib.load(MODELS / "histgb.joblib")
        self.model_features = list(getattr(self.model, "feature_names_in_", []))
        if self.model_features and self.model_features != self.feature_cols:
            raise ValueError("порядок колонок модели не совпадает с features.csv")

    # ---------- Признак-вектор синтетического драфта ----------
    def make_row(self, rad: list[int], dire: list[int], tier: float) -> dict:
        b = bracket_of(tier)
        row: dict[str, float] = {}
        for hid in self.hero_ids:
            row[f"r_h{hid}"] = float(hid in rad)
            row[f"d_h{hid}"] = float(hid in dire)

        for side, team in (("radiant", rad), ("dire", dire)):
            row[f"{side}_hero_wr_bracket"] = float(
                np.mean([self.bracket_wr[h][b] for h in team]))
            row[f"{side}_hero_wr_pub"] = float(np.mean([self.base_wr[h] for h in team]))
            row[f"{side}_pro_wr"] = float(np.mean([self.pro_wr[h] for h in team]))
            row[f"{side}_log_pop"] = float(np.mean([self.log_pop[h] for h in team]))
            roles: Counter = Counter()
            melee = 0
            for h in team:
                roles.update(self.roles_of[h])
                melee += self.melee_of[h]
            for role in ROLES:
                row[f"{side}_n_{role.lower()}"] = roles[role]
            row[f"{side}_n_melee"] = melee

        def syn(team: list[int]) -> float:
            vals = []
            for i in range(5):
                for j in range(i + 1, 5):
                    key = (min(team[i], team[j]), max(team[i], team[j]))
                    vals.append(self.syn_shrunk.get(key, 0.5))
            return float(np.mean(vals))

        def counter(team: list[int], foes: list[int]) -> float:
            vals = []
            for a in team:
                for d in foes:
                    g, w = self.opp.get((a, d), (0, 0))
                    vals.append((w + self.a_ctr * 0.5) / (g + self.a_ctr))
            return float(np.mean(vals))

        row["radiant_synergy"], row["dire_synergy"] = syn(rad), syn(dire)
        row["radiant_counter"] = counter(rad, dire)
        row["dire_counter"] = counter(dire, rad)
        row["avg_rank_tier"] = tier

        row["diff_hero_wr_bracket"] = (row["radiant_hero_wr_bracket"]
                                       - row["dire_hero_wr_bracket"])
        row["diff_hero_wr_pub"] = row["radiant_hero_wr_pub"] - row["dire_hero_wr_pub"]
        row["diff_pro_wr"] = row["radiant_pro_wr"] - row["dire_pro_wr"]
        row["diff_log_pop"] = row["radiant_log_pop"] - row["dire_log_pop"]
        row["diff_synergy"] = row["radiant_synergy"] - row["dire_synergy"]
        row["diff_counter"] = row["radiant_counter"] - row["dire_counter"]
        for role in ROLES:
            row[f"diff_n_{role.lower()}"] = (row[f"radiant_n_{role.lower()}"]
                                             - row[f"dire_n_{role.lower()}"])
        row["diff_n_melee"] = row["radiant_n_melee"] - row["dire_n_melee"]
        return row

    # ---------- Рекомендация ----------
    def recommend(self, allies: list[int], enemies: list[int], tier: float,
                  side: str = "radiant", role: str | None = None) -> pd.DataFrame:
        """allies — 4 героя вашей команды, enemies — 5 противника.
        Кандидат подставляется в пустой слот вашей стороны."""
        used = set(allies) | set(enemies)
        candidates = [h for h in self.hero_ids if h not in used]
        if role:
            candidates = [h for h in candidates if role in self.roles_of[h]]
        if not candidates:
            return pd.DataFrame(columns=["hero_id", "hero", "proba"])

        rows = []
        for c in candidates:
            rad, dire = ((allies + [c], enemies) if side == "radiant"
                         else (enemies, allies + [c]))
            rows.append(self.make_row(rad, dire, tier))
        X = pd.DataFrame(rows)
        missing = set(self.feature_cols) - set(X.columns)
        extra = set(X.columns) - set(self.feature_cols)
        if missing or extra:
            raise ValueError(f"колонки не совпали: missing={sorted(missing)[:5]}, "
                             f"extra={sorted(extra)[:5]}")
        X = X[self.feature_cols]
        proba = self.model.predict_proba(X)[:, 1]
        out = pd.DataFrame({
            "hero_id": candidates,
            "hero": [self.name_of[h] for h in candidates],
            "proba": np.round(proba, 4),
        }).sort_values("proba", ascending=False).reset_index(drop=True)
        return out
