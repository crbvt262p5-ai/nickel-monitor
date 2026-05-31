"""
models/scenario_engine.py
What-if 시나리오 분석 + 블랙스완 의사결정 지원
비정형(Non-parametric) — 분포 가정 없음

방법론:
  1. 시나리오 확률 추정  : 현재 레짐·에라로 각 시나리오 발생 확률 산출
  2. 역사적 에피소드 핀닝: 실제 이벤트 날짜 가격 경로 직접 참조
  3. KNN 아날로그 매칭  : 에라 가중치 + 레짐 조건부 과거 유사 구간
  4. 부트스트랩 CI      : 에피소드 + 아날로그 혼합 → 분위수 신뢰구간
  5. 멀티 호라이즌 경로  : D+5 ~ D+63 타임라인 진행
  6. EVT 꼬리 리스크    : GPD로 극단 손실 VaR + ES 추정
  7. 의사결정 지원      : 확률가중 기대값 + 비대칭 손익비
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional
from loguru import logger
from scipy.stats import gaussian_kde, genpareto
from scipy.spatial.distance import cdist


# ────────────────────────────────────────────────────────────────
# 0. 시나리오 카탈로그
# ────────────────────────────────────────────────────────────────

# 역사적 이벤트 날짜 → 실제 가격 경로 참조용
SCENARIO_CATALOG = {
    "indonesia_ban": {
        "name": "인도네시아 수출 금지",
        "type": "SUPPLY_SHOCK",
        "direction": "UP",
        "shock_range": (0.08, 0.35),
        "shock_mid":   0.18,
        "duration_days": 60,
        "keywords": ["indonesia", "export ban", "ore ban"],
        "historical_refs": ["2014-01-12", "2019-09-01"],
        "description": "인도네시아 니켈 광석/NPI 수출 금지 → 공급 감소",
        # 에라별 관련성: 스테인리스(0) vs 배터리(1)
        "era_weight": {0: 0.8, 1: 1.4},  # 배터리 에라에서 더 중요
    },
    "china_ev_collapse": {
        "name": "중국 EV 수요 붕괴",
        "type": "DEMAND_SHOCK",
        "direction": "DOWN",
        "shock_range": (-0.35, -0.08),
        "shock_mid":   -0.20,
        "duration_days": 90,
        "keywords": ["china ev", "ev demand", "battery demand"],
        "historical_refs": ["2023-01-03"],  # 2023 EV 보조금 폐지 이후 조정
        "description": "중국 EV 보조금 폐지 / 경기침체 → 배터리급 니켈 수요 급감",
        "era_weight": {0: 0.1, 1: 1.8},  # 배터리 에라에서만 의미 있음
    },
    "russia_sanctions": {
        "name": "러시아 제재 확대",
        "type": "SUPPLY_SHOCK",
        "direction": "UP",
        "shock_range": (0.06, 0.30),
        "shock_mid":   0.16,
        "duration_days": 30,
        "keywords": ["russia", "norilsk", "sanction"],
        "historical_refs": ["2022-02-24"],
        "description": "노릴스크니켈(Norilsk) 제재 → 정제 니켈 공급 감소",
        "era_weight": {0: 1.0, 1: 1.0},
    },
    "short_squeeze": {
        "name": "숏 스퀴즈 재현",
        "type": "TECHNICAL",
        "direction": "UP",
        "shock_range": (0.40, 2.50),
        "shock_mid":   0.75,
        "duration_days": 7,
        "keywords": ["short squeeze", "margin call", "lme"],
        "historical_refs": ["2022-03-07"],
        "description": "대규모 숏 포지션 마진콜 → 급등 (Tsingshan 2022 재현)",
        "era_weight": {0: 0.5, 1: 1.2},
    },
    "macro_recession": {
        "name": "글로벌 경기침체",
        "type": "MACRO_SHOCK",
        "direction": "DOWN",
        "shock_range": (-0.55, -0.15),
        "shock_mid":   -0.35,
        "duration_days": 180,
        "keywords": ["recession", "financial crisis", "demand collapse"],
        "historical_refs": ["2008-09-15", "2015-08-24", "2020-03-16"],
        "description": "글로벌 경기침체 → 산업 수요 급감",
        "era_weight": {0: 1.0, 1: 0.9},
    },
    "stainless_boom": {
        "name": "스테인리스 수요 급등",
        "type": "DEMAND_SHOCK",
        "direction": "UP",
        "shock_range": (0.05, 0.25),
        "shock_mid":   0.12,
        "duration_days": 120,
        "keywords": ["stainless", "steel demand", "china steel"],
        "historical_refs": ["2006-11-01", "2010-12-01"],
        "description": "중국 스테인리스 수요 급등 → 고순도 니켈 프리미엄",
        "era_weight": {0: 1.8, 1: 0.2},  # 스테인리스 에라에서만 의미 있음
    },
}


@dataclass
class ScenarioSpec:
    """사용자 정의 시나리오 스펙."""
    name:        str
    shock_mid:   float
    shock_range: tuple
    duration_days: int = 30
    description: str = ""
    type: str = "CUSTOM"
    direction: str = "UP"
    historical_refs: list = field(default_factory=list)
    era_weight: dict = field(default_factory=lambda: {0: 1.0, 1: 1.0})


@dataclass
class ScenarioResult:
    """시나리오 분석 결과 (멀티 호라이즌 포함)."""
    scenario_name:  str
    current_price:  float
    horizon_days:   int
    probability:    float           # 현재 시점 발생 확률 (0~1)
    # 단일 호라이즌 분포
    ret_p10:  float
    ret_p25:  float
    ret_p50:  float
    ret_p75:  float
    ret_p90:  float
    price_p10: float
    price_p25: float
    price_p50: float
    price_p75: float
    price_p90: float
    upside_ratio:   float
    tail_risk_pct:  float
    signal:         str
    # 멀티 호라이즌 경로 (P50)
    path_horizons: list[int]  = field(default_factory=list)
    path_p10:      list[float] = field(default_factory=list)
    path_p50:      list[float] = field(default_factory=list)
    path_p90:      list[float] = field(default_factory=list)
    # 역사적 에피소드 참조
    episode_returns: dict = field(default_factory=dict)  # {date: {h: ret}}
    # KNN 아날로그
    analogs:    list[dict] = field(default_factory=list)
    n_analogs:  int = 0
    bootstrap_n: int = 5000


@dataclass
class DashboardOutput:
    """전체 의사결정 대시보드."""
    current_price:   float
    regime_name:     str
    vol_20d:         float
    drawdown:        float
    zscore:          float
    era_battery:     float           # 0=스테인리스 에라, 1=배터리 에라
    # EVT 꼬리 리스크
    evt_var99_up:    float
    evt_var99_dn:    float
    evt_es99:        float
    tail_risk_level: str
    # 시나리오별 결과
    scenarios:       dict[str, ScenarioResult]
    # 확률가중 종합 뷰
    total_prob:         float        # 전체 시나리오 합산 확률
    combined_p10:       float
    combined_p50:       float
    combined_p90:       float
    combined_exp_ret:   float        # 확률가중 기대 수익률
    # 의사결정 지원
    recommendation:  str
    stop_loss:       float
    take_profit:     float
    worst_case:      float
    best_case:       float
    risk_reward:     float
    # 유사 과거 구간
    top_analogs:     list[dict]


# ────────────────────────────────────────────────────────────────
# 1. 시나리오 발생 확률 추정기
# ────────────────────────────────────────────────────────────────

class ScenarioProbabilityEstimator:
    """
    현재 시장 상태 + 에라에서 각 시나리오 발생 확률 추정.

    신호 체계:
    - vol_20d:  높을수록 스퀴즈/위기 확률 ↑
    - drawdown: 큰 낙폭 = 가격 낮음 → 공급충격 인센티브 ↑
    - zscore:   극단 과매도 = 반등/스퀴즈 ↑
    - era:      배터리 에라 = EV 관련 시나리오 비중 ↑
    - ret_21d:  최근 급락 = 침체/붕괴 확률 ↑
    - regime:   위기 레짐 = 극단 시나리오 가중
    """

    # 연간 기준 발생 확률 (역사적 빈도)
    BASE_ANNUAL_PROB = {
        "indonesia_ban":     0.06,   # 2014, 2019 → 약 5-6년 주기
        "china_ev_collapse": 0.07,
        "russia_sanctions":  0.04,
        "short_squeeze":     0.025,  # 2022만 해당 → 매우 희귀
        "macro_recession":   0.07,   # 2008, 2015, 2020 → ~5-8년 주기
        "stainless_boom":    0.05,
    }

    def estimate_all(
        self,
        feature_row: pd.Series,
        era_battery: float,
    ) -> dict[str, float]:
        """
        각 시나리오의 현재 시점 발생 확률 반환 (0~1).
        """
        vol    = float(feature_row.get("vol_20d", 0.3))
        dd     = float(feature_row.get("drawdown", 0.0))
        zsc    = float(feature_row.get("zscore_252d", 0.0))
        regime = int(feature_row.get("regime", 1)) if "regime" in feature_row.index else 1
        ret21  = float(feature_row.get("ret_21d", 0.0))
        hurst  = float(feature_row.get("hurst_exponent", 0.5))

        # 위기 레짐 배수
        crisis_mult = {0: 0.7, 1: 1.0, 2: 1.8}.get(regime, 1.0)

        probs = {}

        # ── 인도네시아 수출 금지 ──────────────────────────────
        p = self.BASE_ANNUAL_PROB["indonesia_ban"]
        # 가격이 낮을 때(zscore < 0) 금지 인센티브 높음 (광산 수익 보호)
        if zsc < -1.0:
            p *= 1.8
        elif zsc < 0:
            p *= 1.2
        # 배터리 에라에서 NPI 공급 중요성 증가
        p *= (0.5 + era_battery)          # era=0 → ×0.5, era=1 → ×1.5
        probs["indonesia_ban"] = float(np.clip(p, 0.01, 0.35))

        # ── 중국 EV 수요 붕괴 ────────────────────────────────
        p = self.BASE_ANNUAL_PROB["china_ev_collapse"]
        # 배터리 에라에서만 의미 있음
        p *= max(0.05, era_battery * 2.0)
        if vol > 0.35:
            p *= 1.5
        if ret21 < -0.10:
            p *= 1.8
        p *= crisis_mult
        probs["china_ev_collapse"] = float(np.clip(p, 0.005, 0.40))

        # ── 러시아 제재 확대 ──────────────────────────────────
        p = self.BASE_ANNUAL_PROB["russia_sanctions"]
        # 고변동 = 이미 지정학 리스크 반영 중
        if vol > 0.40:
            p *= 1.4
        probs["russia_sanctions"] = float(np.clip(p, 0.01, 0.20))

        # ── 숏 스퀴즈 재현 ───────────────────────────────────
        p = self.BASE_ANNUAL_PROB["short_squeeze"]
        # 핵심 트리거: 고변동 + 극단 과매도 + 큰 낙폭
        if vol > 0.50:
            p *= 3.0
        if zsc < -2.0:
            p *= 2.5
        if dd < -0.25:
            p *= 2.0
        # Hurst < 0.4: 평균회귀 강도 높음 → 반등 가능성
        if hurst < 0.4:
            p *= 1.5
        p *= crisis_mult
        probs["short_squeeze"] = float(np.clip(p, 0.002, 0.25))

        # ── 글로벌 경기침체 ──────────────────────────────────
        p = self.BASE_ANNUAL_PROB["macro_recession"]
        if vol > 0.40:
            p *= 1.6
        if ret21 < -0.12:
            p *= 1.9
        if zsc < -1.5 and vol > 0.30:
            p *= 1.4
        p *= crisis_mult
        probs["macro_recession"] = float(np.clip(p, 0.01, 0.40))

        # ── 스테인리스 수요 급등 ─────────────────────────────
        p = self.BASE_ANNUAL_PROB["stainless_boom"]
        # 스테인리스 에라에서만 유의미
        p *= max(0.05, (1.0 - era_battery) * 2.0)
        if vol < 0.25 and regime == 0:
            p *= 1.5
        if ret21 > 0.05:
            p *= 1.3
        probs["stainless_boom"] = float(np.clip(p, 0.002, 0.25))

        return probs


# ────────────────────────────────────────────────────────────────
# 2. 역사적 에피소드 핀너
# ────────────────────────────────────────────────────────────────

class EpisodePinner:
    """
    SCENARIO_CATALOG의 historical_refs 날짜 근처의
    실제 가격 경로를 feature_df에서 추출.

    KNN 아날로그보다 직접적인 시나리오 근거 제공.
    """

    def extract_episodes(
        self,
        feature_df: pd.DataFrame,
        event_dates: list[str],
        horizons: list[int],
        window_days: int = 10,
    ) -> dict[str, dict[int, float]]:
        """
        각 이벤트 날짜 근방에서 horizons 별 실제 수익률 반환.
        반환: {date_str: {horizon: return}}
        """
        if "time" not in feature_df.columns:
            return {}

        df = feature_df.reset_index(drop=True)
        try:
            times = pd.to_datetime(df["time"]).dt.tz_localize(None)
        except Exception:
            try:
                times = pd.to_datetime(df["time"]).dt.tz_convert(None)
            except Exception:
                return {}

        results = {}
        for date_str in event_dates:
            try:
                target = pd.Timestamp(date_str)
            except Exception:
                continue

            # window 내에서 가장 가까운 날짜 찾기
            diffs = (times - target).abs()
            min_diff = diffs.min()
            if min_diff.days > window_days:
                continue

            idx = int(diffs.idxmin())
            episode = {}
            base_price = float(df["close"].iloc[idx])

            for h in horizons:
                end_idx = idx + h
                if end_idx >= len(df):
                    continue
                end_price = float(df["close"].iloc[end_idx])
                episode[h] = end_price / base_price - 1

            if episode:
                results[date_str] = episode

        return results


# ────────────────────────────────────────────────────────────────
# 3. 역사적 아날로그 매칭 (에라 가중치 포함)
# ────────────────────────────────────────────────────────────────

class HistoricalAnalogFinder:
    """
    현재 시장 상태와 유사한 과거 구간을 비정형으로 탐색.
    에라 가중치: 같은 에라의 과거 구간에 높은 유사도 부여.
    """

    ANALOG_FEATURES = [
        "vol_20d", "drawdown", "zscore_252d", "hurst_exponent",
        "ret_21d", "mom_score",
    ]
    FALLBACK = {
        "zscore_252d":    0.0,
        "hurst_exponent": 0.5,
        "drawdown":       0.0,
        "mom_score":      0.0,
    }
    # 에라 전환 날짜
    ERA_START = pd.Timestamp("2019-01-01")
    ERA_END   = pd.Timestamp("2022-01-01")

    def __init__(self, k: int = 25, min_gap_days: int = 63):
        self.k            = k
        self.min_gap_days = min_gap_days

    def _era_factor(self, analog_time: pd.Timestamp, current_era: float) -> float:
        """에라 유사도 가중치 (같은 에라면 boost)."""
        if analog_time < self.ERA_START:
            analog_era = 0.0
        elif analog_time > self.ERA_END:
            analog_era = 1.0
        else:
            span = (self.ERA_END - self.ERA_START).days
            analog_era = (analog_time - self.ERA_START).days / span
        era_sim = 1.0 - abs(analog_era - current_era)   # 0~1
        return 0.5 + era_sim * 1.0                       # 0.5~1.5 배수

    def find(
        self,
        feature_df: pd.DataFrame,
        horizon_days: int = 21,
        era_battery: float = 0.5,
        regime_filter: Optional[int] = None,  # 같은 레짐만 탐색
    ) -> list[dict]:
        df = feature_df.copy().reset_index(drop=True)
        available = [f for f in self.ANALOG_FEATURES if f in df.columns]
        if len(available) < 3:
            return []

        for col in available:
            df[col] = df[col].fillna(self.FALLBACK.get(col, 0.0))

        feat_mat = df[available].values.astype(float)
        mu  = feat_mat.mean(axis=0)
        sd  = feat_mat.std(axis=0) + 1e-9
        norm = (feat_mat - mu) / sd

        current_vec = norm[-1:, :]
        lookback_end = len(df) - horizon_days - 5
        if lookback_end < 60:
            return []

        past_norm = norm[:lookback_end]
        dists = cdist(current_vec, past_norm, metric="euclidean")[0]

        # 시간 파싱
        has_time = "time" in df.columns
        if has_time:
            try:
                times = pd.to_datetime(df["time"]).dt.tz_localize(None)
            except Exception:
                try:
                    times = pd.to_datetime(df["time"]).dt.tz_convert(None)
                except Exception:
                    has_time = False

        order = np.argsort(dists)
        analogs = []
        used_indices = []

        for idx in order:
            if any(abs(idx - u) < self.min_gap_days for u in used_indices):
                continue
            if idx + horizon_days >= len(df):
                continue

            # 레짐 필터
            if regime_filter is not None and "regime" in df.columns:
                if int(df["regime"].iloc[idx]) != regime_filter:
                    continue

            fwd_ret = float(df["close"].iloc[idx + horizon_days] / df["close"].iloc[idx] - 1)

            date_str = str(idx)
            era_boost = 1.0
            if has_time:
                try:
                    t = times.iloc[idx]
                    date_str = str(t)[:10]
                    era_boost = self._era_factor(t, era_battery)
                except Exception:
                    pass

            # 에라 가중치 적용: era_boost 낮으면 실질 거리 증가
            adj_dist = float(dists[idx]) / era_boost

            analogs.append({
                "date":       date_str,
                "idx":        int(idx),
                "distance":   float(dists[idx]),
                "adj_distance": adj_dist,
                "similarity": float(np.exp(-adj_dist)),
                "fwd_return": fwd_ret,
                "price":      float(df["close"].iloc[idx]),
                "vol_20d":    float(df["vol_20d"].iloc[idx]) if "vol_20d" in df.columns else 0.3,
                "regime":     int(df["regime"].iloc[idx]) if "regime" in df.columns else 1,
                "era_boost":  float(era_boost),
            })
            used_indices.append(idx)

            if len(analogs) >= self.k:
                break

        # 조정 거리 기준으로 재정렬
        analogs.sort(key=lambda x: x["adj_distance"])
        return analogs


# ────────────────────────────────────────────────────────────────
# 4. 부트스트랩 시나리오 프라이서
# ────────────────────────────────────────────────────────────────

class ScenarioPricer:
    """
    에피소드 수익률 + KNN 아날로그 혼합 → 부트스트랩 가격 분포.
    에피소드(실제 이벤트)에 3× 가중치 부여.
    """

    def __init__(self, n_bootstrap: int = 5000, seed: int = 42):
        self.n_bootstrap = n_bootstrap
        self.rng = np.random.default_rng(seed)

    def price_distribution(
        self,
        current_price: float,
        analog_returns: np.ndarray,
        episode_returns: np.ndarray,   # 실제 역사적 에피소드 수익률
        shock_mid:   float,
        shock_range: tuple,
        scenario_name: str = "",
    ) -> dict:
        """
        에피소드(3× 가중) + 아날로그 혼합 부트스트랩.
        에피소드가 없으면 아날로그만 사용.
        충격은 삼각분포로 randomize.
        """
        # 에피소드 3× 복제 (직접적 역사적 증거 강조)
        if len(episode_returns) > 0:
            combined = np.concatenate([
                np.tile(episode_returns, 3),  # 3× 가중
                analog_returns,
            ])
        elif len(analog_returns) > 0:
            combined = analog_returns
        else:
            combined = np.array([0.0])

        n = self.n_bootstrap
        boot_base = self.rng.choice(combined, size=n, replace=True)

        # 충격: 삼각분포 (중간값 bias)
        lo, hi = shock_range
        # 삼각분포 중간값 클램프 (lo <= mid <= hi)
        mid_tri = float(np.clip(shock_mid, lo, hi))
        shocks = self.rng.triangular(lo, mid_tri, hi, n)

        boot_rets = boot_base + shocks

        pcts = np.percentile(boot_rets, [5, 10, 25, 50, 75, 90, 95])
        p25, p50, p75 = pcts[2], pcts[3], pcts[4]
        upside_ratio = (p75 - p50) / (max(p50 - p25, 1e-9))
        tail_risk_pct = float(np.mean(boot_rets < -0.20) * 100)

        try:
            kde = gaussian_kde(boot_rets, bw_method="scott")
        except Exception:
            kde = None

        return {
            "ret_p5":  float(pcts[0]),
            "ret_p10": float(pcts[1]),
            "ret_p25": float(pcts[2]),
            "ret_p50": float(pcts[3]),
            "ret_p75": float(pcts[4]),
            "ret_p90": float(pcts[5]),
            "ret_p95": float(pcts[6]),
            "price_p10": float(current_price * (1 + pcts[1])),
            "price_p25": float(current_price * (1 + pcts[2])),
            "price_p50": float(current_price * (1 + pcts[3])),
            "price_p75": float(current_price * (1 + pcts[4])),
            "price_p90": float(current_price * (1 + pcts[5])),
            "upside_ratio":  float(upside_ratio),
            "tail_risk_pct": float(tail_risk_pct),
            "boot_rets": boot_rets,
            "kde": kde,
        }


# ────────────────────────────────────────────────────────────────
# 5. EVT 꼬리 리스크
# ────────────────────────────────────────────────────────────────

class TailRiskAnalyzer:
    """
    GPD(Generalized Pareto Distribution)으로 꼬리 리스크 계산.
    VaR(99%) + ES(Expected Shortfall, CVaR).
    """

    def __init__(self, threshold_pct: float = 0.05):
        self.threshold_pct = threshold_pct
        self._dn_params = None
        self._up_params = None
        self._threshold_dn = None
        self._threshold_up = None

    def fit(self, price_series: pd.Series):
        ret = price_series.pct_change().dropna()

        u_dn = abs(ret.quantile(self.threshold_pct))
        exc_dn = abs(ret[ret < -u_dn]) - u_dn
        if len(exc_dn) >= 10:
            self._dn_params    = genpareto.fit(exc_dn, floc=0)
            self._threshold_dn = u_dn

        u_up = ret.quantile(1 - self.threshold_pct)
        exc_up = ret[ret > u_up] - u_up
        if len(exc_up) >= 10:
            self._up_params    = genpareto.fit(exc_up, floc=0)
            self._threshold_up = u_up

    def var_es(self, confidence: float = 0.99) -> dict:
        results = {}
        n_total = 2000
        n_exc   = int(n_total * self.threshold_pct)

        if self._dn_params and self._threshold_dn is not None:
            c, loc, scale = self._dn_params
            p_exc = 1 - confidence
            var_excess = genpareto.ppf(
                1 - p_exc * n_total / n_exc, c, loc=loc, scale=scale
            )
            var_99 = -(self._threshold_dn + float(var_excess))
            es_excess = genpareto.mean(c, loc=loc, scale=scale) if c < 1 else float(var_excess) * 2
            results["var_dn"] = float(var_99)
            results["es_dn"]  = float(-(self._threshold_dn + es_excess))
        else:
            results["var_dn"] = -0.15
            results["es_dn"]  = -0.22

        if self._up_params and self._threshold_up is not None:
            c, loc, scale = self._up_params
            p_exc = 1 - confidence
            var_excess = genpareto.ppf(
                1 - p_exc * n_total / n_exc, c, loc=loc, scale=scale
            )
            results["var_up"] = float(self._threshold_up + float(var_excess))
        else:
            results["var_up"] = 0.15

        return results

    def classify_tail_level(self, var_dn: float, current_vol: float) -> str:
        if current_vol > 0.60 or abs(var_dn) > 0.30:
            return "L3-BlackSwan"
        elif current_vol > 0.35 or abs(var_dn) > 0.20:
            return "L2-Alert"
        elif current_vol > 0.25 or abs(var_dn) > 0.12:
            return "L1-Watch"
        return "L0-Normal"


# ────────────────────────────────────────────────────────────────
# 6. 의사결정 지원
# ────────────────────────────────────────────────────────────────

class DecisionSupport:
    """확률가중 기대값 + 비대칭 손익비 → Buy/Hold/Sell."""

    def compute(
        self,
        current_price:    float,
        scenario_results: dict[str, ScenarioResult],
        tail_risk:        dict,
        vol_20d:          float,
    ) -> dict:
        # ── 확률가중 기대 수익률 ──
        total_prob = sum(r.probability for r in scenario_results.values())
        if total_prob > 0:
            exp_ret = sum(
                r.ret_p50 * r.probability for r in scenario_results.values()
            ) / total_prob
        else:
            exp_ret = 0.0

        # ── 확률가중 분포 (종합 뷰) ──
        if total_prob > 0:
            comb_p10 = sum(
                r.price_p10 * r.probability for r in scenario_results.values()
            ) / total_prob
            comb_p50 = sum(
                r.price_p50 * r.probability for r in scenario_results.values()
            ) / total_prob
            comb_p90 = sum(
                r.price_p90 * r.probability for r in scenario_results.values()
            ) / total_prob
        else:
            comb_p10 = current_price * 0.80
            comb_p50 = current_price
            comb_p90 = current_price * 1.20

        # ── 손절/익절가 (방향별 분리) ──
        down_p10 = [r.price_p10 for r in scenario_results.values() if r.ret_p50 < 0]
        up_p90   = [r.price_p90 for r in scenario_results.values() if r.ret_p50 > 0]

        stop_loss   = float(np.median(down_p10)) if down_p10 else current_price * 0.82
        take_profit = float(np.median(up_p90))   if up_p90  else current_price * 1.18

        # 경계 보장
        stop_loss   = min(stop_loss,   current_price * 0.98)
        take_profit = max(take_profit, current_price * 1.02)

        # ── 최악/최선 ──
        all_p10 = [r.price_p10 for r in scenario_results.values()]
        all_p90 = [r.price_p90 for r in scenario_results.values()]
        worst_case = min(all_p10) if all_p10 else current_price * 0.60
        best_case  = max(all_p90) if all_p90 else current_price * 1.40
        evt_worst  = current_price * (1 + tail_risk.get("var_dn", -0.20))
        worst_case = min(worst_case, evt_worst)

        # ── 손익비 ──
        upside   = take_profit - current_price
        downside = current_price - stop_loss
        rr_ratio = upside / max(downside, 1.0)

        # ── 추천 ──
        var_dn_abs = abs(tail_risk.get("var_dn", -0.15))
        if vol_20d > 0.60:
            rec = "HOLD" if exp_ret > 0 else "SELL"
        elif exp_ret > 0.08 and rr_ratio > 1.5:
            rec = "BUY"
        elif exp_ret < -0.08 or (rr_ratio < 0.7 and var_dn_abs > 0.20):
            rec = "SELL"
        else:
            rec = "HOLD"

        return {
            "recommendation": rec,
            "stop_loss":      float(stop_loss),
            "take_profit":    float(take_profit),
            "worst_case":     float(worst_case),
            "best_case":      float(best_case),
            "risk_reward":    float(rr_ratio),
            "exp_ret":        float(exp_ret),
            "total_prob":     float(total_prob),
            "combined_p10":   float(comb_p10),
            "combined_p50":   float(comb_p50),
            "combined_p90":   float(comb_p90),
        }


# ────────────────────────────────────────────────────────────────
# 7. 메인 시나리오 엔진
# ────────────────────────────────────────────────────────────────

# 멀티 호라이즌 표준 경로
PATH_HORIZONS = [5, 10, 21, 42, 63]


class ScenarioEngine:
    """
    What-if + 블랙스완 의사결정 지원 통합 엔진.

    사용법:
        engine = ScenarioEngine()
        engine.fit(feature_df, price_series)
        dashboard = engine.run_dashboard(feature_df, horizon_days=21)
        engine.print_dashboard(dashboard)
    """

    def __init__(self, k_analogs: int = 25, n_bootstrap: int = 5000):
        self.k_analogs     = k_analogs
        self.n_bootstrap   = n_bootstrap
        self.analog_finder = HistoricalAnalogFinder(k=k_analogs)
        self.pricer        = ScenarioPricer(n_bootstrap=n_bootstrap)
        self.tail_risk     = TailRiskAnalyzer()
        self.prob_est      = ScenarioProbabilityEstimator()
        self.ep_pinner     = EpisodePinner()
        self.decision      = DecisionSupport()
        self._fitted       = False

    def fit(self, feature_df: pd.DataFrame, price_series: pd.Series):
        self.tail_risk.fit(price_series)
        self._fitted = True
        logger.info(f"ScenarioEngine 학습 완료: {len(price_series)}개")

    def _current_era(self, feature_df: pd.DataFrame) -> float:
        """현재 시점의 에라 값 (0=스테인리스, 1=배터리)."""
        last = feature_df.iloc[-1]
        # feature_engineering_v2 era_battery가 있으면 사용
        if "era_battery" in last.index:
            return float(last["era_battery"])
        # 없으면 시간에서 추정
        if "time" in last.index:
            try:
                t = pd.Timestamp(str(last["time"])[:10])
                era_start = pd.Timestamp("2019-01-01")
                era_end   = pd.Timestamp("2022-01-01")
                if t < era_start:
                    return 0.0
                elif t > era_end:
                    return 1.0
                else:
                    return (t - era_start).days / (era_end - era_start).days
            except Exception:
                pass
        return 1.0  # 기본값: 현재(2026)는 배터리 에라

    def _run_single_scenario(
        self,
        feature_df:     pd.DataFrame,
        cat:            dict,
        probability:    float,
        era_battery:    float,
        horizon_days:   int,
        all_horizons:   list[int],
    ) -> ScenarioResult:
        """단일 시나리오 분석 + 멀티 호라이즌 경로."""
        current_price = float(feature_df["close"].iloc[-1])
        cat_name   = cat["name"]
        shock_mid  = cat["shock_mid"]
        shock_range = cat["shock_range"]
        hist_refs  = cat.get("historical_refs", [])

        # ── 에피소드 핀닝 (모든 호라이즌) ──
        ep_returns = self.ep_pinner.extract_episodes(
            feature_df, hist_refs, all_horizons
        )

        # ── KNN 아날로그 (target horizon) ──
        analogs = self.analog_finder.find(
            feature_df, horizon_days, era_battery
        )
        analog_rets = np.array([a["fwd_return"] for a in analogs]) if analogs else np.array([])

        # ── 에피소드 수익률 (target horizon) ──
        ep_rets_h = np.array([
            v[horizon_days] for v in ep_returns.values()
            if horizon_days in v
        ])

        # ── 메인 분포 ──
        dist = self.pricer.price_distribution(
            current_price = current_price,
            analog_returns = analog_rets,
            episode_returns = ep_rets_h,
            shock_mid   = shock_mid,
            shock_range = shock_range,
            scenario_name = cat_name,
        )

        # ── 멀티 호라이즌 경로 ──
        path_p10, path_p50, path_p90 = [], [], []
        for h in all_horizons:
            if h == horizon_days:
                path_p10.append(dist["price_p10"])
                path_p50.append(dist["price_p50"])
                path_p90.append(dist["price_p90"])
                continue

            # h별 아날로그 수익률 (캐시 없이 재계산 — 빠름)
            analogs_h = self.analog_finder.find(feature_df, h, era_battery)
            a_rets_h  = np.array([a["fwd_return"] for a in analogs_h]) if analogs_h else np.array([])
            ep_rets_h2 = np.array([
                v[h] for v in ep_returns.values() if h in v
            ])

            # 충격 스케일: 시간 제곱근 비례 (Brownian motion 근사)
            scale = (h / max(horizon_days, 1)) ** 0.5
            sh_mid_h = shock_mid * scale
            sh_lo    = shock_range[0] * scale
            sh_hi    = shock_range[1] * scale

            dist_h = self.pricer.price_distribution(
                current_price, a_rets_h, ep_rets_h2,
                sh_mid_h, (sh_lo, sh_hi), cat_name,
            )
            path_p10.append(dist_h["price_p10"])
            path_p50.append(dist_h["price_p50"])
            path_p90.append(dist_h["price_p90"])

        # ── 신호 ──
        p50_ret = dist["ret_p50"]
        upside  = dist["upside_ratio"]
        if p50_ret > 0.12 and upside > 1.3:
            signal = "강한상승"
        elif p50_ret > 0.03:
            signal = "상승"
        elif p50_ret < -0.12 and upside < 0.8:
            signal = "강한하락"
        elif p50_ret < -0.03:
            signal = "하락"
        else:
            signal = "중립"

        return ScenarioResult(
            scenario_name   = cat_name,
            current_price   = current_price,
            horizon_days    = horizon_days,
            probability     = probability,
            ret_p10  = dist["ret_p10"],
            ret_p25  = dist["ret_p25"],
            ret_p50  = dist["ret_p50"],
            ret_p75  = dist["ret_p75"],
            ret_p90  = dist["ret_p90"],
            price_p10 = dist["price_p10"],
            price_p25 = dist["price_p25"],
            price_p50 = dist["price_p50"],
            price_p75 = dist["price_p75"],
            price_p90 = dist["price_p90"],
            upside_ratio   = dist["upside_ratio"],
            tail_risk_pct  = dist["tail_risk_pct"],
            signal         = signal,
            path_horizons  = all_horizons,
            path_p10       = path_p10,
            path_p50       = path_p50,
            path_p90       = path_p90,
            episode_returns = ep_returns,
            analogs        = analogs[:5],
            n_analogs      = len(analogs),
            bootstrap_n    = self.n_bootstrap,
        )

    def run_dashboard(
        self,
        feature_df:       pd.DataFrame,
        horizon_days:     int = 21,
        scenario_keys:    list[str] = None,
        custom_scenarios: list[ScenarioSpec] = None,
    ) -> DashboardOutput:
        current_price = float(feature_df["close"].iloc[-1])
        last = feature_df.iloc[-1]

        vol_20d  = float(last.get("vol_20d",  0.3))
        drawdown = float(last.get("drawdown", 0.0))
        zscore   = float(last.get("zscore_252d", 0.0))
        regime   = int(last.get("regime", 1)) if "regime" in last.index else 1

        era_battery  = self._current_era(feature_df)
        regime_names = {0: "저변동(Normal)", 1: "고변동(Elevated)", 2: "위기(Crisis)"}
        regime_name  = regime_names.get(regime, "Unknown")

        tail      = self.tail_risk.var_es(0.99)
        tail_level = self.tail_risk.classify_tail_level(tail["var_dn"], vol_20d)

        # ── 시나리오 확률 추정 ──
        probs = self.prob_est.estimate_all(last, era_battery)

        # ── 멀티 호라이즌 목록 (target horizon 포함) ──
        all_horizons = sorted(set(PATH_HORIZONS + [horizon_days]))

        # ── 시나리오 실행 ──
        keys = scenario_keys or list(SCENARIO_CATALOG.keys())
        scenario_results = {}

        for key in keys:
            cat = SCENARIO_CATALOG[key]
            prob = probs.get(key, 0.05)
            logger.info(f"시나리오: {cat['name']} (확률={prob:.1%}, D+{horizon_days})")
            scenario_results[key] = self._run_single_scenario(
                feature_df, cat, prob, era_battery, horizon_days, all_horizons
            )

        if custom_scenarios:
            for spec in custom_scenarios:
                cat_custom = {
                    "name": spec.name,
                    "shock_mid": spec.shock_mid,
                    "shock_range": spec.shock_range,
                    "historical_refs": spec.historical_refs,
                }
                scenario_results[spec.name] = self._run_single_scenario(
                    feature_df, cat_custom, 0.05, era_battery, horizon_days, all_horizons
                )

        # ── 의사결정 ──
        dec = self.decision.compute(current_price, scenario_results, tail, vol_20d)

        # ── 상위 아날로그 ──
        all_analogs = []
        seen_dates  = set()
        for res in scenario_results.values():
            for a in res.analogs:
                if a["date"] not in seen_dates:
                    all_analogs.append(a)
                    seen_dates.add(a["date"])
        top_analogs = sorted(all_analogs, key=lambda x: x["similarity"], reverse=True)[:5]

        return DashboardOutput(
            current_price   = current_price,
            regime_name     = regime_name,
            vol_20d         = vol_20d,
            drawdown        = drawdown,
            zscore          = zscore,
            era_battery     = era_battery,
            evt_var99_up    = tail.get("var_up", 0.15),
            evt_var99_dn    = tail.get("var_dn", -0.15),
            evt_es99        = tail.get("es_dn", -0.22),
            tail_risk_level = tail_level,
            scenarios       = scenario_results,
            total_prob      = dec["total_prob"],
            combined_p10    = dec["combined_p10"],
            combined_p50    = dec["combined_p50"],
            combined_p90    = dec["combined_p90"],
            combined_exp_ret = dec["exp_ret"],
            recommendation  = dec["recommendation"],
            stop_loss       = dec["stop_loss"],
            take_profit     = dec["take_profit"],
            worst_case      = dec["worst_case"],
            best_case       = dec["best_case"],
            risk_reward     = dec["risk_reward"],
            top_analogs     = top_analogs,
        )

    # ────────────────────────────────────────────────────────────
    # 출력 포맷터
    # ────────────────────────────────────────────────────────────

    @staticmethod
    def print_dashboard(d: DashboardOutput, horizon_days: int = 21):
        W = 72
        SIGNAL_ICON = {
            "강한상승": "▲▲",
            "상승":    "▲ ",
            "중립":    "━ ",
            "하락":    "▼ ",
            "강한하락": "▼▼",
        }
        REC_ICON = {"BUY": "● BUY ", "HOLD": "○ HOLD", "SELL": "● SELL"}
        era_str = f"{d.era_battery:.1f} ({'배터리 에라' if d.era_battery > 0.7 else '스테인리스 에라' if d.era_battery < 0.3 else '전환기'})"

        print("\n" + "=" * W)
        print(f"  LME 니켈 시나리오 대시보드  [D+{horizon_days}]")
        print("=" * W)
        print(f"  현재가: ${d.current_price:>10,.0f}/MT  |  레짐: {d.regime_name}")
        print(f"  변동성: {d.vol_20d:.1%}  |  낙폭: {d.drawdown:.1%}  |  Z-score: {d.zscore:+.2f}σ")
        print(f"  에  라: {era_str}")
        print(f"  꼬리위험: {d.tail_risk_level}")
        print(f"  EVT VaR(99%): 상방 +{d.evt_var99_up:.1%}  |  하방 {d.evt_var99_dn:.1%}")
        print(f"  ES(99%,손실기대): {d.evt_es99:.1%}  →  ${d.current_price*(1+d.evt_es99):,.0f}")

        # ── 시나리오 확률 매트릭스 ──
        print("\n" + "-" * W)
        print(f"  시나리오 분석 [D+{horizon_days} 가격 분포, $/MT]")
        print("-" * W)
        print(f"  {'시나리오':<20} {'확률':>5}  {'신호':>4}  {'P10':>8} {'P50':>8} {'P90':>8}  {'꼬리':>5}")
        print("-" * W)

        for key, r in d.scenarios.items():
            icon = SIGNAL_ICON.get(r.signal, "? ")
            prob_str = f"{r.probability:.1%}"
            print(
                f"  {r.scenario_name:<20} {prob_str:>5}  {icon}  "
                f"${r.price_p10:>7,.0f} ${r.price_p50:>7,.0f} ${r.price_p90:>7,.0f}"
                f"  {r.tail_risk_pct:>4.1f}%"
            )

        # 확률가중 종합
        print("-" * W)
        total_str = f"{d.total_prob:.1%}"
        print(
            f"  {'[확률가중 종합]':<20} {total_str:>5}  ━   "
            f"${d.combined_p10:>7,.0f} ${d.combined_p50:>7,.0f} ${d.combined_p90:>7,.0f}"
            f"  {'—':>5}"
        )

        # ── 멀티 호라이즌 경로 ──
        # PATH_HORIZONS 중 주요 시나리오만 표시
        key_scenarios = [
            k for k in d.scenarios
            if k in ("indonesia_ban", "china_ev_collapse", "short_squeeze", "macro_recession")
        ]
        if key_scenarios:
            first_res = d.scenarios[key_scenarios[0]]
            hs = first_res.path_horizons
            if hs:
                print("\n" + "-" * W)
                print(f"  멀티 호라이즌 P50 경로  [$/MT]")
                header = f"  {'시나리오':<20}" + "".join(f"  D+{h:>2}" for h in hs)
                print(header)
                print("-" * W)
                for key in key_scenarios:
                    r = d.scenarios[key]
                    row = f"  {r.scenario_name:<20}"
                    for p50 in r.path_p50:
                        row += f"  {p50:>6,.0f}"
                    print(row)

        # ── 역사적 에피소드 참조 ──
        has_episodes = any(
            r.episode_returns for r in d.scenarios.values()
        )
        if has_episodes:
            print("\n" + "-" * W)
            print("  역사적 에피소드 참조  [실제 가격 경로]")
            print(f"  {'시나리오':<20}  {'날짜':<12}" + "".join(
                f"  D+{h:>2}" for h in PATH_HORIZONS
            ))
            print("-" * W)
            for key, r in d.scenarios.items():
                if not r.episode_returns:
                    continue
                for date_str, ep in r.episode_returns.items():
                    row = f"  {r.scenario_name:<20}  {date_str:<12}"
                    for h in PATH_HORIZONS:
                        ret = ep.get(h)
                        if ret is not None:
                            row += f"  {ret:>+5.1%}"
                        else:
                            row += "      N/A"
                    print(row)

        # ── 의사결정 지원 ──
        print("\n" + "-" * W)
        print("  [ 의사결정 지원 ]")
        rec_icon = REC_ICON.get(d.recommendation, d.recommendation)
        print(f"  추천:             {rec_icon}")
        print(f"  확률가중 기대수익: {d.combined_exp_ret:+.2%}")
        print(f"  손절가:  ${d.stop_loss:>10,.0f}  ({(d.stop_loss/d.current_price-1):+.1%})")
        print(f"  익절가:  ${d.take_profit:>10,.0f}  ({(d.take_profit/d.current_price-1):+.1%})")
        print(f"  손익비:  {d.risk_reward:.2f}  (>1.5 = 매력적)")
        print(f"  최선:    ${d.best_case:>10,.0f}  ({(d.best_case/d.current_price-1):+.1%})")
        print(f"  최악:    ${d.worst_case:>10,.0f}  ({(d.worst_case/d.current_price-1):+.1%})")

        # ── KNN 유사 과거 구간 ──
        if d.top_analogs:
            print("\n" + "-" * W)
            print("  유사 과거 구간 Top-5  [에라 가중 KNN]")
            print(f"  {'날짜':<12} {'유사도':>6}  {'당시가격':>10}  {'선도수익률':>10}  에라boost")
            for a in d.top_analogs:
                boost = a.get("era_boost", 1.0)
                print(
                    f"  {a['date']:<12} {a['similarity']:>6.2f}"
                    f"  ${a['price']:>9,.0f}  {a['fwd_return']:>+9.1%}  ×{boost:.1f}"
                )

        print("=" * W + "\n")


# ────────────────────────────────────────────────────────────────
# 8. 커스텀 시나리오 빌더
# ────────────────────────────────────────────────────────────────

def build_custom_scenario(
    name: str,
    shock_pct: float,
    uncertainty_pct: float = 0.10,
    duration_days: int = 30,
    description: str = "",
    historical_refs: list = None,
) -> ScenarioSpec:
    """
    직접 충격 크기(%)를 지정해 시나리오 생성.

    예:
        build_custom_scenario("인도네시아 강화 금지", shock_pct=+0.30)
        build_custom_scenario("중국 PMI 급락",       shock_pct=-0.15)
        build_custom_scenario("Tsingshan 파산",      shock_pct=+1.50, uncertainty_pct=0.80)
    """
    lo = shock_pct - uncertainty_pct
    hi = shock_pct + uncertainty_pct
    return ScenarioSpec(
        name          = name,
        shock_mid     = float(shock_pct),
        shock_range   = (float(lo), float(hi)),
        duration_days = duration_days,
        description   = description or f"{name}: {shock_pct:+.0%} 충격",
        type          = "CUSTOM",
        direction     = "UP" if shock_pct >= 0 else "DOWN",
        historical_refs = historical_refs or [],
    )


# ────────────────────────────────────────────────────────────────
# 9. 파이프라인 통합 함수
# ────────────────────────────────────────────────────────────────

def run_scenario_analysis(
    feature_df:   pd.DataFrame,
    price_series: pd.Series,
    horizon_days: int = 21,
    custom:       list[ScenarioSpec] = None,
) -> DashboardOutput:
    """파이프라인 진입점."""
    engine = ScenarioEngine(k_analogs=25, n_bootstrap=5000)
    engine.fit(feature_df, price_series)
    dashboard = engine.run_dashboard(
        feature_df,
        horizon_days=horizon_days,
        custom_scenarios=custom,
    )
    ScenarioEngine.print_dashboard(dashboard, horizon_days)
    return dashboard


# ────────────────────────────────────────────────────────────────
# 단독 테스트
# ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys, os
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))
    logger.info("=== 시나리오 엔진 단독 테스트 ===")

    np.random.seed(42)
    n = 2500
    prices = pd.Series(
        15000 * np.cumprod(1 + np.random.normal(0.0002, 0.02, n)),
        name="close",
    )
    dates = pd.date_range("2015-01-01", periods=n, freq="B")
    ret_s = prices.pct_change()
    df = pd.DataFrame({
        "time":           dates.strftime("%Y-%m-%d"),
        "close":          prices.values,
        "vol_20d":        ret_s.rolling(20).std().values * np.sqrt(252),
        "drawdown":       (prices / prices.cummax() - 1).values,
        "zscore_252d":    ((prices - prices.rolling(252).mean()) / prices.rolling(252).std()).values,
        "hurst_exponent": np.full(n, 0.51),
        "ret_21d":        prices.pct_change(21).values,
        "mom_score":      np.random.uniform(-1, 1, n),
        "regime":         np.random.choice([0, 1, 2], n, p=[0.6, 0.3, 0.1]),
    }).dropna()

    result = run_scenario_analysis(df, prices, horizon_days=21)
    logger.success("=== 테스트 완료 ===")
