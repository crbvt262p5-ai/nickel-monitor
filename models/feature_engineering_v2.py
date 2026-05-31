"""
models/feature_engineering_v2.py
D+63 장기 예측 특화 피처 + 레짐 감지
기존 feature_engineering.py를 확장
"""

import pandas as pd
import numpy as np
from loguru import logger
from feature_engineering import (
    build_features as _build_base_features,
    CORE_FEATURES, _rsi
)


# ────────────────────────────────────────────────────────────────
# 1. 장기 예측 피처 추가
# ────────────────────────────────────────────────────────────────

LONG_HORIZON_FEATURES = [
    # 장기 모멘텀
    "ret_42d", "ret_63d", "ret_126d",
    "price_to_ma120", "price_to_ma252",
    "ma60_cross_120",

    # 변동성 구조
    "vol_63d", "vol_term_structure",   # 단기/장기 변동성 비율
    "hurst_exponent",                   # 평균 회귀 vs 추세 강도

    # 레짐
    "regime",           # 0=저변동, 1=고변동, 2=위기
    "regime_duration",  # 현재 레짐 지속 기간

    # 펀더멘털 대용
    "zscore_252d",      # 52주 Z-score (과매수/과매도)
    "drawdown",         # 고점 대비 낙폭
    "recovery_factor",  # 낙폭 회복 속도

    # 계절성 (장기)
    "quarter_sin", "quarter_cos",
    "year_progress",    # 연중 몇 번째 주

    # 자기상관
    "autocorr_5", "autocorr_21",
]

COMBINED_FEATURES = CORE_FEATURES + [f for f in LONG_HORIZON_FEATURES
                                       if f not in CORE_FEATURES]


def build_features_v2(price_df: pd.DataFrame,
                      macro_df: pd.DataFrame = None) -> pd.DataFrame:
    """
    기본 피처 위에 장기 예측 전용 피처 추가.
    D+21, D+42, D+63 타겟 포함.
    """
    df = _build_base_features(price_df, macro_df)
    df = _add_long_horizon_features(df)
    df = _add_regime(df)

    # 추가 타겟
    c = df["close"]
    df["target_42d"] = c.shift(-42) / c - 1   # D+42 수익률
    df["target_63d"] = c.shift(-63) / c - 1   # D+63 수익률
    df["dir_21d"]    = (df["target_21d"] > 0).astype(int)
    df["dir_63d"]    = (df["target_63d"] > 0).astype(int)

    before = len(df)
    df = df.dropna(subset=COMBINED_FEATURES + ["target_1d"])
    logger.info(f"v2 피처 완성: {len(df)}행 (NaN 제거 {before-len(df)}행) | "
                f"피처 수: {len(COMBINED_FEATURES)}")
    return df


def _add_long_horizon_features(df: pd.DataFrame) -> pd.DataFrame:
    c = df["close"]

    # 장기 수익률
    df["ret_42d"]  = c.pct_change(42)
    df["ret_126d"] = c.pct_change(126)

    # 장기 이동평균
    df["ma_252"] = c.rolling(252).mean()
    df["price_to_ma252"] = c / (df["ma_252"] + 1e-9)
    df["ma60_cross_120"] = (df["ma_60"] > df["ma_120"]).astype(int)

    # 장기 변동성
    ret = df["ret_1d"]
    df["vol_63d"] = ret.rolling(63).std() * (252 ** 0.5)

    # 변동성 기간 구조 (단기/장기 비율 — 공포 지수 역할)
    df["vol_term_structure"] = df["vol_20d"] / (df["vol_63d"] + 1e-9)

    # Hurst 지수 (추세 vs 평균회귀 판별)
    df["hurst_exponent"] = c.rolling(100).apply(_hurst_fast, raw=True)

    # 52주 Z-score
    mu252 = c.rolling(252).mean()
    sd252 = c.rolling(252).std()
    df["zscore_252d"] = (c - mu252) / (sd252 + 1e-9)

    # 낙폭 (Drawdown)
    rolling_max = c.rolling(252, min_periods=1).max()
    df["drawdown"] = (c - rolling_max) / (rolling_max + 1e-9)

    # 낙폭 회복 속도 (낙폭 크기 대비 최근 반등)
    df["recovery_factor"] = df["ret_21d"] / (df["drawdown"].abs() + 0.01)

    # 계절성 (분기)
    t = pd.to_datetime(df["time"])
    df["quarter_sin"]  = np.sin(2 * np.pi * t.dt.quarter / 4)
    df["quarter_cos"]  = np.cos(2 * np.pi * t.dt.quarter / 4)
    df["year_progress"] = t.dt.dayofyear / 365

    # 자기상관 (평균회귀 신호)
    df["autocorr_5"]  = ret.rolling(60).apply(lambda x: x.autocorr(lag=5)  or 0, raw=False)
    df["autocorr_21"] = ret.rolling(80).apply(lambda x: x.autocorr(lag=21) or 0, raw=False)

    return df


def _hurst_fast(prices: np.ndarray) -> float:
    """
    R/S 분석으로 Hurst 지수 추정 (빠른 근사).
    H > 0.5 = 추세 지속, H < 0.5 = 평균 회귀, H ≈ 0.5 = 랜덤워크
    """
    if len(prices) < 20 or np.std(prices) == 0:
        return 0.5
    try:
        lags   = [2, 4, 8, 16]
        rs_arr = []
        for lag in lags:
            sub   = prices[:lag]
            mean  = sub.mean()
            dev   = np.cumsum(sub - mean)
            rs    = (dev.max() - dev.min()) / (sub.std() + 1e-9)
            rs_arr.append(rs)
        log_rs   = np.log(np.array(rs_arr) + 1e-9)
        log_lags = np.log(lags)
        h = np.polyfit(log_lags, log_rs, 1)[0]
        return float(np.clip(h, 0.0, 1.0))
    except Exception:
        return 0.5


# ────────────────────────────────────────────────────────────────
# 2. 레짐 감지 (3-state HMM 대용 — 규칙 기반)
# ────────────────────────────────────────────────────────────────

def _add_regime(df: pd.DataFrame) -> pd.DataFrame:
    """
    레짐 분류:
      0 = 저변동 (vol_20d < 0.25 AND drawdown > -0.10)
      1 = 고변동 (vol_20d >= 0.25 AND vol_20d < 0.60)
      2 = 위기   (vol_20d >= 0.60 OR drawdown <= -0.20)
    """
    vol = df["vol_20d"].fillna(0.3)
    dd  = df["drawdown"].fillna(0.0)

    conditions = [
        (vol >= 0.60) | (dd <= -0.20),           # 위기
        (vol >= 0.25) & (vol < 0.60),             # 고변동
    ]
    choices = [2, 1]
    df["regime"] = np.select(conditions, choices, default=0)

    # 레짐 지속 기간 (현재 레짐이 몇 일 연속인지)
    regime_arr = df["regime"].values
    duration   = np.zeros(len(regime_arr), dtype=int)
    cnt        = 1
    for i in range(1, len(regime_arr)):
        cnt = cnt + 1 if regime_arr[i] == regime_arr[i-1] else 1
        duration[i] = cnt
    df["regime_duration"] = duration

    counts = df["regime"].value_counts()
    logger.info(
        f"레짐 분포 — 저변동: {counts.get(0,0)}일 "
        f"| 고변동: {counts.get(1,0)}일 "
        f"| 위기: {counts.get(2,0)}일"
    )
    return df


def get_current_regime(feature_df: pd.DataFrame) -> dict:
    """가장 최근 레짐 상태 반환."""
    row = feature_df.iloc[-1]
    names = {0: "저변동 (Normal)", 1: "고변동 (Elevated)", 2: "위기 (Crisis)"}
    return {
        "regime":         int(row.get("regime", 0)),
        "regime_name":    names.get(int(row.get("regime", 0)), "Unknown"),
        "regime_duration": int(row.get("regime_duration", 0)),
        "vol_20d":        float(row.get("vol_20d", 0)),
        "drawdown":       float(row.get("drawdown", 0)),
        "hurst":          float(row.get("hurst_exponent", 0.5)),
        "zscore":         float(row.get("zscore_252d", 0)),
    }
