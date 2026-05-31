"""
models/feature_engineering.py
앙상블 모델 입력용 피처 생성
Phase 0 수집 데이터 → 모델 입력 벡터
"""

import pandas as pd
import numpy as np
from loguru import logger


# ────────────────────────────────────────────────────────────────
# 1. 메인 피처 빌더
# ────────────────────────────────────────────────────────────────

def build_features(price_df: pd.DataFrame, macro_df: pd.DataFrame = None) -> pd.DataFrame:
    """
    price_df: columns=[time, close, volume] (NI=F 기준)
    macro_df: columns=[time, series_id, value] (FRED 지표, 선택)
    반환: 모델 입력 피처 DataFrame
    """
    df = price_df.copy().sort_values("time").reset_index(drop=True)
    df["close"] = pd.to_numeric(df["close"], errors="coerce")

    logger.info(f"피처 엔지니어링 시작: {len(df)}행")

    df = _add_price_features(df)
    df = _add_volatility_features(df)
    df = _add_momentum_features(df)
    df = _add_calendar_features(df)

    if macro_df is not None and not macro_df.empty:
        df = _merge_macro(df, macro_df)

    # 타겟 변수: 수익률(return) 기반 — 비정상 시계열 가격 직접 예측 방지
    # 추론 시 역산: pred_price = current_close × (1 + pred_return)
    c = df["close"]
    df["target_1d"]  = c.shift(-1)  / c - 1   # D+1  수익률
    df["target_5d"]  = c.shift(-5)  / c - 1   # D+5  수익률
    df["target_21d"] = c.shift(-21) / c - 1   # D+21 수익률

    # 방향성 타겟 (수익률 > 0 이면 상승)
    df["dir_1d"]  = (df["target_1d"]  > 0).astype(int)
    df["dir_5d"]  = (df["target_5d"]  > 0).astype(int)

    before = len(df)
    df = df.dropna(subset=CORE_FEATURES + ["target_1d"])
    logger.info(f"피처 완성: {len(df)}행 (NaN 제거 {before - len(df)}행)")
    return df


# ────────────────────────────────────────────────────────────────
# 2. 피처 그룹별 계산
# ────────────────────────────────────────────────────────────────

def _add_price_features(df: pd.DataFrame) -> pd.DataFrame:
    """수익률·이동평균 피처."""
    c = df["close"]

    df["ret_1d"]   = c.pct_change(1)
    df["ret_3d"]   = c.pct_change(3)
    df["ret_5d"]   = c.pct_change(5)
    df["ret_10d"]  = c.pct_change(10)
    df["ret_21d"]  = c.pct_change(21)
    df["ret_63d"]  = c.pct_change(63)   # 3개월

    df["ma_5"]   = c.rolling(5).mean()
    df["ma_20"]  = c.rolling(20).mean()
    df["ma_60"]  = c.rolling(60).mean()
    df["ma_120"] = c.rolling(120).mean()

    # 현재가 대비 MA 비율 (평균 회귀 신호)
    df["price_to_ma20"]  = c / df["ma_20"]
    df["price_to_ma60"]  = c / df["ma_60"]
    df["price_to_ma120"] = c / df["ma_120"]

    # MA 크로스
    df["ma5_cross_20"]  = (df["ma_5"]  > df["ma_20"]).astype(int)
    df["ma20_cross_60"] = (df["ma_20"] > df["ma_60"]).astype(int)

    # 볼린저 밴드 위치
    roll_std = c.rolling(20).std()
    df["bb_upper"] = df["ma_20"] + 2 * roll_std
    df["bb_lower"] = df["ma_20"] - 2 * roll_std
    df["bb_pos"]   = (c - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"] + 1e-9)

    return df


def _add_volatility_features(df: pd.DataFrame) -> pd.DataFrame:
    """변동성 피처 (GARCH 대용)."""
    ret = df["ret_1d"]

    df["vol_5d"]   = ret.rolling(5).std()  * (252 ** 0.5)
    df["vol_20d"]  = ret.rolling(20).std() * (252 ** 0.5)
    df["vol_60d"]  = ret.rolling(60).std() * (252 ** 0.5)

    # 변동성 레짐 (현재 변동성 / 장기 변동성)
    df["vol_regime"] = df["vol_20d"] / (df["vol_60d"] + 1e-9)

    # Garman-Klass 변동성 (OHLC 있을 때)
    # phase 0에서 OHLC 없으면 스킵
    if all(c in df.columns for c in ["open", "high", "low"]):
        h = np.log(df["high"] / df["close"].shift(1) + 1e-9)
        l = np.log(df["low"]  / df["close"].shift(1) + 1e-9)
        c_ret = np.log(df["close"] / df["close"].shift(1) + 1e-9)
        df["gk_vol"] = np.sqrt(0.5 * h * l - (2 * np.log(2) - 1) * c_ret ** 2)
    else:
        df["gk_vol"] = df["vol_20d"]

    # 급등락 플래그 (3σ 이상)
    mu = ret.rolling(60).mean()
    sd = ret.rolling(60).std()
    df["extreme_up"]   = (ret > mu + 3 * sd).astype(int)
    df["extreme_down"] = (ret < mu - 3 * sd).astype(int)

    return df


def _add_momentum_features(df: pd.DataFrame) -> pd.DataFrame:
    """모멘텀·오실레이터 피처."""
    c = df["close"]

    # RSI
    df["rsi_14"] = _rsi(c, 14)
    df["rsi_28"] = _rsi(c, 28)

    # MACD
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    df["macd"]        = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"]   = df["macd"] - df["macd_signal"]

    # 52주 고/저 대비 위치
    df["high_52w"] = c.rolling(252).max()
    df["low_52w"]  = c.rolling(252).min()
    df["pos_52w"]  = (c - df["low_52w"]) / (df["high_52w"] - df["low_52w"] + 1e-9)

    # 모멘텀 강도 (다중 지평 합산)
    df["mom_score"] = (
        np.sign(df["ret_5d"]) +
        np.sign(df["ret_21d"]) +
        np.sign(df["ret_63d"])
    ) / 3

    # 거래량 피처 (있을 때)
    if "volume" in df.columns:
        df["vol_ratio"] = df["volume"] / (df["volume"].rolling(20).mean() + 1e-9)
    else:
        df["vol_ratio"] = 1.0

    return df


def _add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """계절성·달력 피처."""
    t = pd.to_datetime(df["time"])
    df["month"]       = t.dt.month
    df["quarter"]     = t.dt.quarter
    df["day_of_week"] = t.dt.dayofweek
    df["month_sin"]   = np.sin(2 * np.pi * t.dt.month / 12)
    df["month_cos"]   = np.cos(2 * np.pi * t.dt.month / 12)
    # LME 결제일 더미 (매월 3번째 수요일 근사)
    df["lme_settle"]  = ((t.dt.day >= 15) & (t.dt.day <= 21) & (t.dt.dayofweek == 2)).astype(int)
    return df


def _merge_macro(df: pd.DataFrame, macro_df: pd.DataFrame) -> pd.DataFrame:
    """거시지표 병합 (forward-fill, 시계열 정렬)."""
    macro_pivot = (
        macro_df.pivot_table(index="time", columns="series_id", values="value")
        .reset_index()
        .sort_values("time")
    )
    macro_pivot["time"] = pd.to_datetime(macro_pivot["time"], utc=True)
    df["time"] = pd.to_datetime(df["time"], utc=True)

    df = pd.merge_asof(
        df.sort_values("time"),
        macro_pivot.sort_values("time"),
        on="time",
        direction="backward"
    )
    # 누락 열 forward-fill
    macro_cols = [c for c in macro_pivot.columns if c != "time"]
    df[macro_cols] = df[macro_cols].ffill()
    logger.info(f"거시지표 병합: {macro_cols}")
    return df


# ────────────────────────────────────────────────────────────────
# 3. 핵심 피처 목록 (모델 입력)
# ────────────────────────────────────────────────────────────────

CORE_FEATURES = [
    "ret_1d", "ret_3d", "ret_5d", "ret_10d", "ret_21d", "ret_63d",
    "price_to_ma20", "price_to_ma60", "price_to_ma120",
    "ma5_cross_20", "ma20_cross_60",
    "bb_pos",
    "vol_5d", "vol_20d", "vol_60d", "vol_regime", "gk_vol",
    "extreme_up", "extreme_down",
    "rsi_14", "rsi_28",
    "macd", "macd_signal", "macd_hist",
    "pos_52w", "mom_score",
    "vol_ratio",
    "month_sin", "month_cos", "day_of_week", "lme_settle",
]

MACRO_FEATURES = ["NAPM", "DGS10", "VIXCLS"]  # FRED 시리즈 ID


# ────────────────────────────────────────────────────────────────
# 4. 유틸
# ────────────────────────────────────────────────────────────────

def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta.clip(upper=0)).rolling(period).mean()
    rs    = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def train_test_split_temporal(df: pd.DataFrame, test_start: str = "2020-01-01"):
    """시계열 기준 학습/테스트 분할. 2020~2023 = 블랙스완 포함 검증 구간."""
    df["time"] = pd.to_datetime(df["time"])
    mask = df["time"] >= pd.Timestamp(test_start, tz="UTC")
    return df[~mask].copy(), df[mask].copy()
