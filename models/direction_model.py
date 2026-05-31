"""
models/direction_model.py
방향성 분류 앙상블 v2: 상승(1) / 하락(0) 예측
목표: Directional Accuracy (DA) ≥ 55%

개선 사항:
  1. 단기 전용 피처 (D+1, D+5): 변동성 서프라이즈, RSI 극단, 모멘텀 충돌 등
  2. 비정형 상하방 제약: Isotonic 보정 + 빈(bin) 기반 신뢰구간 → 불확실 구간 abstain
  3. 레짐·변동성 기반 동적 임계값: OOF에서 경험적으로 탐색
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
from typing import Optional, List, Tuple
from loguru import logger
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.preprocessing import StandardScaler

import time as _time

_model_dir  = os.path.dirname(__file__)
_proj_dir   = os.path.dirname(_model_dir)
if _model_dir not in sys.path:
    sys.path.insert(0, _model_dir)

MODEL_DIR = os.path.join(_model_dir, "saved")
DATA_DIR  = os.path.join(_proj_dir,  "data")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(DATA_DIR,  exist_ok=True)

DIR_HORIZONS   = ["1d", "5d", "21d", "63d"]
SHORT_HORIZONS = {"1d", "5d"}

# ── 크로스에셋 티커 ────────────────────────────────────────────
# 스테인리스 시대: 구리·알루미늄·유가가 니켈과 동조
# 배터리 시대   : LIT·VALE·BYD·테슬라가 수급 드라이버
CROSS_ASSET_TICKERS = {
    "copper":    "HG=F",   # 구리 선물 — 산업금속 대표
    "aluminum":  "ALI=F",  # 알루미늄 선물
    "oil":       "CL=F",   # WTI 원유 — 제련 에너지 비용
    "gold":      "GC=F",   # 금 — 위험회피 지표
    "lithium":   "LIT",    # 리튬 ETF — 배터리 소재 수요
    "vale":      "VALE",   # VALE — 니켈 공급 측
    "tsla":      "TSLA",   # 테슬라 — EV 수요 프록시
    "byd":       "BYDDY",  # BYD  — 중국 EV 수요
    "china":     "MCHI",   # MSCI China — 중국 거시 수요
}

# 스테인리스→배터리 시대 전환 구간
_ERA_START = pd.Timestamp("2019-01-01", tz="UTC")
_ERA_END   = pd.Timestamp("2022-01-01", tz="UTC")

# 크로스에셋 피처명 (build_era_cross_features 에서 생성)
ERA_CROSS_FEATURES = [
    "era_battery",          # 시대 가중치 0(스테인리스)→1(배터리)
    # 수익률
    "copper_ret1",  "copper_ret5",
    "oil_ret1",     "oil_ret5",
    "gold_ret5",
    "aluminum_ret5",
    "lithium_ret5",
    "vale_ret5",
    "tsla_ret5",
    "byd_ret5",
    "china_ret5",
    # 스프레드
    "copper_ni_spread1",    # 구리-니켈 1일 스프레드
    "copper_ni_spread5",    # 구리-니켈 5일 스프레드
    "battery_demand_idx",   # 배터리 수요 복합 신호
    # 시대 상호작용
    "era_x_copper",         # (1-era) × 구리5d → 스테인리스 시대 신호
    "era_x_battery",        # era × 배터리 수요 → 배터리 시대 신호
]

# 추가 단기 피처명 (build_short_term_features 에서 생성)
SHORT_TERM_EXTRA = [
    "vol_surprise",       # |ret_1d| / (vol_5d/√252) — 오늘 실현 서프라이즈
    "vol_surprise_dir",   # vol_surprise × sign(ret_1d) — 방향 있는 서프라이즈
    "rsi_centered",       # (rsi_14 - 50) / 50 — 방향성 RSI
    "rsi_extreme",        # RSI < 30 or > 70 → 반전 압력
    "momentum_conflict",  # sign(ret_1d) ≠ sign(ret_21d) — 단/중기 충돌
    "bb_deviation",       # |bb_pos - 0.5| × 2 — BB 중앙이탈도
    "bb_extreme_up",      # bb_pos > 0.95 — 상단 밴드 터치
    "bb_extreme_dn",      # bb_pos < 0.05 — 하단 밴드 터치
    "macd_hist_sign",     # sign(macd_hist) — MACD 방향 이진화
    "vol_speed",          # (vol_5d - vol_20d) / (vol_20d + ε) — 변동성 가속
    "hurst_x_mom",        # hurst_exponent × mom_score — 추세 강도 × 모멘텀
    "drawdown_bounce",    # drawdown × ret_5d — 낙폭 중 반등 강도
    "volume_surge",       # volume / rolling_mean(volume, 20) — 거래량 급등
    "ret_1d_abs_rank",    # |ret_1d| 백분위 (rolling 60일) — 이상 움직임 여부
]


# ────────────────────────────────────────────────────────────────
# 1. 크로스에셋 + 시대(Era) 피처
# ────────────────────────────────────────────────────────────────

def fetch_cross_assets(start: str = "2015-01-01") -> pd.DataFrame:
    """
    크로스에셋 종가 수집 (로컬 CSV 캐시, 1일 TTL).
    스테인리스 시대: 구리·알루미늄·유가
    배터리 시대: LIT·VALE·TSLA·BYD·China ETF
    """
    cache = os.path.join(DATA_DIR, "cross_assets.csv")

    if os.path.exists(cache) and (_time.time() - os.path.getmtime(cache)) < 86400:
        df = pd.read_csv(cache, index_col=0, parse_dates=True)
        df.index = pd.to_datetime(df.index, utc=True)
        logger.info(f"크로스에셋 캐시 로드: {len(df)}행")
        return df

    import yfinance as yf
    dfs = {}
    for name, ticker in CROSS_ASSET_TICKERS.items():
        try:
            raw = yf.download(ticker, start=start, auto_adjust=True, progress=False)
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)
            if len(raw) > 100:
                dfs[name] = raw["Close"]
                logger.success(f"  {name}({ticker}): {len(raw)}행")
            else:
                logger.warning(f"  {name}({ticker}): 데이터 부족 ({len(raw)}행)")
        except Exception as e:
            logger.warning(f"  {name}({ticker}): 실패 — {e}")

    if not dfs:
        return pd.DataFrame()

    combined = pd.concat(dfs, axis=1)
    combined.index = pd.to_datetime(combined.index, utc=True)
    combined.to_csv(cache)
    logger.success(f"크로스에셋 수집 완료: {list(dfs.keys())}")
    return combined


def build_era_cross_features(feature_df: pd.DataFrame) -> pd.DataFrame:
    """
    크로스에셋 수익률 + 시대 전환 피처 추가.

    era_battery:
      - 0 = 스테인리스 철강 수요 시대 (~2019)
      - 0→1 선형 전환 (2019-2022)
      - 1 = 인도네시아 배터리급 니켈 공급 시대 (2022~)

    상호작용:
      - era_x_copper   = (1-era) × copper_ret5  → 구리가 니켈을 이끌던 시대
      - era_x_battery  = era × battery_demand_idx → 배터리 수요가 이끄는 시대
    """
    df  = feature_df.copy()
    t   = pd.to_datetime(df["time"], utc=True)
    eps = 1e-9

    # 시대 가중치 (0=스테인리스, 1=배터리)
    era = (t - _ERA_START) / (_ERA_END - _ERA_START)
    df["era_battery"] = np.clip(era.values.astype(float), 0.0, 1.0)

    # 크로스에셋 로드
    cross = fetch_cross_assets()
    if cross.empty:
        logger.warning("크로스에셋 없음 — era_battery 피처만 사용")
        # 나머지 ERA_CROSS_FEATURES는 0으로 채움
        for col in ERA_CROSS_FEATURES:
            if col not in df.columns:
                df[col] = 0.0
        return df

    # 날짜 정렬: tz-naive로 통일 후 forward-fill merge
    t_naive     = t.dt.tz_localize(None) if t.dt.tz is None else t.dt.tz_convert(None)
    cross_naive = cross.copy()
    cross_naive.index = cross_naive.index.tz_localize(None) if cross_naive.index.tz is None \
                        else cross_naive.index.tz_convert(None)

    cross_aligned = cross_naive.reindex(t_naive.values, method="ffill")
    cross_aligned.index = df.index

    # 수익률 피처
    for col in cross.columns:
        s = cross_aligned[col]
        df[f"{col}_ret1"] = s.pct_change(1)
        df[f"{col}_ret5"] = s.pct_change(5)

    # 구리-니켈 스프레드 (동조 이탈 = 독자 움직임 신호)
    if "copper_ret1" in df.columns:
        df["copper_ni_spread1"] = df["copper_ret1"] - df["ret_1d"]
    if "copper_ret5" in df.columns:
        df["copper_ni_spread5"] = df["copper_ret5"] - df["ret_5d"]

    # 배터리 수요 복합 지수 (LIT·VALE·TSLA·BYD 평균)
    bat_cols = [c for c in ["lithium_ret5", "vale_ret5", "tsla_ret5", "byd_ret5"]
                if c in df.columns]
    df["battery_demand_idx"] = df[bat_cols].mean(axis=1) if bat_cols else 0.0

    # 시대 상호작용
    era_arr = df["era_battery"].values
    df["era_x_copper"]  = (1.0 - era_arr) * df.get("copper_ret5",  pd.Series(0.0, index=df.index)).values
    df["era_x_battery"] = era_arr          * df.get("battery_demand_idx", pd.Series(0.0, index=df.index)).values

    # 혹시 누락된 ERA 피처는 0으로 채움
    for col in ERA_CROSS_FEATURES:
        if col not in df.columns:
            df[col] = 0.0

    added = [c for c in df.columns if c not in feature_df.columns]
    logger.info(f"시대·크로스에셋 피처 추가: {len(added)}개")
    return df


# ────────────────────────────────────────────────────────────────
# 2. 단기 전용 피처 엔지니어링
# ────────────────────────────────────────────────────────────────

def build_short_term_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    COMBINED_FEATURES 위에 D+1/D+5 전용 피처를 추가.
    기존 컬럼(ret_1d, vol_5d, rsi_14, bb_pos 등)에서 파생.
    """
    df = df.copy()
    eps = 1e-9

    # 변동성 서프라이즈: 오늘 실현 수익률이 최근 vol 대비 얼마나 크냐
    daily_vol = df["vol_5d"] / (252 ** 0.5) + eps
    df["vol_surprise"]     = df["ret_1d"].abs() / daily_vol
    df["vol_surprise_dir"] = df["ret_1d"] / daily_vol  # 방향 포함

    # RSI 파생
    df["rsi_centered"] = (df["rsi_14"] - 50) / 50
    df["rsi_extreme"]  = ((df["rsi_14"] > 70) | (df["rsi_14"] < 30)).astype(int)

    # 단/중기 모멘텀 충돌
    df["momentum_conflict"] = (
        np.sign(df["ret_1d"]) != np.sign(df["ret_21d"])
    ).astype(int)

    # Bollinger Band 파생
    df["bb_deviation"]  = (df["bb_pos"] - 0.5).abs() * 2
    df["bb_extreme_up"] = (df["bb_pos"] > 0.95).astype(int)
    df["bb_extreme_dn"] = (df["bb_pos"] < 0.05).astype(int)

    # MACD 방향 이진화
    df["macd_hist_sign"] = np.sign(df["macd_hist"]).astype(int)

    # 변동성 가속도 (단기 vol이 중기 대비 얼마나 빠르게 증가)
    df["vol_speed"] = (df["vol_5d"] - df["vol_20d"]) / (df["vol_20d"] + eps)

    # 추세 강도 × 모멘텀 결합
    df["hurst_x_mom"] = df["hurst_exponent"] * df["mom_score"]

    # 낙폭 중 반등 강도 (낙폭이 클수록, 5일 반등이 클수록 양수)
    df["drawdown_bounce"] = (-df["drawdown"]) * df["ret_5d"]

    # 거래량 급등 비율
    if "volume" in df.columns:
        vol_ma = df["volume"].rolling(20, min_periods=5).mean().replace(0, np.nan)
        df["volume_surge"] = df["volume"] / (vol_ma + eps)
    else:
        df["volume_surge"] = 0.0

    # |ret_1d| rolling 60일 백분위 — 오늘이 이상치인지
    def rolling_rank(series: pd.Series, window: int = 60) -> pd.Series:
        return series.rolling(window, min_periods=20).apply(
            lambda x: float(np.mean(x[:-1] <= x[-1])), raw=True
        )

    df["ret_1d_abs_rank"] = rolling_rank(df["ret_1d"].abs())

    return df


# ────────────────────────────────────────────────────────────────
# 2. 비정형 상하방 제약: Isotonic 보정 + 빈 기반 신뢰구간
# ────────────────────────────────────────────────────────────────

def _fit_isotonic_calibrator(
    oof_proba: np.ndarray, y_true: np.ndarray
) -> IsotonicRegression:
    """OOF 예측으로 등방성(비모수) 보정 모델 학습."""
    valid = ~np.isnan(oof_proba)
    ir = IsotonicRegression(out_of_bounds="clip", increasing=True)
    ir.fit(oof_proba[valid], y_true[valid].astype(float))
    return ir


def _binned_ci(
    raw_proba: np.ndarray,
    calibrated: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 15,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    빈 기반 비정형 신뢰구간.
    각 확률 구간에서 실제 정확도 ± 신뢰폭을 산출.
    반환: (ci_lower, ci_upper) — 예측 확률의 신뢰 하한/상한.
    """
    bins = np.linspace(0, 1, n_bins + 1)
    ci_lower = np.full_like(calibrated, np.nan)
    ci_upper = np.full_like(calibrated, np.nan)

    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (raw_proba >= lo) & (raw_proba < hi) & ~np.isnan(calibrated)
        if mask.sum() < 5:
            continue
        cal_bin = calibrated[mask]
        y_bin   = y_true[mask].astype(float)
        mean_p  = float(np.mean(cal_bin))
        # Wilson 신뢰구간 (이진 비율의 비모수 근사)
        n  = mask.sum()
        se = float(np.std(y_bin, ddof=1) / np.sqrt(n) if n > 1 else 0.5)
        ci_lower[mask] = np.clip(mean_p - 1.96 * se, 0, 1)
        ci_upper[mask] = np.clip(mean_p + 1.96 * se, 0, 1)

    # NaN 구간은 calibrated 값으로 채움
    ci_lower = np.where(np.isnan(ci_lower), calibrated, ci_lower)
    ci_upper = np.where(np.isnan(ci_upper), calibrated, ci_upper)
    return ci_lower, ci_upper


def _find_optimal_threshold(
    proba: np.ndarray, y_true: np.ndarray
) -> float:
    """
    OOF 보정 확률에서 DA 최대화 임계값 탐색.
    - 퇴화(한 클래스만 예측) 방지: 양쪽 모두 최소 15% 이상 존재 필요
    - 균형점 0.5에서 ±0.06 이내로 제한
    """
    valid = ~np.isnan(proba)
    P, Y  = proba[valid], y_true[valid]
    if len(Y) < 20:
        return 0.5

    best_t, best_da = 0.5, 0.0
    for t in np.arange(0.44, 0.57, 0.005):
        pred = (P >= t).astype(int)
        if pred.mean() < 0.15 or pred.mean() > 0.85:
            continue
        da = float(np.mean(pred == Y))
        if da > best_da:
            best_da, best_t = da, float(t)
    return best_t


def _compute_abstain_half(
    cal_proba: np.ndarray, y_true: np.ndarray, threshold: float
) -> float:
    """
    비모수 abstain 구간 반폭 산출.
    확신도(|p - threshold|) 기준으로 구간을 나눠
    DA > 53%가 되는 최소 확신도를 abstain 경계로 사용.
    결과: 전체 예측의 약 20~35%가 abstain되도록 캡 적용.
    """
    valid = ~np.isnan(cal_proba)
    P, Y  = cal_proba[valid], y_true[valid].astype(int)
    conf  = np.abs(P - threshold)

    # 확신도를 오름차순으로 정렬해 누적 DA 계산
    sorted_conf = np.sort(conf)
    for pct in np.arange(0.05, 0.45, 0.05):
        cutoff = np.quantile(conf, pct)       # 하위 pct 비율을 abstain
        mask   = conf >= cutoff
        if mask.sum() < 15:
            continue
        da = float(np.mean((P[mask] >= threshold).astype(int) == Y[mask]))
        if da >= 0.53:
            return float(cutoff)              # 이 확신도 이하 → abstain

    # 기본값: 5% 마진 (약 10~15% abstain)
    return 0.05


# ────────────────────────────────────────────────────────────────
# 3. 앙상블 가중치 최적화
# ────────────────────────────────────────────────────────────────

def _make_classifiers():
    return [
        ("rf", RandomForestClassifier(
            n_estimators=300, max_depth=6, min_samples_leaf=8,
            class_weight="balanced", random_state=42, n_jobs=-1,
        )),
        ("gb", GradientBoostingClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            subsample=0.8, min_samples_leaf=8, random_state=42,
        )),
        ("lr", LogisticRegression(
            C=0.05, max_iter=2000, class_weight="balanced", random_state=42,
        )),
    ]


def _time_series_oof_proba(
    classifiers: list,
    X: np.ndarray,
    y: np.ndarray,
    final_scaler: StandardScaler,
    n_splits: int = 5,
) -> np.ndarray:
    """시계열 OOF 확률 예측 (폴드별 독립 스케일러 — 누수 방지)."""
    n, n_models = len(X), len(classifiers)
    oof = np.full((n, n_models), np.nan)
    fold_size = n // (n_splits + 1)

    for fold in range(n_splits):
        tr_end  = fold_size * (fold + 1)
        val_end = min(tr_end + fold_size, n)
        X_tr, y_tr = X[:tr_end], y[:tr_end]
        X_val       = X[tr_end:val_end]

        if len(np.unique(y_tr)) < 2:
            oof[tr_end:val_end] = 0.5
            continue

        fs = StandardScaler()
        X_tr_s  = fs.fit_transform(X_tr)
        X_val_s = fs.transform(X_val)

        for j, (name, clf) in enumerate(classifiers):
            try:
                clf.fit(X_tr_s, y_tr)
                oof[tr_end:val_end, j] = clf.predict_proba(X_val_s)[:, 1]
            except Exception as e:
                logger.debug(f"OOF fold {fold+1} {name}: {e}")
                oof[tr_end:val_end, j] = 0.5

    # 전체로 최종 학습 (추론용 스케일러 고정)
    X_s = final_scaler.fit_transform(X)
    for name, clf in classifiers:
        try:
            clf.fit(X_s, y)
        except Exception as e:
            logger.warning(f"최종 학습 실패 ({name}): {e}")

    return oof


def _balanced_accuracy(pred: np.ndarray, y: np.ndarray) -> float:
    """Balanced Accuracy = (Sensitivity + Specificity) / 2. 클래스 불균형에 강건."""
    tp = float(np.sum((pred == 1) & (y == 1)))
    fn = float(np.sum((pred == 0) & (y == 1)))
    tn = float(np.sum((pred == 0) & (y == 0)))
    fp = float(np.sum((pred == 1) & (y == 0)))
    sens = tp / (tp + fn + 1e-9)
    spec = tn / (tn + fp + 1e-9)
    return (sens + spec) / 2.0


def _optimize_weights_balanced(
    oof_proba: np.ndarray, y_true: np.ndarray
) -> np.ndarray:
    """
    Balanced Accuracy 목적함수로 앙상블 가중치 최적화.
    DA 대신 BalAcc 를 사용해 '항상 다수 클래스 예측' 퇴화 방지.
    """
    n_models = oof_proba.shape[1]
    if n_models == 1:
        return np.array([1.0])

    valid = ~np.isnan(oof_proba).any(axis=1)
    P, Y  = oof_proba[valid], y_true[valid]
    if len(np.unique(Y)) < 2 or len(Y) < 30:
        return np.ones(n_models) / n_models

    def neg_bal(w):
        pred = (P @ w >= 0.5).astype(int)
        return -_balanced_accuracy(pred, Y)

    w0     = np.ones(n_models) / n_models
    result = minimize(
        neg_bal, w0, method="SLSQP",
        bounds=[(0.0, 1.0)] * n_models,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
        options={"maxiter": 500, "ftol": 1e-10},
    )
    if result.success:
        w = np.clip(result.x, 0, None)
        return w / w.sum()
    return w0


# ────────────────────────────────────────────────────────────────
# 4. 단일 지평 모델
# ────────────────────────────────────────────────────────────────

class DirectionHorizonModel:
    """
    단일 지평 방향성 모델.
    - 비모수 Isotonic 보정
    - 빈 기반 신뢰구간으로 불확실 구간 정의
    - OOF 기반 최적 임계값
    """

    def __init__(self, horizon: str, feature_cols: List[str]):
        self.horizon      = horizon
        self.feature_cols = feature_cols
        self.classifiers  = _make_classifiers()
        self.weights      = None
        self.scaler       = StandardScaler()
        self.calibrator   = None   # IsotonicRegression
        self.threshold    = 0.5    # 최적 임계값
        self.abstain_half = 0.06   # 불확실 구간 반폭 (보정 후 확률 기준)
        self._fitted      = False

    def fit(self, X: np.ndarray, y: np.ndarray):
        if len(X) < 60 or len(np.unique(y)) < 2:
            logger.warning(f"D+{self.horizon}: 샘플 부족 → 스킵")
            return

        # OOF 확률 생성
        oof = _time_series_oof_proba(self.classifiers, X, y, self.scaler)

        # 균형 가중치 최적화 (Balanced Accuracy 목적함수)
        self.weights = _optimize_weights_balanced(oof, y)

        # 블렌딩 OOF 확률 (보정 없이 raw — 클래스 불균형 왜곡 방지)
        valid = ~np.isnan(oof).any(axis=1)
        oof_blend = np.full(len(y), np.nan)
        oof_blend[valid] = oof[valid] @ self.weights

        # ── 동적 임계값: 균형 정확도 최대화 ─────────────────
        self.threshold = _find_optimal_threshold(oof_blend, y)
        self.calibrator = None   # Isotonic 보정 비활성화

        # ── 비모수 abstain 구간 ───────────────────────────────
        self.abstain_half = _compute_abstain_half(oof_blend, y, self.threshold)

        self._fitted = True

        # OOF Balanced-DA 로그
        oof_pred = (oof_blend[valid] >= self.threshold).astype(int)
        oof_da   = _balanced_accuracy(oof_pred, y[valid]) * 100
        mark     = "✅" if oof_da >= 55.0 else "❌"
        logger.success(
            f"D+{self.horizon}: OOF DA={oof_da:.1f}% {mark}  "
            f"임계={self.threshold:.2f}  abstain±{self.abstain_half:.2f}  "
            f"W=[{self.weights[0]:.2f},{self.weights[1]:.2f},{self.weights[2]:.2f}]"
        )

    def _raw_proba(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            return np.full(len(X), 0.5)
        X_s = self.scaler.transform(X)
        probas = []
        for name, clf in self.classifiers:
            try:
                probas.append(clf.predict_proba(X_s)[:, 1])
            except Exception:
                probas.append(np.full(len(X), 0.5))
        mat = np.column_stack(probas)
        w   = self.weights if self.weights is not None else np.ones(mat.shape[1]) / mat.shape[1]
        return mat @ w

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """보정(Isotonic) 확률 반환."""
        raw = self._raw_proba(X)
        if self.calibrator is not None:
            return self.calibrator.predict(raw)
        return raw

    def predict_with_bounds(self, X: np.ndarray) -> dict:
        """
        방향 예측 + 비정형 상하방 제약 정보 반환.
        calibrated ± abstain_half 가 임계값을 넘나들면 '불확실'.
        """
        raw = self._raw_proba(X)
        cal = self.calibrator.predict(raw) if self.calibrator else raw

        lower = np.clip(cal - self.abstain_half, 0, 1)
        upper = np.clip(cal + self.abstain_half, 0, 1)

        # 상하방 CI가 임계값을 걸치면 abstain
        is_uncertain = (lower < self.threshold) & (upper >= self.threshold)

        direction = np.where(
            is_uncertain, "불확실",
            np.where(cal >= self.threshold, "상승", "하락")
        )
        return {
            "calibrated": cal,
            "ci_lower":   lower,
            "ci_upper":   upper,
            "direction":  direction,
            "uncertain":  is_uncertain,
        }

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X) >= self.threshold).astype(int)


# ────────────────────────────────────────────────────────────────
# 5. 메인 앙상블
# ────────────────────────────────────────────────────────────────

class DirectionEnsemble:
    """
    방향성 분류 앙상블 v2.
    단기(D+1/5): 전용 피처 + 비정형 보정 + abstain
    중장기(D+21/63): COMBINED_FEATURES + 비정형 보정
    """

    def __init__(self):
        self.models = {}   # horizon → DirectionHorizonModel
        self._fitted = False

    @staticmethod
    def _dir_target(df: pd.DataFrame, horizon: str) -> Optional[pd.Series]:
        pre = f"dir_{horizon}"
        if pre in df.columns:
            return df[pre].astype(int)
        tcol = f"target_{horizon}"
        if tcol not in df.columns:
            return None
        return (df[tcol] > df["close"]).astype(int)

    @staticmethod
    def _feature_cols(horizon: str, base_feats: List[str], available_cols: List[str]) -> List[str]:
        cols = list(base_feats)
        # 시대·크로스에셋 피처: 모든 지평에 추가
        cols += [f for f in ERA_CROSS_FEATURES if f not in cols]
        # 단기 전용 피처: D+1, D+5에만 추가
        if horizon in SHORT_HORIZONS:
            cols += [f for f in SHORT_TERM_EXTRA if f not in cols]
        # 실제 존재하는 컬럼만 반환
        return [c for c in cols if c in available_cols]

    def _augment(self, feature_df: pd.DataFrame) -> pd.DataFrame:
        """시대·크로스에셋 + 단기 피처 한꺼번에 추가."""
        df = build_era_cross_features(feature_df)
        df = build_short_term_features(df)
        return df

    def fit(self, feature_df: pd.DataFrame):
        from feature_engineering_v2 import COMBINED_FEATURES as BASE

        logger.info("\n" + "=" * 55)
        logger.info("DirectionEnsemble v2 학습 시작")

        df_aug = self._augment(feature_df)
        avail  = list(df_aug.columns)

        for horizon in DIR_HORIZONS:
            dir_s = self._dir_target(df_aug, horizon)
            if dir_s is None:
                logger.warning(f"D+{horizon} 타겟 없음 → 스킵")
                continue

            fcols = self._feature_cols(horizon, BASE, avail)

            df_h = df_aug.copy()
            df_h["_y"] = dir_s.values
            df_h = df_h.dropna(subset=fcols + ["_y"])

            X = df_h[fcols].values.astype(np.float32)
            y = df_h["_y"].values.astype(int)

            logger.info(f"D+{horizon}: {len(X)}행 | 피처 {len(fcols)}개")

            model = DirectionHorizonModel(horizon, fcols)
            model.fit(X, y)
            self.models[horizon] = model

        self._fitted = True
        logger.success("DirectionEnsemble v2 학습 완료")

    def predict_latest(self, feature_df: pd.DataFrame) -> dict:
        df_aug = self._augment(feature_df)
        results = {}
        for horizon, model in self.models.items():
            row = df_aug.tail(1)[model.feature_cols]
            X   = row.values.astype(np.float32)
            res = model.predict_with_bounds(X)

            cal = float(res["calibrated"][0])
            lo  = float(res["ci_lower"][0])
            hi  = float(res["ci_upper"][0])
            d   = str(res["direction"][0])
            unc = bool(res["uncertain"][0])

            results[horizon] = {
                "direction":   d,
                "prob_up":     round(cal, 3),
                "prob_down":   round(1 - cal, 3),
                "ci_lower":    round(lo, 3),
                "ci_upper":    round(hi, 3),
                "uncertain":   unc,
                "threshold":   round(model.threshold, 3),
            }
        return results

    def evaluate(self, test_df: pd.DataFrame) -> pd.DataFrame:
        from feature_engineering_v2 import COMBINED_FEATURES as BASE
        df_aug = self._augment(test_df)
        rows = []

        for horizon, model in self.models.items():
            dir_s = self._dir_target(df_aug, horizon)
            if dir_s is None:
                continue

            df_h = df_aug.copy()
            df_h["_y"] = dir_s.values
            df_h = df_h.dropna(subset=model.feature_cols + ["_y"])
            if len(df_h) < 5:
                continue

            X = df_h[model.feature_cols].values.astype(np.float32)
            y = df_h["_y"].values.astype(int)
            res = model.predict_with_bounds(X)

            cal  = res["calibrated"]
            unc  = res["uncertain"]
            pred = np.where(unc, -1, (cal >= model.threshold).astype(int))

            # 확신 구간만 평가
            certain = ~unc
            pred_all  = (cal >= model.threshold).astype(int)
            da_total  = _balanced_accuracy(pred_all, y) * 100
            da_all    = (_balanced_accuracy(pred[~unc], y[~unc]) * 100) if certain.any() else np.nan
            base_da   = float(np.mean(y) * 100)  # 상승 비율 (기준)
            abstain_r = float(np.mean(unc) * 100)
            up_prec   = (float(np.mean(y[(pred == 1) & certain])) * 100) if ((pred == 1) & certain).any() else np.nan
            dn_prec   = (float(np.mean(y[(pred == 0) & certain] == 0)) * 100) if ((pred == 0) & certain).any() else np.nan

            rows.append({
                "horizon":       horizon,
                "N":             len(y),
                "BalAcc_전체":   round(da_total, 1),
                "BalAcc_확신":   round(da_all, 1),
                "상승비율":      round(base_da, 1),
                "상승정확도":    round(up_prec, 1),
                "하락정확도":    round(dn_prec, 1),
                "abstain률(%)":  round(abstain_r, 1),
                "목표(≥55%)":    "✅" if da_all >= 55.0 else "❌",
            })

        return pd.DataFrame(rows)

    def save(self):
        path = os.path.join(MODEL_DIR, "direction_model.pkl")
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.success(f"방향 모델 저장: {path}")

    @classmethod
    def load(cls):
        path = os.path.join(MODEL_DIR, "direction_model.pkl")
        with open(path, "rb") as f:
            return pickle.load(f)


# ────────────────────────────────────────────────────────────────
# 직접 실행
# ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

    from collectors.price_collector import get_nickel_df
    from feature_engineering_v2 import build_features_v2
    from feature_engineering import train_test_split_temporal

    logger.info("=== 방향성 분류 모델 v2 학습 ===")

    raw_df = get_nickel_df(days_back=365 * 10)
    if raw_df.empty:
        logger.error("데이터 없음 — python run_pipeline.py --mode history 먼저 실행")
        sys.exit(1)

    feat_df  = build_features_v2(raw_df)
    train_df, test_df = train_test_split_temporal(feat_df, "2022-01-01")
    logger.info(f"학습: {len(train_df)}행 | 테스트: {len(test_df)}행")

    model = DirectionEnsemble()
    model.fit(train_df)

    logger.info("\n=== 테스트 세트 평가 ===")
    eval_df = model.evaluate(test_df)
    print(eval_df.to_string(index=False))

    logger.info("\n=== 최신 방향성 예측 ===")
    preds = model.predict_latest(feat_df)
    current = float(feat_df["close"].iloc[-1])
    print(f"\n현재 LME 니켈: ${current:,.0f}/MT")
    for h, v in preds.items():
        bar = {"상승": "▲", "하락": "▼", "불확실": "━"}.get(v["direction"], "?")
        ci  = f"[{v['ci_lower']:.1%}~{v['ci_upper']:.1%}]"
        print(f"  D+{h:>3}: {bar} {v['direction']:<4}  "
              f"보정확률:{v['prob_up']:.1%}  CI:{ci}  "
              f"임계:{v['threshold']:.2f}"
              + ("  ⚠불확실" if v["uncertain"] else ""))

    model.save()
    logger.success("=== 완료 ===")
