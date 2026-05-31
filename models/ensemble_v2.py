from typing import Optional, Dict, List, Tuple
"""
models/ensemble_v2.py
D+63 MAPE < 5% 목표 앙상블

핵심 전략:
1. 레짐별 분리 학습 (저변동 / 고변동 / 위기 3모델 세트)
2. 재귀 체인 예측 (D+5 × 12회 체인 → D+63)
3. 직접 예측 (D+63 one-shot) + 체인 예측 앙상블
4. MAPE 최소화 목적함수로 메타 가중치 최적화
5. Temporal Fusion Transformer (pytorch-forecasting 설치 시 활성화)
"""

import numpy as np
import pandas as pd
import pickle
import os
from loguru import logger
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler

from feature_engineering_v2 import (
    build_features_v2, COMBINED_FEATURES, get_current_regime
)
from base_models import (
    XGBoostNickelModel, LightGBMNickelModel, RandomForestNickelModel,
    ARIMAGARCHModel, LSTMNickelModel, GRUNickelModel
)

MODEL_DIR = os.path.join(os.path.dirname(__file__), "saved")
os.makedirs(MODEL_DIR, exist_ok=True)

HORIZONS     = ["1d", "5d", "21d", "42d", "63d"]
REGIME_NAMES = {0: "normal", 1: "elevated", 2: "crisis"}


# ────────────────────────────────────────────────────────────────
# 1. 레짐별 서브앙상블
# ────────────────────────────────────────────────────────────────

class RegimeSubEnsemble:
    """단일 레짐 + 단일 지평용 모델 묶음."""

    def __init__(self, regime: int, horizon: str, use_dl: bool = False):
        self.regime  = regime
        self.horizon = horizon
        self.use_dl  = use_dl
        self.models  = []
        self.weights = None   # MAPE 최적화 가중치
        self.scaler  = StandardScaler()
        self._fitted = False

    def fit(self, X: pd.DataFrame, y: pd.Series):
        if len(X) < 50:
            logger.warning(f"레짐 {self.regime} D+{self.horizon}: 샘플 부족 ({len(X)}행) → 스킵")
            return

        self.models = _make_models(self.horizon, self.use_dl)
        oof = _time_series_oof(self.models, X, y, n_splits=5)

        # MAPE 최소화로 가중치 최적화
        self.weights = _optimize_weights_mape(oof, y.values[-len(oof):])
        self._fitted = True
        logger.success(
            f"레짐 {REGIME_NAMES.get(self.regime, 'global')} D+{self.horizon}: "
            f"샘플 {len(X)}  가중치={self.weights.round(3)}"
        )

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self._fitted or not self.models:
            return np.full(len(X), np.nan)
        preds = []
        for model in self.models:
            try:
                p = model.predict(X)
                p = pd.Series(p).ffill().bfill().values
                preds.append(p)
            except Exception as e:
                logger.warning(f"{model.name}: {e}")
        if not preds:
            return np.full(len(X), np.nan)

        preds = np.column_stack(preds)
        w = self.weights if self.weights is not None else np.ones(preds.shape[1]) / preds.shape[1]
        w = w[:preds.shape[1]]
        w = w / w.sum()
        return preds @ w

    def predict_with_ci(self, X: pd.DataFrame) -> dict:
        if not self._fitted or not self.models:
            nan = np.full(len(X), np.nan)
            return {"mean": nan, "std": nan, "lower80": nan, "upper80": nan}

        all_preds = []
        for model in self.models:
            try:
                p = model.predict(X)
                all_preds.append(pd.Series(p).ffill().bfill().values)
            except Exception:
                pass

        if not all_preds:
            nan = np.full(len(X), np.nan)
            return {"mean": nan, "std": nan, "lower80": nan, "upper80": nan}

        mat   = np.column_stack(all_preds)
        w     = (self.weights[:mat.shape[1]] if self.weights is not None
                 else np.ones(mat.shape[1]) / mat.shape[1])
        w     = w / w.sum()
        mean  = mat @ w
        std   = mat.std(axis=1)
        return {
            "mean":    mean,
            "std":     std,
            "lower80": mean - 1.28 * std,
            "upper80": mean + 1.28 * std,
        }


# ────────────────────────────────────────────────────────────────
# 2. 메인 앙상블 v2
# ────────────────────────────────────────────────────────────────

class NickelEnsembleV2:
    """
    레짐별 분리학습 + 재귀 체인 + 직접 예측 결합.
    목표: D+1~D+63 MAPE < 5%
    """

    def __init__(self, use_dl: bool = False):
        self.use_dl = use_dl
        # [regime][horizon] → RegimeSubEnsemble
        self.sub: dict[int, dict[str, RegimeSubEnsemble]] = {
            r: {} for r in [0, 1, 2]
        }
        # 전체(레짐 무관) 서브앙상블 (샘플 보완용)
        self.global_sub: dict[str, RegimeSubEnsemble] = {}
        self.eval_results = None
        self._fitted = False

    # ── 학습 ─────────────────────────────────────────────────

    def fit(self, feature_df: pd.DataFrame):
        logger.info("\n" + "="*55)
        logger.info("NickelEnsembleV2 학습 시작")

        for horizon in HORIZONS:
            target = f"target_{horizon}"
            if target not in feature_df.columns:
                continue

            df = feature_df.dropna(subset=COMBINED_FEATURES + [target])
            X_all = df[COMBINED_FEATURES]
            y_all = df[target]

            # 글로벌 서브앙상블 (레짐 무관)
            gsub = RegimeSubEnsemble(-1, horizon, self.use_dl)
            gsub.fit(X_all, y_all)
            self.global_sub[horizon] = gsub

            # 레짐별 서브앙상블
            for regime in [0, 1, 2]:
                mask = df["regime"] == regime
                if mask.sum() < 50:
                    continue
                sub = RegimeSubEnsemble(regime, horizon, self.use_dl)
                sub.fit(X_all[mask], y_all[mask])
                self.sub[regime][horizon] = sub

        self._fitted = True
        logger.success("학습 완료")

    # ── 예측 ─────────────────────────────────────────────────

    def predict_latest(self, feature_df: pd.DataFrame) -> dict:
        """
        최신 데이터 기준 전체 지평 예측.
        단기(D+1/D+5): 직접 예측
        중기(D+21): 직접 + D+5 체인 블렌드
        장기(D+42/D+63): 직접 + 재귀 체인 블렌드
        """
        current_regime = int(feature_df["regime"].iloc[-1])
        X_latest = feature_df.tail(60)[COMBINED_FEATURES]
        current_price = float(feature_df["close"].iloc[-1])

        results = {}
        for horizon in HORIZONS:
            direct = self._predict_direct(X_latest, horizon, current_regime)
            chain  = self._predict_chain(feature_df, horizon, current_regime)

            # 블렌드 비율: 지평이 길수록 체인 비중 증가
            blend_weights = {"1d": (1.0, 0.0), "5d": (0.9, 0.1),
                             "21d": (0.7, 0.3), "42d": (0.5, 0.5), "63d": (0.4, 0.6)}
            w_direct, w_chain = blend_weights.get(horizon, (0.6, 0.4))

            if chain is None:
                blended_mean = direct["mean"]
                blended_std  = direct["std"]
            else:
                blended_mean = w_direct * direct["mean"] + w_chain * chain
                blended_std  = direct["std"]

            # 수익률 예측 → 가격 역산
            last        = -1
            ret_mean    = float(blended_mean[last])
            ret_std     = float(blended_std[last])
            price_base  = current_price * (1 + ret_mean)
            price_lo    = current_price * (1 + ret_mean - 1.28 * ret_std)
            price_hi    = current_price * (1 + ret_mean + 1.28 * ret_std)

            results[horizon] = {
                "price_base":   price_base,
                "ci_lower_80":  price_lo,
                "ci_upper_80":  price_hi,
                "change_pct":   ret_mean * 100,
                "regime":       REGIME_NAMES[current_regime],
                "model_std":    ret_std,
            }

        return results

    def _predict_direct(self, X: pd.DataFrame, horizon: str, regime: int) -> dict:
        """직접 예측 (레짐 서브앙상블 → 없으면 글로벌 폴백)."""
        sub = self.sub[regime].get(horizon) or self.global_sub.get(horizon)
        if sub is None:
            nan = np.full(len(X), np.nan)
            return {"mean": nan, "std": nan}
        return sub.predict_with_ci(X)

    def _predict_chain(self, feature_df: pd.DataFrame,
                       target_horizon: str, regime: int) -> Optional[np.ndarray]:
        """
        재귀 체인 예측: D+5 모델을 반복 적용 → D+63 도달.
        각 스텝에서 피처를 재계산하지 않고 가격만 업데이트 (근사).
        """
        steps_map = {"21d": 4, "42d": 8, "63d": 12}   # D+5 스텝 수
        n_steps = steps_map.get(target_horizon)
        if n_steps is None:
            return None

        sub5 = self.sub[regime].get("5d") or self.global_sub.get("5d")
        if sub5 is None:
            return None

        X = feature_df.tail(60)[COMBINED_FEATURES].copy()
        chain_preds = []
        current = X.copy()

        for step in range(n_steps):
            pred_5d = sub5.predict(current)
            last_pred = float(pd.Series(pred_5d).ffill().bfill().iloc[-1])
            chain_preds.append(last_pred)

            # 가격 업데이트 (근사: ret_1d, ret_5d 등 갱신)
            current = _update_features_with_new_price(current, last_pred)

        # 체인 끝의 예측값을 마지막 행에 맞춰 반환
        chain_val = chain_preds[-1]
        return np.full(len(X), chain_val)

    # ── 평가 ─────────────────────────────────────────────────

    def evaluate(self, test_df: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for horizon in HORIZONS:
            target = f"target_{horizon}"
            if target not in test_df.columns:
                continue
            df = test_df.dropna(subset=COMBINED_FEATURES + [target])
            if df.empty:
                continue

            current_regime = int(df["regime"].iloc[-1])
            X    = df[COMBINED_FEATURES]
            close = df["close"].values
            direct = self._predict_direct(X, horizon, current_regime)

            # 수익률 예측 → 가격 역산
            ret_pred = direct["mean"][:len(close)]
            ret_true = df[target].values[:len(ret_pred)]
            y_pred   = close[:len(ret_pred)] * (1 + ret_pred)
            y_true   = close[:len(ret_true)] * (1 + ret_true)

            # 전체
            m = _calc_metrics(y_true, y_pred, horizon)
            m["split"] = "전체"
            rows.append(m)

            # 레짐별
            for regime, name in REGIME_NAMES.items():
                mask = df["regime"].values[:len(y_true)] == regime
                if mask.sum() < 5:
                    continue
                m = _calc_metrics(y_true[mask], y_pred[mask], horizon)
                m["split"] = f"레짐-{name}"
                rows.append(m)

            # 블랙스완 구간
            df_t = df.copy()
            df_t["time"] = pd.to_datetime(df_t["time"])
            bs_mask = (
                ((df_t["time"] >= "2022-02-24") & (df_t["time"] <= "2022-04-30")) |
                ((df_t["time"] >= "2020-03-01") & (df_t["time"] <= "2020-05-31"))
            ).values[:len(y_true)]
            if bs_mask.sum() >= 5:
                m = _calc_metrics(y_true[bs_mask], y_pred[bs_mask], horizon)
                m["split"] = "블랙스완"
                rows.append(m)

        self.eval_results = pd.DataFrame(rows)
        return self.eval_results

    # ── 저장/로드 ─────────────────────────────────────────────

    def save(self):
        path = os.path.join(MODEL_DIR, "ensemble_v2.pkl")
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.success(f"모델 저장: {path}")

    @classmethod
    def load(cls):
        path = os.path.join(MODEL_DIR, "ensemble_v2.pkl")
        with open(path, "rb") as f:
            return pickle.load(f)


# ────────────────────────────────────────────────────────────────
# 3. MAPE 최적화 가중치
# ────────────────────────────────────────────────────────────────

def _optimize_weights_mape(oof_preds: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """
    MAPE를 목적함수로 모델 가중치 최적화 (scipy minimize).
    제약: 가중치 합 = 1, 각 가중치 ≥ 0
    """
    n_models = oof_preds.shape[1]
    if n_models == 1:
        return np.array([1.0])

    # 유효 행만 사용
    valid = ~(np.isnan(oof_preds).any(axis=1) | np.isnan(y_true))
    P = oof_preds[valid]
    Y = y_true[valid]
    if len(Y) < 10:
        return np.ones(n_models) / n_models

    def mape_loss(w):
        y_hat = P @ w
        return np.mean(np.abs((Y - y_hat) / (np.abs(Y) + 1e-9))) * 100

    # 초기값: 균등 가중치
    w0 = np.ones(n_models) / n_models
    constraints = {"type": "eq", "fun": lambda w: w.sum() - 1}
    bounds = [(0.0, 1.0)] * n_models

    result = minimize(mape_loss, w0, method="SLSQP",
                      bounds=bounds, constraints=constraints,
                      options={"maxiter": 200, "ftol": 1e-9})

    if result.success:
        w_opt = result.x
        w_opt = np.clip(w_opt, 0, None)
        w_opt /= w_opt.sum()
        logger.debug(f"MAPE 최적화 성공: {mape_loss(w_opt):.2f}%")
        return w_opt
    else:
        logger.warning("MAPE 최적화 실패 → 균등 가중치 사용")
        return w0


# ────────────────────────────────────────────────────────────────
# 4. 재귀 체인 피처 업데이트 (근사)
# ────────────────────────────────────────────────────────────────

def _update_features_with_new_price(X: pd.DataFrame, new_price: float) -> pd.DataFrame:
    """
    D+5 예측값으로 피처를 근사 갱신.
    수익률 관련 피처만 업데이트 (이동평균 등은 고정).
    """
    X = X.copy()
    last_close = X.get("close", pd.Series([new_price])).iloc[-1] if "close" in X.columns else new_price

    if last_close == 0:
        return X

    ret = new_price / last_close - 1

    # 수익률 피처 근사 업데이트
    for col in ["ret_1d", "ret_3d", "ret_5d"]:
        if col in X.columns:
            X[col] = X[col].shift(1)
            X.iloc[-1, X.columns.get_loc(col)] = ret

    # RSI 근사 (마지막 값만 살짝 반영)
    if "rsi_14" in X.columns:
        last_rsi = X["rsi_14"].iloc[-1]
        if not np.isnan(last_rsi):
            adj = 1.0 if ret > 0 else -1.0
            X.iloc[-1, X.columns.get_loc("rsi_14")] = np.clip(last_rsi + adj, 10, 90)

    return X


# ────────────────────────────────────────────────────────────────
# 5. 공통 유틸
# ────────────────────────────────────────────────────────────────

def _make_models(horizon: str, use_dl: bool) -> list:
    models = [
        XGBoostNickelModel(horizon),
        LightGBMNickelModel(horizon),
        RandomForestNickelModel(horizon),
    ]
    if use_dl and horizon in ("21d", "42d", "63d"):
        # 장기 예측에만 딥러닝 추가
        models.append(LSTMNickelModel(seq_len=40, horizon=horizon, epochs=40))
        models.append(GRUNickelModel(seq_len=30, horizon=horizon, epochs=40))
    if horizon == "1d":
        models.append(ARIMAGARCHModel())
    return models


def _time_series_oof(models: list, X: pd.DataFrame,
                     y: pd.Series, n_splits: int = 5) -> np.ndarray:
    """시계열 OOF 예측 생성."""
    n = len(X)
    oof = np.zeros((n, len(models)))
    fold_size = n // (n_splits + 1)

    for fold in range(n_splits):
        tr_end = fold_size * (fold + 1)
        val_end = min(tr_end + fold_size, n)
        tr_idx  = list(range(tr_end))
        val_idx = list(range(tr_end, val_end))

        for j, model in enumerate(models):
            try:
                model.fit(X.iloc[tr_idx], y.iloc[tr_idx])
                p = model.predict(X.iloc[val_idx])
                p = pd.Series(p).ffill().bfill().values
                oof[val_idx, j] = p[:len(val_idx)]
            except Exception as e:
                logger.debug(f"OOF fold {fold+1} {model.name}: {e}")
                oof[val_idx, j] = y.iloc[tr_idx].mean()

    # 전체 데이터로 최종 학습
    for model in models:
        try:
            model.fit(X, y)
        except Exception as e:
            logger.warning(f"최종 학습 실패 ({model.name}): {e}")

    return oof


def _calc_metrics(y_true: np.ndarray, y_pred: np.ndarray, horizon: str) -> dict:
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    yt, yp = y_true[mask], y_pred[mask]
    if len(yt) == 0:
        return {"horizon": horizon, "N": 0, "MAPE": np.nan, "RMSE": np.nan, "DA": np.nan}

    mape = float(np.mean(np.abs((yt - yp) / (np.abs(yt) + 1e-9))) * 100)
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    da   = float(np.mean(np.sign(np.diff(yt)) == np.sign(np.diff(yp))) * 100) if len(yt) > 1 else np.nan

    return {"horizon": horizon, "N": len(yt),
            "MAPE": round(mape, 2), "RMSE": round(rmse, 0), "DA": round(da, 1)}


# ────────────────────────────────────────────────────────────────
# 6. 실행 진입점
# ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))
    from collectors.price_collector import get_nickel_df
    from feature_engineering_v2 import build_features_v2, train_test_split_temporal

    logger.info("=== Phase 1 v2: D+63 목표 앙상블 학습 ===")

    raw_df = get_nickel_df(days_back=365 * 10)
    if raw_df.empty:
        logger.error("데이터 없음 — python run_pipeline.py --mode history 먼저 실행")
        sys.exit(1)

    feat_df = build_features_v2(raw_df)
    train_df, test_df = train_test_split_temporal(feat_df, "2020-01-01")
    logger.info(f"학습: {len(train_df)}행 | 테스트: {len(test_df)}행")

    # 현재 레짐 출력
    regime_info = get_current_regime(feat_df)
    logger.info(f"\n현재 시장 레짐: {regime_info['regime_name']}")
    logger.info(f"  연율 변동성: {regime_info['vol_20d']:.1%} | "
                f"낙폭: {regime_info['drawdown']:.1%} | "
                f"Hurst: {regime_info['hurst']:.2f} | "
                f"Z-score: {regime_info['zscore']:+.2f}")

    # 앙상블 학습
    ensemble = NickelEnsembleV2(use_dl=False)
    ensemble.fit(train_df)

    # 평가
    logger.info("\n=== 테스트 세트 평가 ===")
    eval_df = ensemble.evaluate(test_df)
    print(eval_df.to_string(index=False))

    # 5% 목표 달성 여부 확인
    print("\n=== MAPE 5% 목표 달성 여부 ===")
    for _, row in eval_df[eval_df["split"] == "전체"].iterrows():
        status = "✅" if row["MAPE"] < 5.0 else "❌"
        print(f"  {status} D+{row['horizon']}: MAPE {row['MAPE']}%")

    # 최신 예측
    logger.info("\n=== 최신 예측 ===")
    preds = ensemble.predict_latest(feat_df)
    current = float(feat_df["close"].iloc[-1])
    print(f"\n현재 LME 니켈: ${current:,.0f}/MT")
    for h, v in preds.items():
        print(f"  D+{h:>3}: ${v['price_base']:>8,.0f}  "
              f"({v['change_pct']:+5.1f}%)  "
              f"80% CI: [{v['ci_lower_80']:,.0f} ~ {v['ci_upper_80']:,.0f}]  "
              f"레짐: {v['regime']}")

    ensemble.save()
    logger.success("=== 완료 ===")
