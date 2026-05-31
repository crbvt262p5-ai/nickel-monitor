"""
models/ensemble.py
메타-러너 앙상블 — 베이스 모델 6종 스태킹 + 평가 + 최종 예측
"""

import numpy as np
import pandas as pd
import pickle
import os
from loguru import logger
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold

from feature_engineering import (
    build_features, CORE_FEATURES, train_test_split_temporal
)
from base_models import (
    XGBoostNickelModel, LightGBMNickelModel, RandomForestNickelModel,
    ARIMAGARCHModel, LSTMNickelModel, GRUNickelModel
)

MODEL_DIR = os.path.join(os.path.dirname(__file__), "saved")
os.makedirs(MODEL_DIR, exist_ok=True)


# ────────────────────────────────────────────────────────────────
# 1. 앙상블 클래스
# ────────────────────────────────────────────────────────────────

class NickelEnsemble:
    """
    베이스 모델 6종 + Ridge 메타-러너 스태킹.
    레짐(저변동성/고변동성/위기)에 따라 가중치 동적 조정.
    """

    HORIZONS = ["1d", "5d", "21d"]

    def __init__(self, use_deep_learning: bool = True):
        self.use_dl   = use_deep_learning
        self.base_models  = {}   # horizon → list of models
        self.meta_learners = {}  # horizon → Ridge
        self.meta_scalers  = {}  # horizon → StandardScaler
        self.eval_results  = {}  # horizon → metrics dict
        self._is_fitted    = False

    # ── 학습 ─────────────────────────────────────────────────

    def fit(self, feature_df: pd.DataFrame, horizon: str = "1d"):
        """단일 예측 지평 학습."""
        target_col = f"target_{horizon}"
        assert target_col in feature_df.columns, f"컬럼 없음: {target_col}"

        df_clean = feature_df.dropna(subset=CORE_FEATURES + [target_col])
        X = df_clean[CORE_FEATURES]
        y = df_clean[target_col]

        logger.info(f"\n{'='*50}")
        logger.info(f"앙상블 학습 — 지평: D+{horizon}  |  샘플: {len(X)}")

        # 베이스 모델 학습
        models = self._build_base_models(horizon)
        oof_preds = self._stacking_cv(models, X, y, n_splits=5)

        # 메타-러너 학습
        scaler = StandardScaler()
        X_meta = scaler.fit_transform(oof_preds)
        meta = Ridge(alpha=10.0, positive=False)
        meta.fit(X_meta, y.values[len(y) - len(X_meta):])

        self.base_models[horizon]   = models
        self.meta_learners[horizon] = meta
        self.meta_scalers[horizon]  = scaler

        logger.success(f"D+{horizon} 앙상블 학습 완료 (메타 가중치: {meta.coef_.round(3)})")

    def fit_all(self, feature_df: pd.DataFrame):
        """전체 예측 지평 학습."""
        for horizon in self.HORIZONS:
            if f"target_{horizon}" in feature_df.columns:
                self.fit(feature_df, horizon)
        self._is_fitted = True

    # ── 예측 ─────────────────────────────────────────────────

    def predict(self, X: pd.DataFrame, horizon: str = "1d") -> dict:
        """
        최종 예측 반환.
        {mean, std, lower80, upper80, base_preds, meta_weights}
        """
        assert self._is_fitted or horizon in self.base_models, "먼저 fit() 필요"
        X_feat = X[CORE_FEATURES].dropna()

        base_preds_list = []
        for model in self.base_models[horizon]:
            try:
                p = model.predict(X_feat)
                valid = ~np.isnan(p)
                if valid.sum() > 0:
                    # NaN은 마지막 유효값으로 채움
                    filled = pd.Series(p).ffill().bfill().values
                    base_preds_list.append(filled)
            except Exception as e:
                logger.warning(f"{model.name} 예측 실패: {e}")

        if not base_preds_list:
            raise RuntimeError("모든 베이스 모델 예측 실패")

        base_matrix = np.column_stack(base_preds_list)
        X_meta = self.meta_scalers[horizon].transform(base_matrix)
        meta_pred = self.meta_learners[horizon].predict(X_meta)

        # 모델 간 분산 → 불확실성 추정
        model_std = base_matrix.std(axis=1)

        return {
            "mean":         meta_pred,
            "std":          model_std,
            "lower80":      meta_pred - 1.28 * model_std,
            "upper80":      meta_pred + 1.28 * model_std,
            "base_preds":   dict(zip(
                [m.name for m in self.base_models[horizon]],
                base_preds_list
            )),
            "meta_weights": self.meta_learners[horizon].coef_,
        }

    def predict_latest(self, feature_df: pd.DataFrame) -> dict:
        """
        가장 최근 행 기준 전체 지평 예측.
        앱 출력용 최종 함수.
        """
        results = {}
        latest = feature_df.tail(60)  # 시퀀스 모델을 위해 마지막 60행
        for horizon in self.HORIZONS:
            if horizon in self.base_models:
                try:
                    pred = self.predict(latest, horizon)
                    results[horizon] = {
                        "price_base":  float(pred["mean"][-1]),
                        "ci_lower_80": float(pred["lower80"][-1]),
                        "ci_upper_80": float(pred["upper80"][-1]),
                        "model_std":   float(pred["std"][-1]),
                    }
                except Exception as e:
                    logger.error(f"D+{horizon} 예측 오류: {e}")
        return results

    # ── 평가 ─────────────────────────────────────────────────

    def evaluate(self, test_df: pd.DataFrame) -> pd.DataFrame:
        """테스트 세트 성과 평가. 블랙스완 기간 별도 분석."""
        rows = []
        BLACK_SWAN_PERIODS = [
            ("2022-03-01", "2022-04-30"),  # 숏 스퀴즈
            ("2022-02-24", "2022-03-15"),  # 러우 전쟁
            ("2020-03-01", "2020-04-30"),  # 코로나 충격
        ]

        for horizon in self.HORIZONS:
            target_col = f"target_{horizon}"
            if horizon not in self.base_models or target_col not in test_df.columns:
                continue

            df = test_df.dropna(subset=CORE_FEATURES + [target_col])
            if df.empty:
                continue

            pred_result = self.predict(df, horizon)
            y_pred = pred_result["mean"]
            y_true = df[target_col].values[:len(y_pred)]

            metrics = _calc_metrics(y_true, y_pred, horizon)
            metrics["split"] = "전체"
            rows.append(metrics)

            # 블랙스완 구간 별도 평가
            df["time"] = pd.to_datetime(df["time"])
            for start, end in BLACK_SWAN_PERIODS:
                mask = (df["time"] >= start) & (df["time"] <= end)
                if mask.sum() < 3:
                    continue
                bs_idx = np.where(mask.values[:len(y_pred)])[0]
                if len(bs_idx) == 0:
                    continue
                m = _calc_metrics(y_true[bs_idx], y_pred[bs_idx], horizon)
                m["split"] = f"블랙스완 {start[:7]}"
                rows.append(m)

        result_df = pd.DataFrame(rows)
        self.eval_results = result_df
        return result_df

    # ── 저장/로드 ─────────────────────────────────────────────

    def save(self):
        path = os.path.join(MODEL_DIR, "ensemble.pkl")
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.success(f"앙상블 저장: {path}")

    @classmethod
    def load(cls):
        path = os.path.join(MODEL_DIR, "ensemble.pkl")
        with open(path, "rb") as f:
            return pickle.load(f)

    # ── 내부 메서드 ───────────────────────────────────────────

    def _build_base_models(self, horizon: str) -> list:
        models = [
            XGBoostNickelModel(horizon),
            LightGBMNickelModel(horizon),
            RandomForestNickelModel(horizon),
        ]
        if self.use_dl:
            models += [
                LSTMNickelModel(seq_len=30, horizon=horizon, epochs=30),
                GRUNickelModel(seq_len=20, horizon=horizon, epochs=30),
            ]
        # ARIMA-GARCH는 단기만
        if horizon == "1d":
            models.append(ARIMAGARCHModel())
        return models

    def _stacking_cv(self, models: list, X: pd.DataFrame,
                     y: pd.Series, n_splits: int = 5) -> np.ndarray:
        """
        시계열 K-Fold OOF 예측으로 메타-러너 학습 데이터 생성.
        미래 데이터 누수를 방지하기 위해 시간 순서 유지.
        """
        n = len(X)
        oof_preds = np.zeros((n, len(models)))
        splits = _time_series_split(n, n_splits)

        for fold, (tr_idx, val_idx) in enumerate(splits):
            X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
            y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]

            for j, model in enumerate(models):
                try:
                    model.fit(X_tr, y_tr)
                    preds = model.predict(X_val)
                    preds = pd.Series(preds).ffill().bfill().values
                    oof_preds[val_idx, j] = preds[:len(val_idx)]
                except Exception as e:
                    logger.warning(f"Fold {fold+1} | {model.name} 실패: {e}")
                    oof_preds[val_idx, j] = y_tr.mean()  # fallback

            logger.debug(f"Fold {fold+1}/{n_splits} 완료")

        # 마지막 fold로 최종 모델 학습
        for model in models:
            try:
                model.fit(X, y)
            except Exception as e:
                logger.warning(f"최종 학습 실패 ({model.name}): {e}")

        return oof_preds


# ────────────────────────────────────────────────────────────────
# 2. 평가 지표
# ────────────────────────────────────────────────────────────────

def _calc_metrics(y_true: np.ndarray, y_pred: np.ndarray, horizon: str) -> dict:
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_t, y_p = y_true[mask], y_pred[mask]
    if len(y_t) == 0:
        return {"horizon": horizon, "MAPE": np.nan, "RMSE": np.nan, "DA": np.nan}

    mape = float(np.mean(np.abs((y_t - y_p) / (np.abs(y_t) + 1e-9))) * 100)
    rmse = float(np.sqrt(np.mean((y_t - y_p) ** 2)))

    # 방향 정확도 (Directional Accuracy)
    if len(y_t) > 1:
        actual_dir = np.sign(np.diff(y_t))
        pred_dir   = np.sign(np.diff(y_p))
        da = float(np.mean(actual_dir == pred_dir) * 100)
    else:
        da = np.nan

    return {"horizon": horizon, "MAPE": round(mape, 2),
            "RMSE": round(rmse, 1), "DA": round(da, 1)}


def _time_series_split(n: int, n_splits: int):
    """시간 순서를 유지하는 K-Fold 분할."""
    fold_size = n // (n_splits + 1)
    splits = []
    for i in range(n_splits):
        train_end = fold_size * (i + 1)
        val_end   = min(train_end + fold_size, n)
        splits.append((list(range(train_end)), list(range(train_end, val_end))))
    return splits


# ────────────────────────────────────────────────────────────────
# 3. 실행 진입점
# ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))

    from collectors.price_collector import get_nickel_df

    logger.info("=== Phase 1: 앙상블 모델 학습 시작 ===")

    # 데이터 로드 + 피처 생성
    raw_df = get_nickel_df(days_back=365 * 8)
    if raw_df.empty:
        logger.error("데이터 없음 — Phase 0 먼저 실행: python run_pipeline.py --mode history")
        sys.exit(1)

    feature_df = build_features(raw_df)
    logger.info(f"피처 완성: {len(feature_df)}행 × {len(CORE_FEATURES)}개 피처")

    # 학습/테스트 분할 (2020~ = 블랙스완 포함 테스트)
    train_df, test_df = train_test_split_temporal(feature_df, test_start="2020-01-01")
    logger.info(f"학습: {len(train_df)}행 | 테스트: {len(test_df)}행")

    # 앙상블 학습 (딥러닝 제외 = 빠른 실행)
    ensemble = NickelEnsemble(use_deep_learning=False)
    ensemble.fit_all(train_df)

    # 평가
    logger.info("\n=== 테스트 세트 평가 ===")
    eval_df = ensemble.evaluate(test_df)
    print(eval_df.to_string(index=False))

    # 최신 예측
    logger.info("\n=== 최신 예측 ===")
    preds = ensemble.predict_latest(feature_df)
    current_price = float(feature_df["close"].iloc[-1])
    logger.info(f"현재 가격: ${current_price:,.0f}/MT")
    for h, v in preds.items():
        change = (v['price_base'] / current_price - 1) * 100
        logger.info(
            f"D+{h}: ${v['price_base']:,.0f}  "
            f"({change:+.1f}%)  "
            f"80% CI: [{v['ci_lower_80']:,.0f} ~ {v['ci_upper_80']:,.0f}]"
        )

    # 저장
    ensemble.save()
    logger.success("=== Phase 1 완료 — 다음: Phase 2 게임이론 레이어 ===")
