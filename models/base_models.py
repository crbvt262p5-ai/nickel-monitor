"""
models/base_models.py
베이스 모델 6종 — 통일된 인터페이스로 앙상블 메타러너에 연결
XGBoost / LightGBM / ARIMA-GARCH / LSTM / GRU / RandomForest
"""

import numpy as np
import pandas as pd
import pickle
import os
from abc import ABC, abstractmethod
from loguru import logger

# 모델 저장 디렉토리
MODEL_DIR = os.path.join(os.path.dirname(__file__), "saved")
os.makedirs(MODEL_DIR, exist_ok=True)


# ────────────────────────────────────────────────────────────────
# 0. 베이스 인터페이스
# ────────────────────────────────────────────────────────────────

class BaseNickelModel(ABC):
    """모든 베이스 모델의 공통 인터페이스."""

    name: str = "base"

    @abstractmethod
    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> None: ...

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray: ...

    def predict_with_ci(self, X: pd.DataFrame, n_bootstrap: int = 50) -> dict:
        """부트스트랩으로 신뢰구간 추정. 딥러닝 모델은 오버라이드."""
        preds = []
        for _ in range(n_bootstrap):
            noise = np.random.normal(0, 0.005, len(X))
            X_noisy = X * (1 + noise[:, None])
            preds.append(self.predict(X_noisy))
        preds = np.array(preds)
        return {
            "mean":    preds.mean(axis=0),
            "std":     preds.std(axis=0),
            "lower80": np.percentile(preds, 10, axis=0),
            "upper80": np.percentile(preds, 90, axis=0),
        }

    def save(self):
        path = os.path.join(MODEL_DIR, f"{self.name}.pkl")
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info(f"모델 저장: {path}")

    @classmethod
    def load(cls, name: str):
        path = os.path.join(MODEL_DIR, f"{name}.pkl")
        with open(path, "rb") as f:
            return pickle.load(f)


# ────────────────────────────────────────────────────────────────
# 1. XGBoost
# ────────────────────────────────────────────────────────────────

class XGBoostNickelModel(BaseNickelModel):
    name = "xgboost"

    def __init__(self, horizon: str = "1d"):
        self.horizon = horizon
        self.model = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series):
        try:
            import xgboost as xgb
        except ImportError:
            raise ImportError("pip install xgboost")

        self.model = xgb.XGBRegressor(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=3,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
        )
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_train, y_train)],
            verbose=False,
        )
        logger.success(f"XGBoost ({self.horizon}) 학습 완료")

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X)

    def feature_importance(self, feature_names: list) -> pd.DataFrame:
        imp = self.model.feature_importances_
        return pd.DataFrame({"feature": feature_names, "importance": imp}).sort_values(
            "importance", ascending=False
        )


# ────────────────────────────────────────────────────────────────
# 2. LightGBM
# ────────────────────────────────────────────────────────────────

class LightGBMNickelModel(BaseNickelModel):
    name = "lightgbm"

    def __init__(self, horizon: str = "1d"):
        self.horizon = horizon
        self.model = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series):
        try:
            import lightgbm as lgb
        except ImportError:
            raise ImportError("pip install lightgbm")

        self.model = lgb.LGBMRegressor(
            n_estimators=500,
            num_leaves=31,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=20,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        self.model.fit(X_train, y_train)
        logger.success(f"LightGBM ({self.horizon}) 학습 완료")

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X)


# ────────────────────────────────────────────────────────────────
# 3. Random Forest
# ────────────────────────────────────────────────────────────────

class RandomForestNickelModel(BaseNickelModel):
    name = "random_forest"

    def __init__(self, horizon: str = "1d"):
        self.horizon = horizon
        self.model = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series):
        from sklearn.ensemble import RandomForestRegressor
        self.model = RandomForestRegressor(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=5,
            n_jobs=-1,
            random_state=42,
        )
        self.model.fit(X_train, y_train)
        logger.success(f"Random Forest ({self.horizon}) 학습 완료")

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X)

    def predict_with_ci(self, X: pd.DataFrame, **kwargs) -> dict:
        """RF 트리 별 예측으로 신뢰구간 계산 (부트스트랩 불필요)."""
        tree_preds = np.array([tree.predict(X) for tree in self.model.estimators_])
        return {
            "mean":    tree_preds.mean(axis=0),
            "std":     tree_preds.std(axis=0),
            "lower80": np.percentile(tree_preds, 10, axis=0),
            "upper80": np.percentile(tree_preds, 90, axis=0),
        }


# ────────────────────────────────────────────────────────────────
# 4. ARIMA-GARCH (단기 변동성 포착)
# ────────────────────────────────────────────────────────────────

class ARIMAGARCHModel(BaseNickelModel):
    name = "arima_garch"

    def __init__(self, arima_order=(2, 1, 2), garch_order=(1, 1)):
        self.arima_order = arima_order
        self.garch_order = garch_order
        self.arima_model = None
        self.garch_model = None
        self._last_price = None
        self._residuals  = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series):
        try:
            from statsmodels.tsa.arima.model import ARIMA
            from arch import arch_model
        except ImportError:
            raise ImportError("pip install statsmodels arch")

        prices = y_train.values
        self._last_price = prices[-1]

        # ARIMA 학습
        arima = ARIMA(prices, order=self.arima_order)
        self.arima_model = arima.fit()
        residuals = self.arima_model.resid

        # GARCH(1,1) 학습 (잔차의 변동성)
        garch = arch_model(residuals, vol="Garch", p=self.garch_order[0], q=self.garch_order[1])
        self.garch_model = garch.fit(disp="off")
        self._residuals = residuals

        logger.success("ARIMA-GARCH 학습 완료")

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """단순 포인트 예측 (앙상블 메타러너용)."""
        forecast = self.arima_model.forecast(steps=len(X))
        return np.array(forecast)

    def predict_with_volatility(self, steps: int = 5) -> dict:
        """GARCH 변동성 예측 포함."""
        arima_fc  = self.arima_model.forecast(steps=steps)
        garch_fc  = self.garch_model.forecast(horizon=steps)
        vol       = np.sqrt(garch_fc.variance.values[-1])
        return {
            "mean":    arima_fc,
            "std":     vol,
            "lower80": arima_fc - 1.28 * vol,
            "upper80": arima_fc + 1.28 * vol,
        }


# ────────────────────────────────────────────────────────────────
# 5. LSTM (PyTorch)
# ────────────────────────────────────────────────────────────────

class LSTMNickelModel(BaseNickelModel):
    name = "lstm"

    def __init__(self, seq_len: int = 30, hidden_size: int = 128,
                 num_layers: int = 2, horizon: str = "1d", epochs: int = 50):
        self.seq_len     = seq_len
        self.hidden_size = hidden_size
        self.num_layers  = num_layers
        self.horizon     = horizon
        self.epochs      = epochs
        self.model       = None
        self.scaler      = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series):
        try:
            import torch
            import torch.nn as nn
            from sklearn.preprocessing import StandardScaler
        except ImportError:
            raise ImportError("pip install torch scikit-learn")

        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X_train.values)

        X_seq, y_seq = _make_sequences(X_scaled, y_train.values, self.seq_len)
        X_t = torch.FloatTensor(X_seq)
        y_t = torch.FloatTensor(y_seq)

        input_size = X_train.shape[1]
        self.model = _LSTMNet(input_size, self.hidden_size, self.num_layers)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3, weight_decay=1e-5)
        criterion = nn.MSELoss()
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5)

        self.model.train()
        for epoch in range(self.epochs):
            optimizer.zero_grad()
            output = self.model(X_t).squeeze()
            loss   = criterion(output, y_t)
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()
            scheduler.step(loss)
            if (epoch + 1) % 10 == 0:
                logger.debug(f"LSTM Epoch {epoch+1}/{self.epochs} — Loss: {loss.item():.4f}")

        logger.success(f"LSTM ({self.horizon}) 학습 완료")

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        import torch
        X_scaled = self.scaler.transform(X.values)
        if len(X_scaled) < self.seq_len:
            return np.full(len(X), np.nan)

        sequences = []
        for i in range(len(X_scaled) - self.seq_len + 1):
            sequences.append(X_scaled[i:i + self.seq_len])

        X_t = torch.FloatTensor(np.array(sequences))
        self.model.eval()
        with torch.no_grad():
            preds = self.model(X_t).squeeze().numpy()

        # 앞부분 패딩 (seq_len - 1개)
        pad = np.full(self.seq_len - 1, np.nan)
        return np.concatenate([pad, preds])


class _LSTMNet:
    """내부 PyTorch 모듈."""
    def __new__(cls, input_size, hidden_size, num_layers):
        import torch.nn as nn
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                                    batch_first=True, dropout=0.2)
                self.fc   = nn.Linear(hidden_size, 1)
            def forward(self, x):
                out, _ = self.lstm(x)
                return self.fc(out[:, -1, :])
        return Net()


# ────────────────────────────────────────────────────────────────
# 6. GRU (PyTorch) — LSTM보다 가볍고 단기 반응 빠름
# ────────────────────────────────────────────────────────────────

class GRUNickelModel(BaseNickelModel):
    name = "gru"

    def __init__(self, seq_len: int = 20, hidden_size: int = 64,
                 num_layers: int = 2, horizon: str = "1d", epochs: int = 50):
        self.seq_len     = seq_len
        self.hidden_size = hidden_size
        self.num_layers  = num_layers
        self.horizon     = horizon
        self.epochs      = epochs
        self.model       = None
        self.scaler      = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series):
        try:
            import torch
            import torch.nn as nn
            from sklearn.preprocessing import StandardScaler
        except ImportError:
            raise ImportError("pip install torch scikit-learn")

        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X_train.values)
        X_seq, y_seq = _make_sequences(X_scaled, y_train.values, self.seq_len)
        X_t = torch.FloatTensor(X_seq)
        y_t = torch.FloatTensor(y_seq)

        input_size = X_train.shape[1]

        import torch.nn as nn
        class GRUNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.gru = nn.GRU(input_size, hidden_size, num_layers,
                                  batch_first=True, dropout=0.2)
                self.fc  = nn.Linear(hidden_size, 1)
            def forward(self, x):
                out, _ = self.gru(x)
                return self.fc(out[:, -1, :])

        hidden_size = self.hidden_size
        num_layers  = self.num_layers
        self.model  = GRUNet()

        optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        criterion = nn.MSELoss()

        self.model.train()
        for epoch in range(self.epochs):
            optimizer.zero_grad()
            loss = criterion(self.model(X_t).squeeze(), y_t)
            loss.backward()
            optimizer.step()

        logger.success(f"GRU ({self.horizon}) 학습 완료")

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        import torch
        X_scaled = self.scaler.transform(X.values)
        if len(X_scaled) < self.seq_len:
            return np.full(len(X), np.nan)
        sequences = [X_scaled[i:i + self.seq_len] for i in range(len(X_scaled) - self.seq_len + 1)]
        X_t = torch.FloatTensor(np.array(sequences))
        self.model.eval()
        with torch.no_grad():
            preds = self.model(X_t).squeeze().numpy()
        pad = np.full(self.seq_len - 1, np.nan)
        return np.concatenate([pad, preds])


# ────────────────────────────────────────────────────────────────
# 7. 공통 유틸
# ────────────────────────────────────────────────────────────────

def _make_sequences(X: np.ndarray, y: np.ndarray, seq_len: int):
    """시계열 시퀀스 생성."""
    xs, ys = [], []
    for i in range(seq_len, len(X)):
        xs.append(X[i - seq_len:i])
        ys.append(y[i])
    return np.array(xs), np.array(ys)


# 모델 팩토리 — 앙상블에서 호출
MODEL_REGISTRY = {
    "xgboost":      XGBoostNickelModel,
    "lightgbm":     LightGBMNickelModel,
    "random_forest": RandomForestNickelModel,
    "arima_garch":  ARIMAGARCHModel,
    "lstm":         LSTMNickelModel,
    "gru":          GRUNickelModel,
}
