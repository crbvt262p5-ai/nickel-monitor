"""
models/hmm.py — Factored Hamilton Filter HMM (numpy/scipy only)

두 독립 2-state HMM (Trend, Volatility) 결합 → 4 Regime 확률

  Trend HMM:  y = f1_t,  s ∈ {0:down, 1:up}
  Vol   HMM:  y = f2_t,  s ∈ {0:low,  1:high}

  결합 (독립 가정):
    p(A) = p(up) · p(low)     [저변동+상승 / 매입 적기]
    p(B) = p(up) · p(high)    [고변동+상승 / 고점 주의]
    p(C) = p(down) · p(high)  [고변동+하락 / 관망]
    p(D) = p(down) · p(low)   [저변동+하락 / 바닥 신호]

수식 (Hamilton filter):
  ξ_{t|t-1}(j) = Σ_i P_ij · ξ_{t-1|t-1}(i)             ← predict
  ξ_{t|t}(j)   = N(y_t;μ_j,σ_j) · ξ_{t|t-1}(j) / Z_t   ← update
  surprise_t    = -log Z_t                                 ← 베이지안 서프라이즈

비즈니스 임팩트: 전이 prior(0.95)로 관성 부여 → sigmoid 대비 false signal 감소
"""

import math
import json
import os
import time
from datetime import datetime

import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm

CACHE_PATH = os.path.join(os.path.dirname(__file__), '..', 'cache', 'hmm_params.json')
SIGMA_FLOOR = 0.005   # 선형 보간 데이터 → 분산 과소추정 방지


# ── 스칼라 가우시안 (루프 내 사용, math 모듈로 오버헤드 최소화) ────────
def _logpdf(x, mu, sigma):
    sigma = max(sigma, SIGMA_FLOOR)
    z = (x - mu) / sigma
    return -0.5 * z * z - math.log(sigma) - 0.9189385332  # 0.5*log(2π)


# ── 2-state Gaussian HMM ──────────────────────────────────────────────
class HMM2State:
    """
    2-state Gaussian HMM.

    파라미터: μ(2,), σ(2,), P(2×2 전이행렬), π(2, 초기분포)
    학습: Baum-Welch EM — emission log-prob 사전 벡터화, 루프는 스칼라 연산
    추론: Hamilton filter (forward-only), O(T) — surprise 동시 계산
    """

    def __init__(self):
        self.mu    = np.array([0.0, 0.0])
        self.sigma = np.array([0.1, 0.1])
        self.P     = np.array([[0.95, 0.05],
                               [0.05, 0.95]])   # 높은 대각 → 국면 관성
        self.pi    = np.array([0.5, 0.5])

    # ── E-step: forward-backward (log domain) ──────────────────────────
    def _forward(self, log_emit):
        """log_emit: (T,2). Returns log_alpha (T,2) and total log-likelihood."""
        T = len(log_emit)
        log_P = np.log(np.clip(self.P, 1e-300, None))

        log_alpha = np.empty((T, 2))
        log_alpha[0] = np.log(self.pi + 1e-300) + log_emit[0]

        # 루프 내부는 스칼라 math 연산 (numpy 함수 호출 오버헤드 제거)
        lp00, lp01 = float(log_P[0, 0]), float(log_P[0, 1])
        lp10, lp11 = float(log_P[1, 0]), float(log_P[1, 1])

        for t in range(1, T):
            a0, a1 = float(log_alpha[t - 1, 0]), float(log_alpha[t - 1, 1])
            e0, e1 = float(log_emit[t, 0]),      float(log_emit[t, 1])

            # logsumexp 인라인 (K=2)
            s00, s10 = a0 + lp00, a1 + lp10
            m0 = s00 if s00 > s10 else s10
            log_alpha[t, 0] = m0 + math.log(math.exp(s00 - m0) + math.exp(s10 - m0)) + e0

            s01, s11 = a0 + lp01, a1 + lp11
            m1 = s01 if s01 > s11 else s11
            log_alpha[t, 1] = m1 + math.log(math.exp(s01 - m1) + math.exp(s11 - m1)) + e1

        ll = float(logsumexp(log_alpha[-1]))
        return log_alpha, ll

    def _backward(self, log_emit):
        """Returns log_beta (T,2)."""
        T = len(log_emit)
        log_P = np.log(np.clip(self.P, 1e-300, None))
        lp00, lp01 = float(log_P[0, 0]), float(log_P[0, 1])
        lp10, lp11 = float(log_P[1, 0]), float(log_P[1, 1])

        log_beta = np.zeros((T, 2))   # log_beta[T-1] = log(1) = 0

        for t in range(T - 2, -1, -1):
            b0, b1 = float(log_beta[t + 1, 0]), float(log_beta[t + 1, 1])
            e0, e1 = float(log_emit[t + 1, 0]), float(log_emit[t + 1, 1])

            s00 = lp00 + e0 + b0; s01 = lp01 + e1 + b1
            m0 = s00 if s00 > s01 else s01
            log_beta[t, 0] = m0 + math.log(math.exp(s00 - m0) + math.exp(s01 - m0))

            s10 = lp10 + e0 + b0; s11 = lp11 + e1 + b1
            m1 = s10 if s10 > s11 else s11
            log_beta[t, 1] = m1 + math.log(math.exp(s10 - m1) + math.exp(s11 - m1))

        return log_beta

    def _e_step(self, y, log_emit):
        log_alpha, ll = self._forward(log_emit)
        log_beta       = self._backward(log_emit)

        # γ_t(j) = P(s_t=j | y_{1..T})
        log_gamma = log_alpha + log_beta
        log_gamma -= logsumexp(log_gamma, axis=1, keepdims=True)
        gamma = np.exp(log_gamma)                              # (T, 2)

        # ξ_t(i,j) = P(s_t=i, s_{t+1}=j | y_{1..T})  — 메모리 절약: (T-1,2,2)
        T = len(y)
        log_P = np.log(np.clip(self.P, 1e-300, None))
        log_xi = (log_alpha[:-1, :, None]              # (T-1,2,1)
                  + log_P[None, :, :]                  # (1,2,2)  P[i,j]
                  + log_emit[1:, None, :]              # (T-1,1,2)
                  + log_beta[1:, None, :])             # (T-1,1,2)
        log_xi -= logsumexp(log_xi.reshape(T - 1, -1), axis=1)[:, None, None]
        xi = np.exp(log_xi)                                    # (T-1,2,2)

        return gamma, xi, ll

    # ── M-step ─────────────────────────────────────────────────────────
    def _m_step(self, y, gamma, xi):
        # 전이행렬
        xi_sum  = xi.sum(axis=0)                               # (2,2)
        row_sum = xi_sum.sum(axis=1, keepdims=True)
        self.P  = xi_sum / np.maximum(row_sum, 1e-10)

        # Emission
        g_sum = gamma.sum(axis=0)                              # (2,)
        for j in range(2):
            w = gamma[:, j]
            self.mu[j]    = float((w * y).sum() / max(g_sum[j], 1e-10))
            var           = float((w * (y - self.mu[j]) ** 2).sum() / max(g_sum[j], 1e-10))
            self.sigma[j] = max(math.sqrt(max(var, 0.0)), SIGMA_FLOOR)

        self.pi = gamma[0] / gamma[0].sum()

    # ── 초기화: 중앙값 기준 hard-assign ────────────────────────────────
    def _initialize(self, y):
        thr = float(np.median(y))
        lo, hi = y[y < thr], y[y >= thr]

        self.mu[0]    = float(lo.mean()) if len(lo) > 0 else float(y.mean()) - float(y.std())
        self.mu[1]    = float(hi.mean()) if len(hi) > 0 else float(y.mean()) + float(y.std())
        self.sigma[0] = max(float(lo.std()) if len(lo) > 1 else SIGMA_FLOOR, SIGMA_FLOOR)
        self.sigma[1] = max(float(hi.std()) if len(hi) > 1 else SIGMA_FLOOR, SIGMA_FLOOR)
        self.P  = np.array([[0.95, 0.05], [0.05, 0.95]])
        self.pi = np.array([0.5, 0.5])

    # ── Baum-Welch EM ──────────────────────────────────────────────────
    def fit(self, y, max_iter=30, tol=1e-4):
        """
        y: 1D float array (관측값).
        Returns: final log-likelihood.
        """
        self._initialize(y)
        prev_ll = -math.inf

        for _ in range(max_iter):
            # 전체 emission log-prob 사전 벡터화 (루프 외)
            log_emit = np.column_stack([
                norm.logpdf(y, loc=self.mu[j], scale=max(self.sigma[j], SIGMA_FLOOR))
                for j in range(2)
            ])
            gamma, xi, ll = self._e_step(y, log_emit)
            self._m_step(y, gamma, xi)

            if abs(ll - prev_ll) < tol:
                break
            prev_ll = ll

        return prev_ll

    # ── Hamilton Filter (forward-only, 추론) ───────────────────────────
    def hamilton_filter(self, y):
        """
        실시간 추론: forward pass만 수행.

        Returns:
          filtered (T,2): 필터링된 상태 확률
          surprises (T,): surprise_t = -log P(y_t | y_{1..t-1})
        """
        T = len(y)
        filtered  = np.empty((T, 2))
        surprises = np.empty(T)

        lp00, lp01 = math.log(max(self.P[0, 0], 1e-300)), math.log(max(self.P[0, 1], 1e-300))
        lp10, lp11 = math.log(max(self.P[1, 0], 1e-300)), math.log(max(self.P[1, 1], 1e-300))

        xi0, xi1 = float(self.pi[0]), float(self.pi[1])

        for t in range(T):
            # Predict: ξ_{t|t-1}
            pred0 = xi0 * self.P[0, 0] + xi1 * self.P[1, 0]
            pred1 = xi0 * self.P[0, 1] + xi1 * self.P[1, 1]

            # Emission likelihoods
            lik0 = math.exp(_logpdf(float(y[t]), float(self.mu[0]), float(self.sigma[0])))
            lik1 = math.exp(_logpdf(float(y[t]), float(self.mu[1]), float(self.sigma[1])))

            # Predictive likelihood → surprise (Hamilton filter 부산물)
            pred_lik = lik0 * pred0 + lik1 * pred1
            surprises[t] = -math.log(max(pred_lik, 1e-300))

            # Update: ξ_{t|t}
            joint0, joint1 = lik0 * pred0, lik1 * pred1
            total = joint0 + joint1
            if total < 1e-300:
                xi0, xi1 = 0.5, 0.5
            else:
                xi0, xi1 = joint0 / total, joint1 / total

            filtered[t, 0] = xi0
            filtered[t, 1] = xi1

        return filtered, surprises

    def to_dict(self):
        return {
            'mu':         self.mu.tolist(),
            'sigma':      self.sigma.tolist(),
            'transition': self.P.tolist(),
            'pi':         self.pi.tolist(),
        }

    def from_dict(self, d):
        self.mu    = np.array(d['mu'],         dtype=float)
        self.sigma = np.array(d['sigma'],      dtype=float)
        self.P     = np.array(d['transition'], dtype=float)
        self.pi    = np.array(d['pi'],         dtype=float)
        return self


# ── Factored HMM (Trend × Vol) ───────────────────────────────────────
class FactoredHMM:
    """
    Trend HMM (f1) × Vol HMM (f2) → 4 Regime 확률 (독립 가정).

    State convention:
      trend: 0=down, 1=up   (μ₁ > μ₀ 보장)
      vol:   0=low,  1=high (μ₁ > μ₀ 보장)
    """

    def __init__(self):
        self.trend_hmm = HMM2State()
        self.vol_hmm   = HMM2State()
        self.trained_at     = None
        self.data_end_date  = None

    # ── 학습 ──────────────────────────────────────────────────────────
    def fit(self, f1_series, f2_series, n_seeds=3):
        """
        n_seeds random restarts — 최고 log-likelihood 채택.
        Returns (trend_ll, vol_ll).
        """
        valid = [
            i for i in range(len(f1_series))
            if f1_series[i] is not None and f2_series[i] is not None
        ]
        f1 = np.array([f1_series[i] for i in valid], dtype=float)
        f2 = np.array([f2_series[i] for i in valid], dtype=float)

        best = {'trend': (-math.inf, None), 'vol': (-math.inf, None)}

        for seed in range(n_seeds):
            # 각 seed: mu 초기화에 약간의 노이즈 추가
            for name, arr, key in [('trend', f1, 'trend'), ('vol', f2, 'vol')]:
                hmm = HMM2State()
                np.random.seed(seed)
                hmm._initialize(arr)
                hmm.mu += np.random.normal(0, arr.std() * 0.05, 2)
                ll = hmm.fit(arr)
                if ll > best[key][0]:
                    best[key] = (ll, hmm.to_dict())

        self.trend_hmm.from_dict(best['trend'][1])
        self.vol_hmm.from_dict(best['vol'][1])
        self._ensure_state_ordering()
        self.trained_at = datetime.utcnow().isoformat()
        return best['trend'][0], best['vol'][0]

    def _ensure_state_ordering(self):
        """State 0 = lower mean, State 1 = higher mean (up/high 레이블 보장)."""
        if self.trend_hmm.mu[0] > self.trend_hmm.mu[1]:
            self.trend_hmm.mu    = self.trend_hmm.mu[::-1].copy()
            self.trend_hmm.sigma = self.trend_hmm.sigma[::-1].copy()
            self.trend_hmm.pi    = self.trend_hmm.pi[::-1].copy()
            self.trend_hmm.P     = self.trend_hmm.P[::-1, ::-1].copy()

        if self.vol_hmm.mu[0] > self.vol_hmm.mu[1]:
            self.vol_hmm.mu    = self.vol_hmm.mu[::-1].copy()
            self.vol_hmm.sigma = self.vol_hmm.sigma[::-1].copy()
            self.vol_hmm.pi    = self.vol_hmm.pi[::-1].copy()
            self.vol_hmm.P     = self.vol_hmm.P[::-1, ::-1].copy()

    # ── 추론: 전체 시계열 Hamilton filter ─────────────────────────────
    def filter(self, f1_series, f2_series):
        """
        전체 시계열에 Hamilton filter 적용.

        Returns:
          regime_probs: list[dict|None], 길이=len(f1_series)
          surprises:    np.array, 길이=len(f1_series), nan=미계산
        """
        valid_idx = [
            i for i in range(len(f1_series))
            if f1_series[i] is not None and f2_series[i] is not None
        ]
        f1 = np.array([f1_series[i] for i in valid_idx], dtype=float)
        f2 = np.array([f2_series[i] for i in valid_idx], dtype=float)

        trend_filt, trend_surp = self.trend_hmm.hamilton_filter(f1)
        vol_filt,   vol_surp   = self.vol_hmm.hamilton_filter(f2)

        # State 1 = up (trend), State 1 = high (vol)
        p_up   = trend_filt[:, 1]
        p_down = trend_filt[:, 0]
        p_high = vol_filt[:, 1]
        p_low  = vol_filt[:, 0]

        probs_mat = np.column_stack([
            p_up * p_low,     # A
            p_up * p_high,    # B
            p_down * p_high,  # C
            p_down * p_low,   # D
        ])

        # 전체 시계열 길이로 매핑
        n_full = len(f1_series)
        regime_probs = [None] * n_full
        for k, full_i in enumerate(valid_idx):
            regime_probs[full_i] = {
                'A': round(float(probs_mat[k, 0]), 4),
                'B': round(float(probs_mat[k, 1]), 4),
                'C': round(float(probs_mat[k, 2]), 4),
                'D': round(float(probs_mat[k, 3]), 4),
            }

        # 합산 서프라이즈 (trend + vol 평균)
        surprises_full = np.full(n_full, float('nan'))
        combined = (trend_surp + vol_surp) / 2.0
        for k, full_i in enumerate(valid_idx):
            surprises_full[full_i] = float(combined[k])

        return regime_probs, surprises_full

    # ── 캐시 I/O ──────────────────────────────────────────────────────
    def save(self, path=None):
        path = path or CACHE_PATH
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, 'w') as f:
            json.dump({
                'trained_at':    self.trained_at,
                'data_end_date': self.data_end_date,
                'trend':         self.trend_hmm.to_dict(),
                'vol':           self.vol_hmm.to_dict(),
            }, f, indent=2)

    def load(self, path=None):
        path = path or CACHE_PATH
        with open(path) as f:
            d = json.load(f)
        self.trained_at    = d.get('trained_at')
        self.data_end_date = d.get('data_end_date')
        self.trend_hmm.from_dict(d['trend'])
        self.vol_hmm.from_dict(d['vol'])
        return self

    def cache_valid(self, data_end_date, max_age_hours=24, path=None):
        path = path or CACHE_PATH
        if not os.path.exists(path):
            return False
        try:
            if (time.time() - os.path.getmtime(path)) / 3600 > max_age_hours:
                return False
            with open(path) as f:
                d = json.load(f)
            return d.get('data_end_date') == data_end_date
        except Exception:
            return False
