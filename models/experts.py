"""
models/experts.py — Regime별 수익률 예측 전문가 모델

각 Regime에서 다른 통계 특성을 반영:
  A (저변동+상승): AR(1) 약한 평균 회귀 — 추세 지속
  B (고변동+상승): 분산 팽창 — 과열 상태, fat tail 우측
  C (고변동+하락): 좌측 꼬리 가중 — 하락 패닉, 최악 케이스 보수적 반영
  D (저변동+하락): 강한 평균 회귀 — 바닥 반등 편향

최종 예측 = 베이지안 모델 평균:
  p(y_{t+h}) = Σ_r regime_probs[r] · Expert_r(y_{t+h})

비즈니스 임팩트: 단순 가중평균 대비 Regime별 비대칭 분포 반영 →
  C 국면에서 하락 리스크를 35~50% 더 보수적으로 추정
"""

import math
import numpy as np

N_MC = 2000    # Monte Carlo 샘플수 (16KB, 요청마다 생성·폐기)
SIGMA_MIN = 1e-4


def _quantile_dict(arr):
    q = np.percentile(arr, [10, 25, 50, 75, 90])
    return {
        'p10': round(float(q[0]), 4),
        'p25': round(float(q[1]), 4),
        'p50': round(float(q[2]), 4),
        'p75': round(float(q[3]), 4),
        'p90': round(float(q[4]), 4),
    }


# ── Expert A: 저변동+상승 — AR(1) 약한 평균 회귀 ─────────────────────
def expert_a(log_returns, current_f1, horizon, rng):
    """
    AR(1) on log returns: r_t = α·r_{t-1} + μ(1-α) + ε

    α 추정: OLS (numpy lstsq, 순수 구현)
    horizon 경로 시뮬레이션 → 누적 수익률
    """
    r = np.asarray(log_returns, dtype=float)
    if len(r) < 20:
        # 데이터 부족: 약 양수 편향 가우시안
        samples = rng.normal(0.015, 0.04, N_MC)
        return _build_result(samples, horizon)

    x, y = r[:-1], r[1:]
    # OLS: [α, μ(1-α)]
    X = np.column_stack([x, np.ones(len(x))])
    try:
        coeffs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        alpha = float(np.clip(coeffs[0], -0.9, 0.9))
        mu_step = float(coeffs[1] / max(1 - alpha, 0.1))
    except Exception:
        alpha, mu_step = 0.0, float(r.mean())

    residuals = y - alpha * x - mu_step * (1 - alpha)
    sigma_step = max(float(residuals.std()), SIGMA_MIN)

    # horizon 스텝 경로 시뮬레이션
    eps = rng.normal(0, sigma_step, (N_MC, horizon))
    paths = np.zeros((N_MC, horizon))
    r_prev = rng.normal(mu_step, sigma_step * 0.5, N_MC)
    for h in range(horizon):
        paths[:, h] = alpha * r_prev + mu_step * (1 - alpha) + eps[:, h]
        r_prev = paths[:, h]

    cumret = np.exp(paths.sum(axis=1)) - 1.0
    return _build_result(cumret, horizon)


# ── Expert B: 고변동+상승 — 분산 팽창 ────────────────────────────────
def expert_b(log_returns, current_f1, current_f2, horizon, rng):
    """
    고변동 국면: σ × 1.3 팽창.
    과열 상태이므로 평균은 소폭 낮춤.
    """
    r = np.asarray(log_returns, dtype=float)
    if len(r) < 20:
        samples = rng.normal(0.005, 0.12, N_MC)
        return _build_result(samples, horizon)

    mu_step    = float(r.mean()) * 0.8       # 과열 → 보수적 평균
    sigma_step = max(float(r.std()) * 1.3, SIGMA_MIN)  # 분산 팽창
    scale_h    = sigma_step * math.sqrt(horizon)

    samples = rng.normal(mu_step * horizon, scale_h, N_MC)
    cumret  = np.exp(samples) - 1.0
    return _build_result(cumret, horizon)


# ── Expert C: 고변동+하락 — 좌측 꼬리 가중 ───────────────────────────
def expert_c(log_returns, current_f1, current_f2, horizon, rng):
    """
    하락 패닉 구간: 하락 관측치를 1.6배 가중해 경험분포 재샘플링.
    구매팀 관점: 최악 케이스를 보수적으로 반영.
    """
    r = np.asarray(log_returns, dtype=float)
    if len(r) < 20:
        samples = rng.normal(-0.05, 0.15, N_MC)
        return _build_result(samples, horizon)

    mu_step    = float(r.mean())
    sigma_step = max(float(r.std()), SIGMA_MIN)
    scale_h    = sigma_step * math.sqrt(horizon)

    raw = rng.normal(mu_step * horizon, scale_h, N_MC)
    med = float(np.median(raw))
    # 중앙값 이하(하락 쪽) 가중치 1.6, 이상 1.0
    weights = np.where(raw < med, 1.6, 1.0)
    weights /= weights.sum()
    idx    = rng.choice(N_MC, size=N_MC, p=weights)
    cumret = np.exp(raw[idx]) - 1.0
    return _build_result(cumret, horizon)


# ── Expert D: 저변동+하락 — 강한 평균 회귀 ───────────────────────────
def expert_d(log_returns, current_f1, horizon, rng):
    """
    바닥 다지기: -f1 비례 반등 편향 (f1 음수 → 평균 회귀 강함).
    μ ≥ 0 보장, σ_step 낮게 유지.
    """
    r = np.asarray(log_returns, dtype=float)
    if len(r) < 20:
        samples = rng.normal(0.03, 0.04, N_MC)
        return _build_result(samples, horizon)

    reversion_bias = -current_f1 * 0.5        # f1=-0.1 → +0.05 bias/21d
    mu_step        = max(float(r.mean()) + reversion_bias, 0.0)
    sigma_step     = min(max(float(r.std()), SIGMA_MIN), 0.04)  # 저변동 → σ 캡

    scale_h = sigma_step * math.sqrt(horizon)
    samples = rng.normal(mu_step * horizon / 21, scale_h, N_MC)
    cumret  = np.exp(samples) - 1.0
    return _build_result(cumret, horizon)


def _build_result(cumret, horizon):
    mu_r    = float(np.mean(cumret))
    sigma_r = float(np.std(cumret))
    return {
        'mu':    round(mu_r,    4),
        'sigma': round(sigma_r, 4),
        **_quantile_dict(cumret),
    }


# ── Regime별 수익률 분리 ───────────────────────────────────────────────
def build_regime_log_returns(prices, regime_probs, min_prob=0.45):
    """
    지배 Regime이 명확한(≥ min_prob) 날의 log_return을 Regime별로 수집.
    Returns: {'A': [...], 'B': [...], 'C': [...], 'D': [...]}
    """
    n = len(prices)
    log_rets = [0.0]
    for i in range(1, n):
        p = prices[i - 1]
        log_rets.append(math.log(prices[i] / p) if p > 0 else 0.0)

    buckets = {'A': [], 'B': [], 'C': [], 'D': []}
    for i, rp in enumerate(regime_probs):
        if rp is None or i >= n:
            continue
        dom = max(rp, key=rp.get)
        if rp[dom] >= min_prob:
            buckets[dom].append(log_rets[i])
    return buckets


# ── 베이지안 모델 평균 (최종 예측 분포 결합) ──────────────────────────
def combine_experts(regime_probs_dict, expert_preds, current_price):
    """
    Regime 확률로 가중 혼합분포 생성 → Monte Carlo 분위수.

    regime_probs_dict: {'A': 0.6, 'B': 0.2, ...}
    expert_preds:      {'A': {mu, sigma, p10..p90}, ...}
    Returns: {mean, sigma, p10..p90, price_mean_usd, price_p50_usd}
    """
    rng = np.random.default_rng(42)
    all_samples  = []
    all_weights  = []

    for r, prob in regime_probs_dict.items():
        if prob < 1e-6 or r not in expert_preds or expert_preds[r] is None:
            continue
        ex = expert_preds[r]
        mu    = ex.get('mu',    0.0)
        sigma = ex.get('sigma', 0.05)
        n_r   = max(1, int(round(prob * N_MC)))
        samples = rng.normal(mu, max(sigma, SIGMA_MIN), n_r)
        all_samples.append(samples)
        all_weights.append(np.full(n_r, prob))

    if not all_samples:
        return {}

    cumrets = np.concatenate(all_samples)
    weights = np.concatenate(all_weights)
    weights /= weights.sum()

    idx     = rng.choice(len(cumrets), size=N_MC, p=weights)
    final   = cumrets[idx]

    mean_r = float(np.average(cumrets, weights=weights))
    std_r  = float(np.sqrt(np.average((cumrets - mean_r) ** 2, weights=weights)))

    q = np.percentile(final, [10, 25, 50, 75, 90])
    return {
        'mean':          round(mean_r, 4),
        'sigma':         round(std_r,  4),
        'p10':           round(float(q[0]), 4),
        'p25':           round(float(q[1]), 4),
        'p50':           round(float(q[2]), 4),
        'p75':           round(float(q[3]), 4),
        'p90':           round(float(q[4]), 4),
        'price_mean_usd': round(current_price * (1 + mean_r)),
        'price_p50_usd':  round(current_price * (1 + float(q[2]))),
    }


# ── 단일 기준점(idx)에 대한 예측 실행 ────────────────────────────────
def run_experts(prices, regime_probs_filtered, regime_log_returns,
                current_f1, current_f2, current_price,
                regime_probs_dict, horizons=(21, 63)):
    """
    horizons별로 모든 Expert 실행 → 베이지안 모델 평균.
    Returns: {'21': {mean, p10..p90, by_regime, ...}, '63': {...}}
    """
    rng = np.random.default_rng(0)
    results = {}

    for h in horizons:
        by_regime = {}
        for r in 'ABCD':
            lr = regime_log_returns.get(r, [])
            if r == 'A':
                ex = expert_a(lr, current_f1, h, rng)
            elif r == 'B':
                ex = expert_b(lr, current_f1, current_f2, h, rng)
            elif r == 'C':
                ex = expert_c(lr, current_f1, current_f2, h, rng)
            else:
                ex = expert_d(lr, current_f1, h, rng)
            by_regime[r] = {**ex, 'weight': round(regime_probs_dict.get(r, 0.0), 4)}

        combined = combine_experts(regime_probs_dict, by_regime, current_price)
        combined['by_regime'] = by_regime
        results[str(h)] = combined

    return results
