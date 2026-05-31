"""
models/signals.py — Bayesian surprise + 국면 전환 신호 감지

수식:
  surprise_t = -log P(y_t | model_{t-1})  (Hamilton filter 부산물)
  rolling_7d  = mean(surprise_{t-6..t})
  alert       = rolling_7d > percentile_95(rolling_7d 전체)

  KL(π_t || π_{t-k}) = Σ_r π_t(r) · log(π_t(r) / π_{t-k}(r))

비즈니스 임팩트: 7일 이내 누적 이상 신호 → 구매 포지션 확대 전 경고
"""

import math
import numpy as np


def compute_shift_signal(surprises_full, window=7, percentile=95):
    """
    surprises_full: np.array (full series, nan=미계산)
    Returns: dict with alert flag and diagnostic values.
    """
    valid = surprises_full[~np.isnan(surprises_full)]
    if len(valid) < window + 30:
        return {
            'active': False,
            'surprise_score': None,
            'threshold_95pct': None,
            'kl_7d': None,
            'days_since_last_shift': None,
        }

    # 롤링 7일 평균 서프라이즈
    rolling = np.array([
        float(np.mean(valid[i - window + 1: i + 1]))
        for i in range(window - 1, len(valid))
    ])

    current_score = float(rolling[-1])
    # threshold는 현재 제외한 역사 데이터로 계산 (미래 정보 오염 방지)
    threshold = float(np.percentile(rolling[:-window], percentile)) if len(rolling) > window else float(np.percentile(rolling, percentile))
    alert = bool(current_score > threshold)

    # 마지막 전환 신호 발생 이후 경과일
    days_since = None
    for i in range(len(rolling) - 2, max(-1, len(rolling) - 365), -1):
        if rolling[i] > threshold:
            days_since = len(rolling) - 1 - i
            break

    return {
        'active':              alert,
        'surprise_score':      round(current_score, 4),
        'threshold_95pct':     round(threshold, 4),
        'kl_7d':               None,   # caller가 regime_probs로 채움
        'days_since_last_shift': days_since,
    }


def compute_kl_divergence(probs_today, probs_past):
    """
    KL(π_today || π_past) — 국면 전환 강도 지표.
    값 클수록 최근 국면이 과거와 멀어짐.
    """
    if probs_today is None or probs_past is None:
        return None
    kl = 0.0
    for r in 'ABCD':
        p = max(probs_today.get(r, 0.0), 1e-10)
        q = max(probs_past.get(r,  0.0), 1e-10)
        kl += p * math.log(p / q)
    return round(kl, 4)


def rolling_surprise_series(surprises_full, window=7):
    """7일 롤링 평균 서프라이즈 전체 시계열 반환 (차트용)."""
    valid = surprises_full[~np.isnan(surprises_full)]
    if len(valid) < window:
        return []
    return [
        round(float(np.mean(valid[i - window + 1: i + 1])), 4)
        for i in range(window - 1, len(valid))
    ]
