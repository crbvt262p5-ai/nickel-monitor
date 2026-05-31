"""
models/game_theory.py
Phase 2 — 게임이론 전략 레이어

3개 프레임워크 결합:
  A. Nash-Stackelberg 차등 게임 (Gorelik & Zolotova 2025)
     → 생산자(Leader) / 트레이더(Follower) 균형 경로
  B. N-S-N 게임 (Zhang et al. 2022, Automatica)
     → COT 포지션 데이터로 균형 이탈 감지
  C. Multi-Agent RL 근사 (IJFMR 2025)
     → RL 에이전트로 비균형 상태 탐지 및 α 산출

출력: 조정 계수 α ∈ [-0.3, +0.3]
  P_adjusted = P_ensemble × (1 + α)
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional
from loguru import logger
from scipy.optimize import fsolve
from scipy.stats import percentileofscore


# ────────────────────────────────────────────────────────────────
# 0. 데이터 구조
# ────────────────────────────────────────────────────────────────

@dataclass
class MarketState:
    """현재 시장 상태 스냅샷."""
    price:          float           # 현재 가격 (USD/MT)
    vol_20d:        float           # 20일 연율 변동성
    lme_inventory:  float           # LME 창고 재고 (톤)
    inventory_chg:  float           # 재고 변화율 (1주)
    # COT 포지션 (없으면 None)
    cot_net_long:   Optional[float] = None   # 비상업 순롱 (계약)
    cot_net_long_pct: Optional[float] = None # 역대 분위 (0~100)
    # 생산자 헤징 추정
    producer_short_pct: float = 0.5          # 생산자 숏 비중 (0~1, 추정)
    # 거시
    usd_index:      float = 102.0
    china_pmi:      float = 50.0


@dataclass
class GameTheorySignal:
    """게임이론 레이어 최종 출력."""
    alpha:              float        # 조정 계수 [-0.3, +0.3]
    alert_level:        int          # 0~3 (Black Swan Filter로 전달)
    equilibrium_state:  str          # "STABLE" / "UNSTABLE" / "SQUEEZE_RISK"
    # 세부 신호
    nash_deviation:     float        # Nash 균형 편차 (0=균형)
    stackelberg_signal: float        # Stackelberg 신호 (-1~+1)
    rl_signal:          float        # RL 에이전트 신호 (-1~+1)
    # 설명
    reasons:            list[str] = field(default_factory=list)


# ────────────────────────────────────────────────────────────────
# 1. Framework A — Nash-Stackelberg 차등 게임
# ────────────────────────────────────────────────────────────────

class StackelbergLayer:
    """
    생산자(Leader) — 트레이더/투기자(Follower) Stackelberg 게임.

    Leader 전략: 생산량 / 헤징 비율 결정
    Follower 전략: 포지션 방향 (롱/숏) 결정

    균형 가격 경로: p* = f(cost_curve, inventory, follower_demand)
    현재 가격이 p* 대비 얼마나 이탈했는지 → α 기여
    """

    # 니켈 생산 원가 구조 (추정, USD/MT)
    COST_CURVE = {
        "laterite_NPI":     8_000,   # 인도네시아 NPI (저원가)
        "sulphide_avg":    12_000,   # 황화물 광산 평균
        "laterite_HPAL":   15_000,   # HPAL 공정 (배터리급)
        "high_cost":       20_000,   # 고원가 한계 생산자
    }
    GLOBAL_AVG_COST = 13_500  # 글로벌 평균 원가 (추정)

    def compute(self, state: MarketState) -> tuple[float, list[str]]:
        """
        Stackelberg 균형 가격 추정 및 현재 가격과의 편차 계산.
        반환: (stackelberg_signal [-1,+1], reasons)
        """
        reasons = []
        p = state.price
        c = self.GLOBAL_AVG_COST

        # ① 기초 균형 가격: 마진 × (1 + 헤징 프리미엄)
        hedge_premium = 0.08 + 0.05 * state.producer_short_pct
        p_star = c * (1 + hedge_premium)

        # ② 재고 조정: 재고 감소 → 가격 상승 압력
        if state.lme_inventory > 0:
            inv_factor = 1.0 - 0.15 * state.inventory_chg  # inventory_chg < 0 = 재고 감소
            p_star *= max(inv_factor, 0.7)

        # ③ 달러 인덱스 조정
        p_star *= (102.0 / max(state.usd_index, 80)) ** 0.3

        # ④ 현재가 vs 균형가 편차
        deviation = (p - p_star) / p_star   # +면 과매수, -면 과매도

        # ⑤ 생산자 행동 신호
        # 현재가 > 원가 × 1.5 → 한계 생산자 진입 가능 → 가격 하락 압력
        if p > c * 1.5:
            reasons.append(f"가격(${p:,.0f})이 한계원가({c*1.5:,.0f}) 초과 → 생산 증가 압력")
            signal = -0.5
        # 현재가 < 원가 × 0.9 → 생산 감소 → 가격 상승 압력
        elif p < c * 0.9:
            reasons.append(f"가격(${p:,.0f})이 원가({c*0.9:,.0f}) 하회 → 생산 감소 압력")
            signal = +0.5
        else:
            signal = -np.tanh(deviation * 2)  # 균형 회귀 방향

        reasons.append(
            f"Stackelberg 균형가: ${p_star:,.0f} | "
            f"현재가 편차: {deviation:+.1%} | 신호: {signal:+.2f}"
        )
        return float(np.clip(signal, -1.0, 1.0)), reasons


# ────────────────────────────────────────────────────────────────
# 2. Framework B — N-S-N 게임 (COT 기반 균형 감지)
# ────────────────────────────────────────────────────────────────

class NashEquilibriumLayer:
    """
    Nash-Stackelberg-Nash 게임으로 COT 포지션 균형 감지.

    다수 생산자(Leader-Nash) ↔ 다수 투기자/헤지펀드(Follower-Nash)
    균형 조건: 비상업 순포지션이 역사적 분포의 정상 범위 내

    Decision-Dependent Uncertainty(DDU):
      투기자의 포지션 자체가 변동성(불확실성)에 영향을 미침
    """

    # 임계값 (역사적 분위 기준)
    EXTREME_SHORT_PCT = 10   # 하위 10% = 극단적 숏 → 숏 스퀴즈 위험
    EXTREME_LONG_PCT  = 90   # 상위 90% = 극단적 롱 → 반전 위험
    SQUEEZE_THRESHOLD = 5    # 하위 5% = 고위험

    def compute(self, state: MarketState,
                history_cot: pd.Series = None) -> tuple[float, float, list[str]]:
        """
        반환: (nash_deviation, rl_signal_contribution, reasons)
        nash_deviation: 0=균형, +1=극단적 롱 과잉, -1=극단적 숏 과잉
        """
        reasons = []

        # COT 데이터 없으면 중립
        if state.cot_net_long is None:
            return 0.0, 0.0, ["COT 데이터 없음 — 중립"]

        cot_pct = state.cot_net_long_pct or 50.0

        # ── 극단 숏 감지 (숏 스퀴즈 위험) ──
        if cot_pct <= self.SQUEEZE_THRESHOLD:
            deviation = -1.0
            rl_contrib = +0.8   # RL: 강한 상승 신호 (스퀴즈 기대)
            reasons.append(
                f"⚠️  극단적 숏 포지션 (분위 {cot_pct:.0f}%) — 숏 스퀴즈 위험"
            )
        elif cot_pct <= self.EXTREME_SHORT_PCT:
            deviation = -0.6
            rl_contrib = +0.4
            reasons.append(f"숏 포지션 과잉 (분위 {cot_pct:.0f}%)")
        elif cot_pct >= self.EXTREME_LONG_PCT:
            deviation = +0.6
            rl_contrib = -0.4
            reasons.append(f"롱 포지션 과잉 (분위 {cot_pct:.0f}%) — 반전 주의")
        else:
            deviation = (cot_pct - 50) / 50   # -1 ~ +1 정규화
            rl_contrib = 0.0
            reasons.append(f"COT 포지션 균형권 (분위 {cot_pct:.0f}%)")

        # DDU 효과: 극단 포지션일수록 변동성이 스스로 증폭
        if abs(deviation) > 0.5:
            vol_amplifier = 1.0 + abs(deviation) * 0.3
            reasons.append(f"DDU 효과: 포지션 집중 → 변동성 증폭 ×{vol_amplifier:.2f}")
        
        return float(deviation), float(rl_contrib), reasons


# ────────────────────────────────────────────────────────────────
# 3. Framework C — Multi-Agent RL 근사 (규칙 기반 에이전트)
# ────────────────────────────────────────────────────────────────

class RLApproximationLayer:
    """
    Multi-Agent RL의 근사 구현.
    실제 RL 학습 없이 가격 패턴 + 포지션 정보로
    RL 에이전트가 학습했을 법한 신호를 규칙으로 근사.

    실제 RL (Stable-Baselines3) 연동은 use_rl=True 시 활성화.
    """

    def compute(self, state: MarketState,
                feature_row: pd.Series = None) -> tuple[float, list[str]]:
        """
        반환: (rl_signal [-1,+1], reasons)
        """
        reasons = []
        signals = []

        # ── 신호 1: 변동성 레짐 신호 ──
        if state.vol_20d > 0.60:
            # 위기 레짐: 평균 회귀 강도 높음
            signals.append(-np.sign(state.price / 15000 - 1) * 0.4)
            reasons.append(f"위기 레짐 (변동성 {state.vol_20d:.0%}) → 평균회귀 압력")
        elif state.vol_20d > 0.30:
            signals.append(0.1)
            reasons.append(f"고변동 레짐 (변동성 {state.vol_20d:.0%})")

        # ── 신호 2: 재고 신호 ──
        if state.inventory_chg < -0.10:
            signals.append(+0.3)
            reasons.append(f"재고 급감 ({state.inventory_chg:+.0%}/주) → 상승 압력")
        elif state.inventory_chg > 0.10:
            signals.append(-0.2)
            reasons.append(f"재고 증가 ({state.inventory_chg:+.0%}/주) → 하락 압력")

        # ── 신호 3: 피처 기반 (feature_row 있을 때) ──
        if feature_row is not None:
            rsi = feature_row.get("rsi_14", 50)
            zscore = feature_row.get("zscore_252d", 0)
            hurst  = feature_row.get("hurst_exponent", 0.5)

            # RSI 과매수/과매도
            if rsi > 75:
                signals.append(-0.25)
                reasons.append(f"RSI 과매수 ({rsi:.0f})")
            elif rsi < 25:
                signals.append(+0.25)
                reasons.append(f"RSI 과매도 ({rsi:.0f})")

            # Z-score 평균회귀 (Hurst < 0.5 일 때 더 강함)
            if abs(zscore) > 2.0:
                mr_strength = 0.3 * (1.0 - hurst)   # Hurst 낮을수록 회귀 강도↑
                signals.append(-np.sign(zscore) * mr_strength)
                reasons.append(
                    f"Z-score {zscore:+.1f}σ, Hurst {hurst:.2f} → 회귀 강도 {mr_strength:.2f}"
                )

        rl_signal = float(np.clip(np.sum(signals), -1.0, 1.0))
        return rl_signal, reasons


# ────────────────────────────────────────────────────────────────
# 4. 메인 게임이론 레이어
# ────────────────────────────────────────────────────────────────

class GameTheoryLayer:
    """
    3개 프레임워크를 결합하여 최종 α 산출.

    α = w_A × stackelberg_signal
      + w_B × nash_signal
      + w_C × rl_signal
    """

    # 기본 가중치 (레짐별 동적 조정)
    BASE_WEIGHTS = {
        "stackelberg": 0.35,
        "nash":        0.40,
        "rl":          0.25,
    }

    # α 클램프
    ALPHA_MAX = 0.30
    ALPHA_MIN = -0.30

    def __init__(self):
        self.stackelberg = StackelbergLayer()
        self.nash        = NashEquilibriumLayer()
        self.rl_approx   = RLApproximationLayer()

    def compute(
        self,
        state: MarketState,
        feature_row: pd.Series = None,
        history_cot: pd.Series = None,
    ) -> GameTheorySignal:
        """
        최종 게임이론 신호 및 α 산출.
        """
        all_reasons = []

        # ── Framework A: Stackelberg ──
        sg_signal, sg_reasons = self.stackelberg.compute(state)
        all_reasons.extend(sg_reasons)

        # ── Framework B: Nash (COT) ──
        nash_dev, rl_contrib, nash_reasons = self.nash.compute(state, history_cot)
        all_reasons.extend(nash_reasons)

        # ── Framework C: RL 근사 ──
        rl_signal_raw, rl_reasons = self.rl_approx.compute(state, feature_row)
        all_reasons.extend(rl_reasons)

        rl_signal = rl_signal_raw + rl_contrib

        # ── 레짐별 가중치 동적 조정 ──
        w = self._get_weights(state)

        # ── α 산출 ──
        alpha_raw = (
            w["stackelberg"] * sg_signal +
            w["nash"]        * (-nash_dev) +   # 편차 반대방향이 균형 회귀
            w["rl"]          * rl_signal
        )
        alpha = float(np.clip(alpha_raw, self.ALPHA_MIN, self.ALPHA_MAX))

        # ── 균형 상태 분류 ──
        eq_state, alert_level = self._classify_equilibrium(nash_dev, alpha, state)

        all_reasons.append(
            f"최종 α = {alpha:+.3f} "
            f"(Stackelberg {sg_signal:+.2f} × {w['stackelberg']:.2f} | "
            f"Nash {nash_dev:+.2f} × {w['nash']:.2f} | "
            f"RL {rl_signal:+.2f} × {w['rl']:.2f})"
        )

        return GameTheorySignal(
            alpha=alpha,
            alert_level=alert_level,
            equilibrium_state=eq_state,
            nash_deviation=nash_dev,
            stackelberg_signal=sg_signal,
            rl_signal=rl_signal,
            reasons=all_reasons,
        )

    def adjust_prediction(
        self,
        ensemble_price: float,
        state: MarketState,
        feature_row: pd.Series = None,
    ) -> dict:
        """
        앙상블 예측값에 게임이론 α 적용.
        반환: {price_adjusted, alpha, signal, reasons}
        """
        signal = self.compute(state, feature_row)
        adjusted = ensemble_price * (1 + signal.alpha)

        logger.info(
            f"게임이론 조정: ${ensemble_price:,.0f} → ${adjusted:,.0f} "
            f"(α={signal.alpha:+.3f}, 상태={signal.equilibrium_state})"
        )
        for r in signal.reasons:
            logger.debug(f"  · {r}")

        return {
            "price_base":     ensemble_price,
            "price_adjusted": adjusted,
            "alpha":          signal.alpha,
            "alert_level":    signal.alert_level,
            "equilibrium":    signal.equilibrium_state,
            "reasons":        signal.reasons,
        }

    # ── 내부 메서드 ───────────────────────────────────────────

    def _get_weights(self, state: MarketState) -> dict:
        """레짐에 따라 가중치 동적 조정."""
        w = self.BASE_WEIGHTS.copy()

        if state.vol_20d > 0.60:
            # 위기 레짐: COT/Nash 신호에 집중
            w["nash"] = 0.55
            w["rl"]   = 0.30
            w["stackelberg"] = 0.15
        elif state.vol_20d < 0.20:
            # 저변동 레짐: 펀더멘털(Stackelberg) 비중 증가
            w["stackelberg"] = 0.50
            w["nash"] = 0.30
            w["rl"]   = 0.20

        # 정규화
        total = sum(w.values())
        return {k: v / total for k, v in w.items()}

    def _classify_equilibrium(
        self, nash_dev: float, alpha: float, state: MarketState
    ) -> tuple[str, int]:
        """균형 상태 분류 및 경보 레벨 산출."""

        # 위기 조건 체크
        is_extreme_short = (
            state.cot_net_long_pct is not None and
            state.cot_net_long_pct <= 5
        )
        is_high_vol = state.vol_20d > 0.60
        is_large_alpha = abs(alpha) >= 0.20

        if is_extreme_short or (is_high_vol and is_large_alpha):
            return "SQUEEZE_RISK", 3
        elif abs(nash_dev) > 0.5 or is_large_alpha:
            return "UNSTABLE", 2
        elif abs(nash_dev) > 0.2 or abs(alpha) >= 0.10:
            return "WATCH", 1
        else:
            return "STABLE", 0


# ────────────────────────────────────────────────────────────────
# 5. MarketState 자동 생성 헬퍼
# ────────────────────────────────────────────────────────────────

def build_market_state(
    feature_df: pd.DataFrame,
    cot_df: pd.DataFrame = None,
) -> MarketState:
    """
    feature_df 최신 행에서 MarketState 자동 생성.
    cot_df: columns=[time, net_long] (CFTC COT, 없으면 None)
    """
    row = feature_df.iloc[-1]

    # COT 분위 계산
    cot_pct = None
    cot_val = None
    if cot_df is not None and not cot_df.empty:
        cot_val = float(cot_df["net_long"].iloc[-1])
        cot_pct = float(percentileofscore(cot_df["net_long"].dropna(), cot_val))

    return MarketState(
        price=float(row.get("close", 15000)),
        vol_20d=float(row.get("vol_20d", 0.3)),
        lme_inventory=float(row.get("lme_inventory", 100000)),
        inventory_chg=float(row.get("inventory_chg_1w", 0.0)),
        cot_net_long=cot_val,
        cot_net_long_pct=cot_pct,
        producer_short_pct=0.55,   # 추정값 (데이터 없을 시 기본값)
        usd_index=float(row.get("DTWEXBGS", 102.0)),
        china_pmi=float(row.get("NAPM", 50.0)),
    )


# ────────────────────────────────────────────────────────────────
# 6. 실행 진입점 (단독 테스트)
# ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys, os
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))

    logger.info("=== Phase 2: 게임이론 레이어 단독 테스트 ===")

    gt = GameTheoryLayer()

    # ── 시나리오 1: 정상 시장 ──
    state_normal = MarketState(
        price=15_500, vol_20d=0.22,
        lme_inventory=95_000, inventory_chg=-0.03,
        cot_net_long=12000, cot_net_long_pct=55,
        producer_short_pct=0.55, usd_index=102, china_pmi=50.5
    )
    r1 = gt.adjust_prediction(15_800, state_normal)
    print(f"\n[정상 시장]  조정가: ${r1['price_adjusted']:,.0f}  α={r1['alpha']:+.3f}  상태={r1['equilibrium']}")

    # ── 시나리오 2: 숏 스퀴즈 임박 (2022-02 재현) ──
    state_squeeze = MarketState(
        price=28_000, vol_20d=0.75,
        lme_inventory=75_000, inventory_chg=-0.12,
        cot_net_long=-45000, cot_net_long_pct=3,   # 역대 최저 숏 집중
        producer_short_pct=0.85, usd_index=97, china_pmi=49
    )
    r2 = gt.adjust_prediction(29_000, state_squeeze)
    print(f"\n[숏 스퀴즈 임박]  조정가: ${r2['price_adjusted']:,.0f}  α={r2['alpha']:+.3f}  상태={r2['equilibrium']}")
    print(f"  경보 레벨: L{r2['alert_level']}")
    for reason in r2["reasons"][:4]:
        print(f"  → {reason}")

    # ── 시나리오 3: 과매수 (투기 롱 과잉) ──
    state_overbought = MarketState(
        price=22_000, vol_20d=0.38,
        lme_inventory=60_000, inventory_chg=+0.05,
        cot_net_long=65000, cot_net_long_pct=95,
        producer_short_pct=0.30, usd_index=104, china_pmi=48
    )
    r3 = gt.adjust_prediction(22_500, state_overbought)
    print(f"\n[과매수 구간]  조정가: ${r3['price_adjusted']:,.0f}  α={r3['alpha']:+.3f}  상태={r3['equilibrium']}")

    logger.success("=== Phase 2 테스트 완료 ===")
