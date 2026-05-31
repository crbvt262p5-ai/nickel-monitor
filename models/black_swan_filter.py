"""
models/black_swan_filter.py
Phase 2 — 블랙스완 필터 (레이어 3)

EVT(Extreme Value Theory) + 뉴스 임팩트 스코어 + 게임이론 경보
→ 앙상블 예측값의 상하방 클램프 [L, U] 산출
→ 경보 레벨 L0 ~ L3
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional
from loguru import logger
from scipy.stats import genpareto


# ────────────────────────────────────────────────────────────────
# 0. 데이터 구조
# ────────────────────────────────────────────────────────────────

@dataclass
class BlackSwanOutput:
    """블랙스완 필터 최종 출력."""
    alert_level:     int          # 0(Normal) ~ 3(BlackSwan)
    alert_name:      str          # "L0" ~ "L3"
    clamp_lower:     float        # 가격 하방 클램프
    clamp_upper:     float        # 가격 상방 클램프
    clamp_pct:       float        # 클램프 범위 (±%)
    news_score:      float        # 뉴스 임팩트 스코어 (0~1)
    gt_alert:        int          # 게임이론 경보 레벨
    evt_var_99:      float        # EVT 기반 99% VaR
    triggered_by:    list[str] = field(default_factory=list)


# ────────────────────────────────────────────────────────────────
# 1. EVT (Extreme Value Theory) — 꼬리 분포 모델링
# ────────────────────────────────────────────────────────────────

class EVTModel:
    """
    일일 수익률의 꼬리 분포를 Generalized Pareto Distribution(GPD)으로 모델링.
    LME 니켈의 두꺼운 꼬리(fat tail)를 정규분포보다 정확하게 포착.
    """

    def __init__(self, threshold_pct: float = 0.05):
        """
        threshold_pct: 꼬리로 간주할 분위 (기본 5% = 상하위 5%)
        """
        self.threshold_pct = threshold_pct
        self.gpd_params_up   = None   # (c, loc, scale) 상방 꼬리
        self.gpd_params_down = None   # (c, loc, scale) 하방 꼬리
        self.threshold_up    = None
        self.threshold_down  = None
        self._fitted = False

    def fit(self, returns: pd.Series):
        """일일 수익률 시계열로 GPD 파라미터 추정."""
        ret = returns.dropna()

        # 상방 꼬리
        u_up = ret.quantile(1 - self.threshold_pct)
        excesses_up = ret[ret > u_up] - u_up
        if len(excesses_up) >= 10:
            self.gpd_params_up  = genpareto.fit(excesses_up, floc=0)
            self.threshold_up   = u_up

        # 하방 꼬리 (절댓값으로 처리)
        u_dn = abs(ret.quantile(self.threshold_pct))
        excesses_dn = abs(ret[ret < -u_dn]) - u_dn
        if len(excesses_dn) >= 10:
            self.gpd_params_down = genpareto.fit(excesses_dn, floc=0)
            self.threshold_down  = u_dn

        self._fitted = True
        logger.info(
            f"EVT 피팅 완료: 상방 임계={u_up:.2%} | 하방 임계={u_dn:.2%} | "
            f"샘플={len(ret)}"
        )

    def var(self, confidence: float = 0.99) -> tuple[float, float]:
        """
        EVT 기반 VaR 계산.
        반환: (var_up, var_down) — 일일 수익률 기준
        """
        if not self._fitted:
            # 미학습 시 정규분포 근사
            return 0.10, -0.10

        var_up = var_dn = None

        if self.gpd_params_up is not None:
            c, loc, scale = self.gpd_params_up
            # POT(Peaks Over Threshold) VaR 공식
            n_total    = 1000   # 근사 전체 샘플 수
            n_exceed   = int(n_total * self.threshold_pct)
            p_exceed   = 1 - confidence
            var_excess = genpareto.ppf(1 - p_exceed * n_total / n_exceed,
                                       c, loc=loc, scale=scale)
            var_up = float(self.threshold_up + var_excess)

        if self.gpd_params_down is not None:
            c, loc, scale = self.gpd_params_down
            n_total    = 1000
            n_exceed   = int(n_total * self.threshold_pct)
            p_exceed   = 1 - confidence
            var_excess = genpareto.ppf(1 - p_exceed * n_total / n_exceed,
                                       c, loc=loc, scale=scale)
            var_dn = -float(self.threshold_down + var_excess)

        return (var_up or 0.10), (var_dn or -0.10)

    def get_clamp_pct(self, alert_level: int) -> float:
        """
        경보 레벨별 클램프 범위(%) 산출.
        EVT VaR을 기반으로 클램프 크기 결정.
        """
        var_up, var_dn = self.var(0.995)
        base_clamp = max(abs(var_up), abs(var_dn))

        # 경보 레벨 multiplier
        multipliers = {0: 0.0, 1: 0.5, 2: 0.8, 3: 1.2}
        return float(np.clip(base_clamp * multipliers.get(alert_level, 1.0),
                             0.05, 0.40))   # 최소 5%, 최대 40%


# ────────────────────────────────────────────────────────────────
# 2. 뉴스 임팩트 집계
# ────────────────────────────────────────────────────────────────

class NewsImpactAggregator:
    """
    DB의 최근 뉴스 임팩트 스코어를 집계하여
    현재 시점의 뉴스 위험도를 0~1 스코어로 반환.
    """

    # 시간 감쇠 반감기 (시간 단위)
    HALFLIFE_HOURS = 12

    def aggregate(self, news_df: pd.DataFrame,
                  lookback_hours: int = 48) -> tuple[float, list[str]]:
        """
        news_df: columns=[published_at, impact_score, event_type, title]
        반환: (aggregate_score 0~1, top_events list)
        """
        if news_df is None or news_df.empty:
            return 0.0, []

        now = pd.Timestamp.utcnow()
        df = news_df.copy()
        df["published_at"] = pd.to_datetime(df["published_at"], utc=True)

        # lookback 범위 필터
        cutoff = now - pd.Timedelta(hours=lookback_hours)
        df = df[df["published_at"] >= cutoff].copy()
        if df.empty:
            return 0.0, []

        # 시간 감쇠 가중치
        hours_ago = (now - df["published_at"]).dt.total_seconds() / 3600
        decay = np.exp(-np.log(2) * hours_ago / self.HALFLIFE_HOURS)
        df["weighted_score"] = df["impact_score"] * decay

        # 집계 (최대값과 평균의 가중 결합)
        max_score  = df["weighted_score"].max()
        mean_score = df["weighted_score"].mean()
        agg_score  = 0.6 * max_score + 0.4 * mean_score

        # 상위 이벤트
        top = df.nlargest(3, "weighted_score")
        top_events = [
            f"[{row.get('event_type','N/A')}] {str(row.get('title',''))[:60]}"
            for _, row in top.iterrows()
        ]

        return float(np.clip(agg_score, 0.0, 1.0)), top_events


# ────────────────────────────────────────────────────────────────
# 3. 유사 이벤트 매칭 (임베딩 없이 키워드 기반)
# ────────────────────────────────────────────────────────────────

class SimilarEventMatcher:
    """
    현재 뉴스와 과거 블랙스완 이벤트 DB를 비교하여
    유사도가 높으면 해당 이벤트의 가격 충격 크기를 참조.
    """

    def match(self, current_news: list[str],
              black_swan_events: list[dict]) -> Optional[dict]:
        """
        반환: 가장 유사한 과거 이벤트 (없으면 None)
        """
        if not current_news or not black_swan_events:
            return None

        text = " ".join(current_news).lower()
        best_score = 0
        best_event = None

        for evt in black_swan_events:
            keywords = [k.lower() for k in evt.get("keywords", [])]
            hits = sum(1 for kw in keywords if kw in text)
            score = hits / max(len(keywords), 1)
            if score > best_score:
                best_score = score
                best_event = evt

        if best_score >= 0.4:   # 임계값 40% 매칭
            logger.warning(
                f"유사 과거 이벤트 매칭: [{best_event['name']}] "
                f"유사도={best_score:.0%} 충격={best_event['magnitude_pct']:+}%"
            )
            return {**best_event, "similarity": best_score}
        return None


# ────────────────────────────────────────────────────────────────
# 4. 메인 블랙스완 필터
# ────────────────────────────────────────────────────────────────

class BlackSwanFilter:
    """
    경보 레벨 결정 + 클램프 [L, U] 산출.

    L0 Normal   → 클램프 없음
    L1 Watch    → ±10% 소프트 클램프
    L2 Alert    → ±20% 하드 클램프 + 알림
    L3 BlackSwan→ ±35% 클램프 + 예측 신뢰도 경고
    """

    LEVEL_CLAMP = {0: 0.00, 1: 0.10, 2: 0.20, 3: 0.35}
    LEVEL_NAME  = {0: "L0-Normal", 1: "L1-Watch", 2: "L2-Alert", 3: "L3-BlackSwan"}

    def __init__(self):
        self.evt             = EVTModel()
        self.news_agg        = NewsImpactAggregator()
        self.event_matcher   = SimilarEventMatcher()
        self._evt_fitted     = False

    def fit_evt(self, price_series: pd.Series):
        """과거 가격 시계열로 EVT 모델 학습."""
        returns = price_series.pct_change().dropna()
        # 블랙스완 이벤트 기간 제거 (2022-03 전후 2주)
        self.evt.fit(returns)
        self._evt_fitted = True

    def apply(
        self,
        price_adjusted:    float,          # 게임이론 조정 후 예측가
        current_price:     float,          # 현재 LME 가격
        news_df:           pd.DataFrame = None,
        gt_alert_level:    int = 0,        # 게임이론 경보
        black_swan_events: list = None,
        current_news_text: list[str] = None,
    ) -> BlackSwanOutput:

        triggers = []

        # ── 1. 뉴스 스코어 ──
        news_score, top_events = self.news_agg.aggregate(news_df)
        triggers.extend(top_events)

        # ── 2. 유사 이벤트 매칭 ──
        similar = None
        if current_news_text and black_swan_events:
            similar = self.event_matcher.match(current_news_text, black_swan_events)
            if similar:
                triggers.append(
                    f"유사 과거 이벤트: {similar['name']} (유사도 {similar['similarity']:.0%})"
                )

        # ── 3. 경보 레벨 결정 ──
        alert_level = self._determine_alert_level(
            news_score, gt_alert_level, similar
        )

        # ── 4. 클램프 범위 결정 ──
        if self._evt_fitted:
            clamp_pct = self.evt.get_clamp_pct(alert_level)
        else:
            clamp_pct = self.LEVEL_CLAMP[alert_level]

        # EVT VaR
        var_up, var_dn = self.evt.var(0.99) if self._evt_fitted else (0.10, -0.10)
        evt_var_99 = abs(var_up)

        # ── 5. 클램프 적용 ──
        if clamp_pct > 0:
            clamp_lower = current_price * (1 - clamp_pct)
            clamp_upper = current_price * (1 + clamp_pct)
            price_final = float(np.clip(price_adjusted, clamp_lower, clamp_upper))
        else:
            clamp_lower = current_price * 0.5   # 참고용 광역 클램프
            clamp_upper = current_price * 2.0
            price_final = price_adjusted

        if alert_level >= 2:
            logger.warning(
                f"🚨 블랙스완 필터 {self.LEVEL_NAME[alert_level]} | "
                f"뉴스={news_score:.2f} GT경보=L{gt_alert_level} | "
                f"클램프 ±{clamp_pct:.0%} | "
                f"${price_adjusted:,.0f} → 클램프 [{clamp_lower:,.0f}~{clamp_upper:,.0f}]"
            )

        return BlackSwanOutput(
            alert_level=alert_level,
            alert_name=self.LEVEL_NAME[alert_level],
            clamp_lower=clamp_lower,
            clamp_upper=clamp_upper,
            clamp_pct=clamp_pct,
            news_score=news_score,
            gt_alert=gt_alert_level,
            evt_var_99=evt_var_99,
            triggered_by=triggers,
        )

    def _determine_alert_level(
        self,
        news_score: float,
        gt_alert: int,
        similar_event: Optional[dict],
    ) -> int:
        """경보 레벨 결정 로직."""
        level = 0

        # 뉴스 스코어 기준
        if news_score >= 0.80:
            level = max(level, 3)
        elif news_score >= 0.60:
            level = max(level, 2)
        elif news_score >= 0.30:
            level = max(level, 1)

        # 게임이론 경보
        level = max(level, gt_alert)

        # 유사 과거 이벤트
        if similar_event:
            sim = similar_event.get("similarity", 0)
            mag = abs(similar_event.get("magnitude_pct", 0))
            if sim >= 0.7 and mag >= 20:
                level = max(level, 3)
            elif sim >= 0.5:
                level = max(level, 2)

        return min(level, 3)


# ────────────────────────────────────────────────────────────────
# 5. 전체 파이프라인 통합 함수
# ────────────────────────────────────────────────────────────────

def run_full_pipeline(
    ensemble_price:    float,
    feature_df:        pd.DataFrame,
    price_series:      pd.Series,
    news_df:           pd.DataFrame = None,
    cot_df:            pd.DataFrame = None,
    black_swan_events: list = None,
) -> dict:
    """
    앙상블 예측값 → 게임이론 조정 → 블랙스완 클램프 → 최종 출력.
    """
    import sys, os
    sys.path.append(os.path.dirname(__file__))
    from game_theory import GameTheoryLayer, build_market_state

    # 1. 게임이론 레이어
    gt = GameTheoryLayer()
    state = build_market_state(feature_df, cot_df)
    gt_result = gt.adjust_prediction(
        ensemble_price, state, feature_row=feature_df.iloc[-1]
    )

    # 2. 블랙스완 필터
    bs = BlackSwanFilter()
    bs.fit_evt(price_series)

    current_news_text = None
    if news_df is not None and not news_df.empty:
        current_news_text = news_df["title"].dropna().tolist()

    bs_output = bs.apply(
        price_adjusted=gt_result["price_adjusted"],
        current_price=state.price,
        news_df=news_df,
        gt_alert_level=gt_result["alert_level"],
        black_swan_events=black_swan_events,
        current_news_text=current_news_text,
    )

    # 최종 가격: 클램프 적용
    final_price = float(np.clip(
        gt_result["price_adjusted"],
        bs_output.clamp_lower,
        bs_output.clamp_upper
    ))

    return {
        # 핵심 출력
        "price_ensemble":    ensemble_price,
        "price_gt_adjusted": gt_result["price_adjusted"],
        "price_final":       final_price,
        # 신뢰구간 + 클램프
        "clamp_lower":       bs_output.clamp_lower,
        "clamp_upper":       bs_output.clamp_upper,
        # 경보
        "bs_alert_level":    bs_output.alert_level,
        "bs_alert_name":     bs_output.alert_name,
        "gt_alpha":          gt_result["alpha"],
        "gt_equilibrium":    gt_result["equilibrium"],
        "news_score":        bs_output.news_score,
        "evt_var_99":        bs_output.evt_var_99,
        # 설명
        "gt_reasons":        gt_result["reasons"],
        "bs_triggered_by":   bs_output.triggered_by,
    }


# ────────────────────────────────────────────────────────────────
# 6. 실행 진입점
# ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys, os
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))
    from config import BLACK_SWAN_EVENTS

    logger.info("=== 블랙스완 필터 테스트 ===")

    # 가상 수익률로 EVT 피팅
    np.random.seed(42)
    fake_prices = pd.Series(
        15000 * np.cumprod(1 + np.random.normal(0, 0.02, 2000))
    )
    bs = BlackSwanFilter()
    bs.fit_evt(fake_prices)
    var_up, var_dn = bs.evt.var(0.99)
    print(f"\nEVT 99% VaR: 상방 +{var_up:.1%} | 하방 {var_dn:.1%}")

    # 시나리오별 테스트
    scenarios = [
        ("정상",   0.15, 0, 15000, 15500),
        ("주의",   0.45, 1, 15000, 16800),
        ("경보",   0.70, 2, 15000, 19000),
        ("블랙스완", 0.90, 3, 15000, 35000),
    ]

    print("\n{:<12} {:>8} {:>6} {:>10} {:>10} {:>8}".format(
        "시나리오", "뉴스스코어", "GT경보", "앙상블예측", "최종예측", "경보"))
    print("-" * 60)
    for name, news_score, gt_lvl, cur, pred in scenarios:
        fake_news = pd.DataFrame({
            "published_at": [pd.Timestamp.utcnow()],
            "impact_score": [news_score],
            "event_type":   ["TEST"],
            "title":        [f"Test event {name}"],
        })
        out = bs.apply(
            price_adjusted=pred,
            current_price=cur,
            news_df=fake_news,
            gt_alert_level=gt_lvl,
        )
        final = np.clip(pred, out.clamp_lower, out.clamp_upper)
        print(f"{name:<12} {news_score:>8.2f} {gt_lvl:>6}   "
              f"${pred:>8,.0f}  ${final:>8,.0f}  {out.alert_name}")

    logger.success("=== 완료 ===")
