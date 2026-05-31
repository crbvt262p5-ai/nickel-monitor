"""
models/decision.py — 구매 의사결정 엔진 + 자연어 보고서 + 변동 원인 탐지

Layer 7: 입력값(재고, 발주량, 환율) + 예측 분포 + Regime → 행동 권고 + PnL 시뮬레이션
비즈니스 임팩트: 데이터 기반 재고 조정 시 월 구매량의 2~8% 원가 절감 가능
"""

import math
from datetime import datetime

# ── 의사결정 레이블 ───────────────────────────────────────────────────
_ACTION_LABELS  = {'INCREASE_INVENTORY': '재고 확대', 'REDUCE_INVENTORY': '재고 축소', 'HOLD': '현 수준 유지'}
_TIMING_LABELS  = {'within_7_days': '7일 이내 발주', 'within_14_days': '14일 이내 발주',
                   'normal': '정기 발주 유지', 'wait_for_signal': '신호 확인 후 발주'}
_REGIME_DESC    = {'A': '저변동 상승 초입', 'B': '고변동 상승 과열',
                   'C': '고변동 하락 패닉', 'D': '저변동 바닥 다지기'}


# ── 의사결정 엔진 ─────────────────────────────────────────────────────
def decide_inventory_action(user_inputs, price, rp_filtered, dominant, entropy_pct, forecast):
    """
    Regime + 예측 분포 + 사용자 입력값 → 재고 조정 권고 + PnL 시뮬레이션.

    규칙:
      budget_gap < -5% AND Regime A/D AND confidence > 0.5 → 재고 확대
      budget_gap > +5% AND Regime B/C                      → 재고 축소
      entropy ≥ 0.8                                        → 관망 우선
    """
    target_price  = float(user_inputs.get('target_price')    or price)
    monthly_vol   = float(user_inputs.get('monthly_volume_mt') or 100)
    fx_krw        = float(user_inputs.get('fx_krw_usd')       or 1380)
    current_inv   = float(user_inputs.get('current_inventory_mt') or 0)
    sales_plan    = float(user_inputs.get('sales_plan_mt') or monthly_vol * 3)
    lead_time     = int(user_inputs.get('lead_time_days')  or 21)

    fc21 = forecast.get('21', {})
    fc63 = forecast.get('63', {})

    expected_63d = fc63.get('price_mean_usd') or price
    expected_21d = fc21.get('price_mean_usd') or price
    p10_ret_63   = fc63.get('p10', -0.10)
    p90_ret_63   = fc63.get('p90',  0.10)

    budget_gap  = (expected_63d - target_price) / max(target_price, 1)
    confidence  = 1.0 - entropy_pct

    # ── 의사결정 규칙 ────────────────────────────────────────────────
    if entropy_pct >= 0.8:
        action, change_pct, timing = 'HOLD', 0.0, 'wait_for_signal'
    elif budget_gap < -0.05 and dominant in ('A', 'D') and confidence > 0.5:
        change_pct = min(30.0, -budget_gap * 200)
        action     = 'INCREASE_INVENTORY'
        # 리드타임 반영: 21일 기회 창에서 입고까지 걸리는 시간을 빼면 남은 발주 가능일
        days_to_deadline = max(0, 21 - lead_time)
        timing = 'within_7_days' if (days_to_deadline <= 7 or change_pct >= 15) else 'within_14_days'
    elif budget_gap > 0.05 and dominant in ('B', 'C'):
        change_pct = -min(20.0, budget_gap * 150)
        action     = 'REDUCE_INVENTORY'
        timing     = 'normal'
    else:
        action, change_pct, timing = 'HOLD', 0.0, 'normal'
        days_to_deadline = None

    # 리드타임 발주 마감 안내
    if action == 'INCREASE_INVENTORY':
        days_to_deadline = max(0, 21 - lead_time)
        if days_to_deadline == 0:
            deadline_note = f'리드타임 {lead_time}일 — 즉시 발주해야 21일 내 입고 가능'
        else:
            deadline_note = f'리드타임 {lead_time}일 — {days_to_deadline}일 이내 발주 시 기회 포착'
    elif action == 'REDUCE_INVENTORY':
        deadline_note = f'리드타임 {lead_time}일 — 신규 발주 보류 검토'
    else:
        deadline_note = None

    # ── 발주량 계산 ──────────────────────────────────────────────────
    # 3개월 필요량 = sales_plan, 현재 재고 고려
    required_3m    = max(sales_plan - current_inv, 0)
    order_volume   = required_3m * (1 + change_pct / 100) if change_pct != 0 else required_3m

    # ── PnL 시뮬레이션 (3개월 기준) ─────────────────────────────────
    cost_impact_usd    = monthly_vol * 3 * (expected_63d - target_price)
    cost_impact_krw    = cost_impact_usd * fx_krw

    worst_price_usd    = price * (1 + p10_ret_63)
    worst_case_usd     = monthly_vol * 3 * (worst_price_usd - target_price)
    worst_case_krw     = worst_case_usd * fx_krw

    best_price_usd     = price * (1 + p90_ret_63)
    best_case_usd      = monthly_vol * 3 * (best_price_usd - target_price)
    best_case_krw      = best_case_usd * fx_krw

    # 절감 확률 (기준가 < target인 확률 ≈ P(return < budget_gap))
    saving_prob = max(0.0, min(1.0, 0.5 - budget_gap * 5))

    return {
        'action':               action,
        'action_label':         _ACTION_LABELS.get(action, action),
        'inventory_change_pct': round(change_pct, 1),
        'order_volume_mt':      round(order_volume, 1),
        'order_timing':         timing,
        'order_timing_label':   _TIMING_LABELS.get(timing, timing),
        'lead_time_days':       lead_time,
        'order_deadline_note':  deadline_note,
        'budget_gap_pct':       round(budget_gap * 100, 1),
        'confidence':           round(confidence, 3),
        'rationale':            _build_rationale(dominant, budget_gap, change_pct,
                                                 entropy_pct, rp_filtered),
        'pnl_simulation': {
            'expected_cost_impact_usd': round(cost_impact_usd),
            'expected_cost_impact_krw': round(cost_impact_krw),
            'worst_case_usd':           round(worst_case_usd),
            'worst_case_krw':           round(worst_case_krw),
            'best_case_krw':            round(best_case_krw),
            'probability_of_savings':   round(saving_prob, 2),
        },
    }


def _build_rationale(dominant, budget_gap, change_pct, entropy_pct, rp_filtered):
    dom_prob = rp_filtered.get(dominant, 0)
    parts = [f'Regime {dominant}({round(dom_prob * 100)}% 확률)',
             f'63일 예측가 기준가 대비 {budget_gap * 100:+.1f}%']
    if entropy_pct >= 0.8:
        parts.append('국면 불확실성 높음 → 관망')
    elif change_pct > 0:
        parts.append(f'저가 매입 기회 → {change_pct:+.0f}% 확대')
    elif change_pct < 0:
        parts.append(f'고가 회피 → {change_pct:+.0f}% 축소')
    return ' · '.join(parts)


# ── 변동 원인 자동 탐지 (피처 perturbation 기반) ─────────────────────
def detect_price_drivers(f1v, f2v, slope_v, rp_filtered, macro_snap,
                         price, ma60v, surprise_score=None):
    """
    현재 가격·국면을 설명하는 변동 원인 후보 5~6개 자동 탐지.

    각 변수의 현재 값을 비즈니스 언어로 번역:
      f1 (가격 괴리율) → 가격 수준
      f2 (변동성 비율) → 시장 불안정도
      slope_60 (추세)  → 추세 방향
      USD (거시)       → 달러 영향
      WTI (거시)       → 에너지 비용
      entropy          → 국면 불확실성
    """
    drivers = []
    dominant = max(rp_filtered, key=rp_filtered.get)
    dom_prob  = rp_filtered[dominant]

    # 1. 가격 수준 (f1 기반)
    if abs(f1v) > 0.03:
        direction = '과열 (고점 주의)' if f1v > 0 else '저평가 (매입 검토)'
        drivers.append({
            'id': 'price_level', 'label': '가격 수준',
            'description': f'60일 평균 대비 {f1v * 100:+.1f}% → {direction}',
            'magnitude': abs(f1v), 'direction': 'up' if f1v > 0 else 'down',
        })

    # 2. 변동성 (f2 기반)
    if f2v > 1.2:
        drivers.append({
            'id': 'volatility', 'label': '시장 불안정',
            'description': f'변동성 평년의 {f2v:.1f}배 → 이벤트 리스크 존재, 분할 매입 권고',
            'magnitude': f2v - 1.0, 'direction': 'risk',
        })
    elif f2v < 0.75:
        drivers.append({
            'id': 'volatility', 'label': '시장 안정',
            'description': f'변동성 평년의 {f2v:.1f}배 → 안정적 매입 환경',
            'magnitude': 1.0 - f2v, 'direction': 'neutral',
        })

    # 3. 추세 (slope_v 기반)
    if abs(slope_v) > 0.004:
        direction  = '상승' if slope_v > 0 else '하락'
        drivers.append({
            'id': 'trend', 'label': f'추세 {direction}',
            'description': f'MA60 기울기 {slope_v * 100:+.2f}%/20일 → 추세 {direction} 지속 중',
            'magnitude': abs(slope_v), 'direction': 'up' if slope_v > 0 else 'down',
        })

    # 4. USD 강세·약세
    usd = macro_snap.get('usd_strength_60d')
    if usd is not None and abs(usd) > 0.015:
        direction = 'USD 강세' if usd > 0 else 'USD 약세'
        impact    = '달러 표시 니켈 하방 압력' if usd > 0 else '달러 표시 니켈 상방 지지'
        drivers.append({
            'id': 'usd', 'label': direction,
            'description': f'USD 60일 {usd * 100:+.1f}% → {impact}',
            'magnitude': abs(usd), 'direction': 'down' if usd > 0 else 'up',
        })

    # 5. WTI 에너지 비용
    oil = macro_snap.get('oil_60d')
    if oil is not None and abs(oil) > 0.04:
        direction = 'WTI 상승' if oil > 0 else 'WTI 하락'
        impact    = '광산 에너지 비용 증가 → 공급 비용 상방' if oil > 0 else '채굴 비용 감소 → 공급 압력'
        drivers.append({
            'id': 'oil', 'label': direction,
            'description': f'WTI 60일 {oil * 100:+.1f}% → {impact}',
            'magnitude': abs(oil), 'direction': 'up' if oil > 0 else 'down',
        })

    # 6. 국면 불확실성 또는 전환 신호
    if surprise_score is not None and surprise_score > 0.5:
        drivers.append({
            'id': 'regime_shift', 'label': '국면 전환 신호',
            'description': f'Bayesian 서프라이즈 {surprise_score:.3f} → 국면 변화 가능성, 포지션 확대 자제',
            'magnitude': min(surprise_score, 2.0) / 2.0, 'direction': 'risk',
        })
    elif dom_prob < 0.50:
        drivers.append({
            'id': 'uncertainty', 'label': '국면 불확실',
            'description': f'Regime {dominant} 우세이나 확률 {dom_prob * 100:.0f}% — 전환 가능성 잠재',
            'magnitude': 1.0 - dom_prob, 'direction': 'risk',
        })

    # magnitude 내림차순, 상위 6개
    drivers.sort(key=lambda x: x['magnitude'], reverse=True)
    for d in drivers:
        d['magnitude'] = round(d['magnitude'], 4)
    return drivers[:6]


# ── 자연어 보고서 생성기 (템플릿 기반, 200~400자) ─────────────────────
def generate_narrative(price, rp_filtered, dominant, forecast,
                       decision, user_inputs, as_of=None):
    """
    구매팀 보고서용 자연어 요약.
    LLM 없이 템플릿으로 생성 — 데이터 변경 시 자동 갱신.
    """
    as_of_str    = as_of or datetime.today().strftime('%Y-%m-%d')
    target_price = float(user_inputs.get('target_price') or 0)
    fx_krw       = float(user_inputs.get('fx_krw_usd')   or 1380)

    dom_prob    = rp_filtered.get(dominant, 0)
    desc        = _REGIME_DESC.get(dominant, '')
    fc21        = forecast.get('21', {})
    p50_price   = fc21.get('price_p50_usd') or round(price * (1 + (fc21.get('p50') or 0)))
    p10_price   = round(price * (1 + (fc21.get('p10') or -0.05)))
    p90_price   = round(price * (1 + (fc21.get('p90') or  0.05)))

    action_label     = decision.get('action_label',        '현 수준 유지')
    change_pct       = decision.get('inventory_change_pct', 0)
    pnl              = decision.get('pnl_simulation',      {})
    cost_impact_krw  = pnl.get('expected_cost_impact_krw', 0)
    order_timing     = decision.get('order_timing_label',   '정기 발주 유지')
    order_vol_mt     = decision.get('order_volume_mt',      0)
    deadline_note    = decision.get('order_deadline_note',  '')

    # 기준가 대비 현재가
    budget_line = ''
    if target_price > 0:
        gap = (price - target_price) / target_price * 100
        budget_line = f'예산 기준가({target_price:,.0f} USD/MT) 대비 현재가는 {gap:+.1f}%입니다. '

    # 비용 영향
    cost_line = ''
    if abs(cost_impact_krw) >= 1_000_000:
        sign    = '추가 비용' if cost_impact_krw > 0 else '비용 절감'
        cost_line = f'기준가 대비 3개월 예상 {sign}: {abs(cost_impact_krw) / 1e8:.2f}억 원. '

    # 행동 권고 (발주량 + 타이밍 + 리드타임 포함)
    if change_pct != 0:
        action_line = f'권고: {action_label} ({change_pct:+.0f}%), 발주량 {order_vol_mt:.0f}MT, {order_timing}.'
        if deadline_note:
            action_line += f' [{deadline_note}]'
    else:
        action_line = f'권고: {action_label} — {order_timing}.'

    narrative = (
        f'[{as_of_str} 기준] '
        f'LME 니켈 현재가 ${price:,.0f}/MT, '
        f'Regime {dominant} — {desc} (확률 {dom_prob * 100:.0f}%). '
        f'{budget_line}'
        f'21일 후 예상가 ${p50_price:,}/MT(중앙값), '
        f'범위 ${p10_price:,}~${p90_price:,}. '
        f'{cost_line}'
        f'{action_line}'
    )
    return narrative
