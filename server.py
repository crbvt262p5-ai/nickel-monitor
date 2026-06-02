"""
server.py — LME Nickel Monitor v2.0
Phase 1: Hamilton Filter HMM + Regime Expert 예측 + Bayesian Surprise
         (기존 sigmoid 분류 유지, probs_independent로 비교 제공)
실행: python3 server.py  |  접속: http://localhost:5001
"""

import os, json, math, bisect
import threading
from datetime import datetime, timedelta

import numpy as np
import requests as req_lib
from flask import Flask, jsonify, send_from_directory, request

from models.hmm      import FactoredHMM
from models.decision import decide_inventory_action, detect_price_drivers, generate_narrative

try:
    from models.experts import run_experts, build_regime_log_returns
    from models.signals import compute_shift_signal, compute_kl_divergence, rolling_surprise_series
    from models.macro   import fetch_macro, macro_snapshot
    _HAS_EXPERTS = True
except Exception:
    _HAS_EXPERTS = False
    def run_experts(*a, **kw):          return {}
    def build_regime_log_returns(*a, **kw): return {}
    def compute_shift_signal(*a, **kw): return 0.0
    def compute_kl_divergence(*a, **kw):return 0.0
    def rolling_surprise_series(*a, **kw): return []
    def fetch_macro(*a, **kw):          return {}
    def macro_snapshot(*a, **kw):       return {}

app = Flask(__name__, static_folder='.')
app.config['JSON_AS_ASCII'] = False

FRED_KEY         = os.getenv('FRED_API_KEY', '3e8fec0350438db49596994ee97165e3')
PRICE_CACHE_PATH = os.path.join(os.path.dirname(__file__), 'cache', 'fred_price.json')
CACHE_TTL_H      = 48

REGIME_DESC = {
    'A': ('저변동 + 상승 추세', '매수 검토 구간'),
    'B': ('고변동 + 상승 추세', '과열 — 보수적 접근'),
    'C': ('고변동 + 하락 추세', '패닉 — 관망 권고'),
    'D': ('저변동 + 하락 추세', '바닥 다지기 — 매수 검토'),
}

# ── 시나리오 정의 ─────────────────────────────────────────────────
# shock: f1(60일 괴리율), f2(변동성 비율), slope(MA60 기울기) 변화량
SCENARIOS = [
    {'id': 'supply_shock',
     'name': '공급 차질',
     'desc': '인도네시아 수출 규제 강화 · 광산 파업',
     'shock': {'f1': +0.12, 'f2': +0.30}},
    {'id': 'demand_drop',
     'name': '중국 수요 둔화',
     'desc': '전기차 보조금 축소 · 경기 침체',
     'shock': {'f1': -0.10, 'slope': -0.008}},
    {'id': 'dollar_surge',
     'name': '달러 강세',
     'desc': 'Fed 금리 인상 · 신흥국 자금 이탈',
     'shock': {'f1': -0.05, 'f2': +0.25}},
    {'id': 'inventory_drop',
     'name': 'LME 재고 급감',
     'desc': 'LME 창고 재고 임계치 이하 하락',
     'shock': {'f1': +0.08, 'f2': +0.40}},
    {'id': 'stabilize',
     'name': '시장 안정화',
     'desc': '수급 균형 회복 · 변동성 정상화',
     'shock': {'f2': -0.30, 'slope': +0.005}},
]

# ── 시나리오 V2: /api/simulate용 (강도 슬라이더 + regime_bias) ─────
# intensity 0~1 로 shock 스케일링, regime_bias로 HMM 확률 직접 조정
SCENARIOS_V2 = {
    'indonesia_mine_closure': {
        'label': '인도네시아 광산 폐쇄',
        'desc':  '니켈 공급 급감 → 가격 상방 압력',
        'shocks':       {'f1': +0.30, 'f2': +0.50},
        'regime_bias':  {'A': 0.0, 'B': +0.30, 'C': +0.20, 'D': -0.50},
    },
    'china_demand_drop': {
        'label': '중국 수요 둔화',
        'desc':  '전기차·스테인레스강 수요 감소 → 가격 하방 압력',
        'shocks':       {'f1': -0.10, 'slope': -0.008},
        'regime_bias':  {'A': -0.30, 'B': -0.10, 'C': +0.20, 'D': +0.20},
    },
    'usd_surge': {
        'label': '달러 강세',
        'desc':  'Fed 금리인상 → 달러 표시 니켈 하방 압력',
        'shocks':       {'f1': -0.05, 'f2': +0.25},
        'regime_bias':  {'A': -0.20, 'B': 0.0, 'C': +0.10, 'D': +0.10},
    },
    'lme_inventory_drop': {
        'label': 'LME 재고 급감',
        'desc':  'LME 창고 재고 임계치 이하 하락 → 즉각 가격 상승',
        'shocks':       {'f1': +0.08, 'f2': +0.40},
        'regime_bias':  {'A': 0.0, 'B': +0.40, 'C': 0.0, 'D': -0.40},
    },
    'short_covering': {
        'label': '숏 커버링',
        'desc':  '급격한 매수세 → 단기 가격 급등 후 되돌림',
        'shocks':       {'f1': +0.15, 'f2': +0.60},
        'regime_bias':  {'A': +0.20, 'B': +0.50, 'C': -0.30, 'D': -0.40},
    },
    'stabilize': {
        'label': '시장 안정화',
        'desc':  '수급 균형 회복 · 변동성 정상화',
        'shocks':       {'f2': -0.30, 'slope': +0.005},
        'regime_bias':  {'A': +0.30, 'B': -0.20, 'C': -0.30, 'D': +0.20},
    },
}

# ── 수학 유틸 ─────────────────────────────────────────────────────
def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, x))))

def _std(vals):
    n = len(vals)
    if n < 2:
        return 1.0
    m = sum(vals) / n
    return math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1))

# ── FRED 가격 데이터 (디스크 캐시 + requests) ─────────────────────
def _price_cache_valid():
    if not os.path.exists(PRICE_CACHE_PATH):
        return False
    import time
    return (time.time() - os.path.getmtime(PRICE_CACHE_PATH)) / 3600 < CACHE_TTL_H


def _fetch_yfinance_daily(fred_monthly: list) -> list:
    """
    NKD=F (CME 니켈) 일별 데이터를 FRED 앵커 기준으로 변환.
    NKD=F ÷ 4 ≈ LME USD/MT (실증 스케일 팩터).
    FRED 마지막 월 이후 기간만 덧붙임.
    """
    try:
        import yfinance as yf
        last_fred_date = datetime.strptime(fred_monthly[-1]['date'], '%Y-%m-%d')
        last_fred_price = fred_monthly[-1]['price']

        tk   = yf.Ticker('NKD=F')
        hist = tk.history(period='6mo')
        if hist.empty:
            return []

        # FRED 마지막 날짜와 가장 가까운 NKD=F 가격 → 앵커 비율 계산
        hist.index = hist.index.tz_localize(None)
        anchor_rows = hist[hist.index <= last_fred_date]
        if anchor_rows.empty:
            anchor_rows = hist.head(1)
        anchor_nkd = anchor_rows['Close'].iloc[-1]
        scale = last_fred_price / (anchor_nkd / 4)  # 보정 비율

        # FRED 이후 일별 데이터 생성
        new_rows = hist[hist.index > last_fred_date]
        result = []
        for dt, row in new_rows.iterrows():
            if dt.weekday() < 5:  # 평일만
                lme_equiv = (row['Close'] / 4) * scale
                result.append({
                    'date':   dt.strftime('%Y-%m-%d'),
                    'price':  round(lme_equiv, 2),
                    'source': 'NKD=F',
                })
        return result
    except Exception:
        return []


def _cache_has_recent_daily() -> bool:
    """캐시 마지막 레코드가 오늘 기준 3 영업일 이내인지 확인."""
    try:
        with open(PRICE_CACHE_PATH) as f:
            data = json.load(f)
        if not data:
            return False
        last_date = datetime.strptime(data[-1]['date'], '%Y-%m-%d')
        age_days = (datetime.now() - last_date).days
        return age_days <= 3
    except Exception:
        return False


def fetch_fred_nickel():
    os.makedirs(os.path.dirname(PRICE_CACHE_PATH), exist_ok=True)

    # 캐시가 유효하고 최신 일별 데이터 포함 시 바로 반환
    if _price_cache_valid() and _cache_has_recent_daily():
        try:
            with open(PRICE_CACHE_PATH) as f:
                return json.load(f)
        except Exception:
            pass

    url = (
        'https://api.stlouisfed.org/fred/series/observations'
        f'?series_id=PNICKUSDM&api_key={FRED_KEY}&file_type=json&sort_order=asc'
    )
    resp = req_lib.get(url, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    fred_monthly = [
        {'date': o['date'], 'price': float(o['value']), 'source': 'FRED'}
        for o in data['observations'] if o['value'] != '.'
    ]

    # yfinance 일별 데이터 덧붙이기 (FRED 이후 구간)
    daily_ext = _fetch_yfinance_daily(fred_monthly)
    if daily_ext:
        fred_monthly.extend(daily_ext)
        fred_monthly.sort(key=lambda x: x['date'])

    with open(PRICE_CACHE_PATH, 'w') as f:
        json.dump(fred_monthly, f)
    return fred_monthly

# ── 월별 → 평일 선형 보간 ─────────────────────────────────────────
def interpolate_daily(monthly):
    daily = []
    for i in range(len(monthly) - 1):
        d0 = datetime.strptime(monthly[i]['date'],   '%Y-%m-%d')
        d1 = datetime.strptime(monthly[i + 1]['date'], '%Y-%m-%d')
        p0, p1 = monthly[i]['price'], monthly[i + 1]['price']
        days = (d1 - d0).days
        cur = d0
        while cur < d1:
            t = (cur - d0).days / days
            if cur.weekday() < 5:
                daily.append({'date': cur.strftime('%Y-%m-%d'), 'price': p0 + (p1 - p0) * t})
            cur += timedelta(days=1)
    last = monthly[-1]
    d = datetime.strptime(last['date'], '%Y-%m-%d')
    for i in range(45):
        cur = d + timedelta(days=i)
        if cur.weekday() < 5 and cur <= datetime.today():
            daily.append({'date': cur.strftime('%Y-%m-%d'), 'price': last['price']})
    return daily

# ── 롤링 중앙값 (bisect sorted-list, O(n·w)) ──────────────────────
def rolling_median(vals, window):
    n = len(vals)
    result = [None] * n
    buf = []
    for i in range(n):
        v = vals[i]
        if v is None:
            continue
        bisect.insort(buf, v)
        if i >= window:
            old = vals[i - window]
            if old is not None:
                pos = bisect.bisect_left(buf, old)
                if pos < len(buf) and abs(buf[pos] - old) < 1e-12:
                    buf.pop(pos)
        nb = len(buf)
        if nb >= 10:
            result[i] = buf[nb // 2] if nb % 2 else (buf[nb//2-1] + buf[nb//2]) / 2
    return result

# ── 4-Regime 소프트 분류 (내부 함수) ─────────────────────────────
def _compute_regime_probs(f1v, f2v, slope_v, scales):
    """
    Kostolany 4-Regime 소프트 분류.

    trend_score = 0.6·f1 + 0.4·ma_slope_60
    p_uptrend   = σ(trend_score / scale_trend)
    p_highvol   = σ((f2 - 1.0)  / scale_vol)

    A = (1-p_hv)·p_up   [저변동+상승 / 매수 검토]
    B =    p_hv·p_up    [고변동+상승 / 과열]
    C =    p_hv·(1-p_up)[고변동+하락 / 패닉]
    D = (1-p_hv)·(1-p_up)[저변동+하락 / 바닥]
    """
    trend_score = 0.6 * f1v + 0.4 * slope_v
    p_up = sigmoid(trend_score / scales['trend'])
    p_hv = sigmoid((f2v - 1.0)  / scales['vol'])
    return {
        'A': round((1 - p_hv) * p_up,        4),
        'B': round(p_hv       * p_up,        4),
        'C': round(p_hv       * (1 - p_up),  4),
        'D': round((1 - p_hv) * (1 - p_up),  4),
    }

# ── 피처 사전계산 ─────────────────────────────────────────────────
def precompute_features(daily):
    n = len(daily)
    prices = [d['price'] for d in daily]

    log_rets = [0.0]
    for i in range(1, n):
        p = prices[i - 1]
        log_rets.append(math.log(prices[i] / p) if p > 0 else 0.0)

    # MA60, MA250 (누적합)
    cum = [0.0] * (n + 1)
    for i in range(n):
        cum[i + 1] = cum[i] + prices[i]
    ma60  = [None] * n
    ma250 = [None] * n
    for i in range(n):
        if i >= 59:
            ma60[i]  = (cum[i + 1] - cum[i - 59])  / 60
        if i >= 249:
            ma250[i] = (cum[i + 1] - cum[i - 249]) / 250

    # 60일 실현 변동성 (연율화)
    vol60 = [None] * n
    for i in range(60, n):
        rets = log_rets[i - 59:i + 1]
        mu  = sum(rets) / len(rets)
        var = sum((r - mu) ** 2 for r in rets) / max(len(rets) - 1, 1)
        vol60[i] = math.sqrt(var) * math.sqrt(252)

    # 5년(1260 평일) 롤링 중앙값
    vol_median = rolling_median(vol60, 1260)

    # f1 = 60일 괴리율, f2 = 변동성 비율
    f1 = [None] * n
    f2 = [None] * n
    for i in range(n):
        if ma60[i] and ma60[i] > 0:
            f1[i] = (prices[i] - ma60[i]) / ma60[i]
        if vol60[i] and vol_median[i] and vol_median[i] > 0:
            f2[i] = vol60[i] / vol_median[i]

    # MA60 20일 기울기 (정규화): (MA60[t] - MA60[t-20]) / MA60[t-20]
    ma_slope_60 = [None] * n
    for i in range(n):
        if (ma60[i] is not None and i >= 20
                and ma60[i - 20] is not None and ma60[i - 20] > 0):
            ma_slope_60[i] = (ma60[i] - ma60[i - 20]) / ma60[i - 20]

    # 스케일 파라미터 (역사 데이터 표준편차 기반)
    f1_std    = _std([v for v in f1          if v is not None])
    slope_std = _std([v for v in ma_slope_60 if v is not None])
    f2_std    = _std([v for v in f2          if v is not None])
    # trend_score = 0.6·f1 + 0.4·slope → 합성 표준편차
    scale_trend = math.sqrt((0.6 * f1_std) ** 2 + (0.4 * slope_std) ** 2)
    scale_vol   = f2_std * 0.7   # 약간 타이트 → 임계점 근방에서 민감하게 반응
    scales = {
        'trend': max(scale_trend, 0.005),
        'vol':   max(scale_vol,   0.05),
        'f1':    f1_std,
        'slope': slope_std,
        'f2':    f2_std,
    }

    # 전체 기간 Regime 확률 사전계산
    regime_probs = [None] * n
    for i in range(n):
        if f1[i] is not None and f2[i] is not None and ma_slope_60[i] is not None:
            regime_probs[i] = _compute_regime_probs(f1[i], f2[i], ma_slope_60[i], scales)

    # 시나리오 분석용: Regime별 수익률 통계 사전계산
    # 지배 Regime이 뚜렷한(≥0.45) 날만 수집 → 각 Regime의 전형적 수익률 분포
    regime_stats = {}
    for hor in (21, 63):
        bucket = {'A': [], 'B': [], 'C': [], 'D': []}
        for i in range(n - hor):
            rpi = regime_probs[i]
            if rpi is None:
                continue
            dom = max(rpi, key=rpi.get)
            if rpi[dom] >= 0.45:
                bucket[dom].append((prices[i + hor] - prices[i]) / prices[i])
        hor_stats = {}
        for r, rets in bucket.items():
            if len(rets) >= 20:
                rets.sort()
                m = len(rets)
                hor_stats[r] = {
                    'n':   m,
                    'p10': round(rets[max(0, int(0.10 * m))], 4),
                    'p25': round(rets[max(0, int(0.25 * m))], 4),
                    'p50': round(rets[max(0, int(0.50 * m))], 4),
                    'p75': round(rets[max(0, int(0.75 * m))], 4),
                    'p90': round(rets[min(m - 1, int(0.90 * m))], 4),
                }
        regime_stats[str(hor)] = hor_stats

    # 경험적 전이 행렬 — P(regime_t+h | regime_t)
    transition_matrix = {}
    for hor in (21, 63):
        counts = {r: {s: 0 for s in 'ABCD'} for r in 'ABCD'}
        for i in range(n - hor):
            rpi = regime_probs[i]
            rpj = regime_probs[i + hor]
            if rpi is None or rpj is None:
                continue
            dom_i = max(rpi, key=rpi.get)
            dom_j = max(rpj, key=rpj.get)
            if rpi[dom_i] >= 0.45:
                counts[dom_i][dom_j] += 1
        trans = {}
        for r in 'ABCD':
            total = sum(counts[r].values())
            trans[r] = {s: round(counts[r][s] / total, 3) if total > 0 else 0.0
                        for s in 'ABCD'}
            trans[r]['n'] = total
        transition_matrix[str(hor)] = trans

    # 레짐별 평균 지속 기간 (영업일)
    run_buckets = {'A': [], 'B': [], 'C': [], 'D': []}
    cur_r, run_s = None, 0
    for i in range(n):
        rpi = regime_probs[i]
        dom = max(rpi, key=rpi.get) if rpi else None
        clear = dom is not None and rpi[dom] >= 0.45
        if clear:
            if dom != cur_r:
                if cur_r is not None:
                    run_buckets[cur_r].append(i - run_s)
                cur_r, run_s = dom, i
        else:
            if cur_r is not None:
                run_buckets[cur_r].append(i - run_s)
                cur_r = None
    if cur_r is not None:
        run_buckets[cur_r].append(n - run_s)
    regime_avg_duration = {
        r: round(sum(v) / len(v)) if v else None
        for r, v in run_buckets.items()
    }

    return dict(
        ma60=ma60, ma250=ma250, vol60=vol60,
        vol_median=vol_median, f1=f1, f2=f2,
        ma_slope_60=ma_slope_60, regime_probs=regime_probs,
        prices=prices, scales=scales,
        regime_stats=regime_stats,
        transition_matrix=transition_matrix,
        regime_avg_duration=regime_avg_duration,
    )

# ── 캐시 ─────────────────────────────────────────────────────────
_daily    = None
_features = None

# HMM 캐시 (서버 기동 시 또는 24h 후 재학습)
_hmm            = None
_hmm_probs      = None   # list[dict|None], 전체 시계열
_hmm_surprises  = None   # np.array, 전체 시계열
_hmm_reg_returns = None  # Regime별 log_return 버킷
_macro_data     = None   # USD + WTI 거시지표


def get_data():
    global _daily, _features
    if _daily is None:
        _daily    = interpolate_daily(fetch_fred_nickel())
        _features = precompute_features(_daily)
    return _daily, _features


def get_hmm():
    """
    HMM 모델 로드 또는 학습.
    캐시 유효 → 즉시 로드.
    캐시 만료 → EM 재학습 (2~8초, 백그라운드).
    """
    global _hmm, _hmm_probs, _hmm_surprises, _hmm_reg_returns
    if _hmm is not None:
        return _hmm, _hmm_probs, _hmm_surprises, _hmm_reg_returns

    daily, feat = get_data()
    data_end = daily[-1]['date']

    hmm = FactoredHMM()
    if hmm.cache_valid(data_end):
        hmm.load()
    else:
        print('  HMM 학습 중 (최초 기동 또는 데이터 갱신)...')
        hmm.fit(feat['f1'], feat['f2'], n_seeds=3)
        hmm.data_end_date = data_end
        hmm.save()
        print('  HMM 학습 완료')

    probs, surprises = hmm.filter(feat['f1'], feat['f2'])
    reg_returns = build_regime_log_returns(feat['prices'], probs)

    _hmm            = hmm
    _hmm_probs      = probs
    _hmm_surprises  = surprises
    _hmm_reg_returns = reg_returns
    return hmm, probs, surprises, reg_returns


def get_macro():
    global _macro_data
    if _macro_data is None:
        daily, _ = get_data()
        dates = [d['date'] for d in daily]
        _macro_data = fetch_macro(FRED_KEY, target_dates=dates)
    return _macro_data

# ── 상태 분류 (기존 호환) ────────────────────────────────────────
def classify(f1v, f2v, ma60v, ma250v):
    price_state = '비싸다' if f1v > 0.05 else ('싸다' if f1v < -0.05 else '평년')
    vol_state   = '시끄럽다' if f2v > 1.3 else ('잠잠하다' if f2v < 0.7 else '평년')
    if ma60v and ma250v and ma250v > 0:
        r = ma60v / ma250v
        trend = '상승' if r > 1.02 else ('하락' if r < 0.98 else '횡보')
    else:
        trend = '횡보'
    return price_state, vol_state, trend

# ── 헤드라인 ─────────────────────────────────────────────────────
def headline(dominant):
    return {
        'A': '상승 초입 — 선제 매입을 검토할 시점입니다',
        'B': '상승 과열 — 분할 매입 또는 헤지를 검토하세요',
        'C': '하락 패닉 — 최소 재고 수준을 유지하세요',
        'D': '바닥 다지기 — 전략 재고 확대를 검토하세요',
    }.get(dominant, '조달 환경을 점검하세요')

# ── 내러티브 ─────────────────────────────────────────────────────
CONCLUSIONS = {
    ('비싸다', '시끄럽다'): '고가+불안정 구간입니다. 정기 발주 외 추가 매입은 자제하고, 가격 고정(헤지) 비중을 높이세요.',
    ('싸다',   '시끄럽다'): '저가이지만 시장이 불안정합니다. 분할 매입으로 리스크를 분산하세요.',
    ('평년',   '시끄럽다'): '방향성 없이 불안정한 구간입니다. 추가 발주보다 현 재고 수준을 유지하세요.',
    ('비싸다', '잠잠하다'): '고가+안정 구간입니다. 현 재고로 버티고 단가 하락 시 매입하는 전략이 유리합니다.',
    ('싸다',   '잠잠하다'): '저가+안정 — 전략 재고 확대에 가장 적합한 시점입니다. 재고 여력을 확인하세요.',
    ('비싸다', '평년'):     '예산 기준가 대비 고가 구간입니다. 추가 매입 전 단가 수준을 재검토하세요.',
    ('싸다',   '평년'):     '저가 구간입니다. 재고 여력이 있다면 선제 매입을 검토하세요.',
    ('평년',   '잠잠하다'): '안정적인 조달 환경입니다. 정기 발주 계획대로 진행해도 무리가 없습니다.',
    ('평년',   '평년'):     '특이 신호 없음. 기존 조달 계획을 유지하세요.',
}

def narrative(ps, vs, f1v, f2v, match, price=None):
    n_display = int(round(match.get('ess', match['n']))) if match['n'] >= 5 else match['n']
    abs_dev   = abs(f1v) * 100
    price_pos = '높습니다' if f1v > 0.05 else ('낮습니다' if f1v < -0.05 else '비슷합니다')
    vol_w     = '불안정합니다' if f2v > 1.3 else ('안정적입니다' if f2v < 0.7 else '보통 수준입니다')

    line1 = (f'현재 LME 니켈 단가는 최근 60일 평균보다 {abs_dev:.0f}% {price_pos}. '
             f'시장 변동성은 평년 대비 {f2v:.1f}배로 {vol_w}')

    if n_display >= 5:
        p25, p50, p75 = match['p25'], match['p50'], match['p75']
        if price:
            p25p = round(price * (1 + p25))
            p50p = round(price * (1 + p50))
            p75p = round(price * (1 + p75))
            line2 = (f'과거 유사 구간 {n_display}건을 분석하면, '
                     f'21일 후 예상 단가는 ${p50p:,}/MT(중앙값)이며 '
                     f'${p25p:,} ~ ${p75p:,} 범위로 움직일 가능성이 높습니다.')
        else:
            line2 = (f'과거 유사 구간 {n_display}건에서 '
                     f'21일 후 단가 변화율: 중앙값 {p50*100:+.1f}% '
                     f'(범위 {p25*100:+.0f}% ~ {p75*100:+.0f}%).')
        line3 = CONCLUSIONS.get((ps, vs), '기존 조달 계획을 유지하세요.')
    else:
        line2 = (f'과거 유사 구간이 {n_display}건으로 충분하지 않습니다. '
                 f'통계적 예측보다 공급망 현황을 직접 확인하세요.')
        line3 = '데이터 부족 구간입니다. 조달팀 판단과 현장 정보를 우선하세요.'

    return {'line1': line1, 'line2': line2, 'line3': line3}

# ── Regime 엔트로피 ───────────────────────────────────────────────
def compute_regime_entropy(probs):
    """
    H = -Σ p·log2(p),  H_max = log2(4) = 2
    entropy_pct = H / 2  (0~1)
    ≥ 0.8 → 국면 불확실성 높음 경고 (포지션 확대 자제 신호)
    """
    h   = -sum(p * math.log2(p) for p in probs.values() if p > 1e-10)
    pct = h / math.log2(4)
    label = '높음' if pct >= 0.8 else ('보통' if pct >= 0.5 else '낮음')
    return {'value': round(h, 3), 'pct': round(pct, 3),
            'label': label, 'high_uncertainty': pct >= 0.8}

# ── Regime 가중 경험적 매칭 ───────────────────────────────────────
def regime_weighted_distribution(features, ref_idx, horizon=21):
    """
    가우시안 커널 + Regime 코사인 유사도 가중 매칭.

    w_i = K_f1(Δf1, h=0.03) × K_f2(Δf2, h=0.20) × Σ_r(p_r_today · p_r_i)

    ESS = 1 / Σ w²  (정규화 후 유효 표본수)
    ESS ≥ 200 → 충분, ≥ 30 → 보통, < 30 → 낮음

    구매 관점: ESS < 30이면 예측을 단독 근거로 사용 금지
    horizon: 21(단기) 또는 63(중기 ~3개월)
    """
    f1     = features['f1']
    f2     = features['f2']
    rp     = features['regime_probs']
    prices = features['prices']
    n      = len(prices)
    f1d, f2d, rpd = f1[ref_idx], f2[ref_idx], rp[ref_idx]

    if f1d is None or f2d is None or rpd is None:
        return {'n': 0}

    def gauss(x, h):
        return math.exp(-0.5 * (x / h) ** 2)

    pairs = []
    for i in range(n - horizon):
        if abs(i - ref_idx) <= 90:
            continue
        if f1[i] is None or f2[i] is None or rp[i] is None:
            continue
        w = (gauss(f1[i] - f1d, 0.03)
             * gauss(f2[i] - f2d, 0.20)
             * sum(rpd[r] * rp[i][r] for r in 'ABCD'))
        if w > 1e-8:
            pairs.append(((prices[i + horizon] - prices[i]) / prices[i], w))

    nm = len(pairs)
    if nm < 5:
        return {'n': nm}

    total_w = sum(w for _, w in pairs)
    pairs   = [(r, w / total_w) for r, w in pairs]
    ess     = 1.0 / sum(w ** 2 for _, w in pairs)

    pairs.sort(key=lambda x: x[0])
    rets, ws = [r for r, _ in pairs], [w for _, w in pairs]
    cum, running = [], 0.0
    for w in ws:
        running += w
        cum.append(running)

    def wq(p):
        target = p / 100.0
        for j, c in enumerate(cum):
            if c >= target:
                return round(rets[j], 4)
        return round(rets[-1], 4)

    reliability = '충분' if ess >= 200 else ('보통' if ess >= 30 else '낮음')
    return {'n': nm, 'ess': round(ess, 1),
            'p10': wq(10), 'p25': wq(25), 'p50': wq(50),
            'p75': wq(75), 'p90': wq(90),
            'reliability': reliability}

# ── 시나리오 분석 ─────────────────────────────────────────────────
def run_scenario(f1v, f2v, slope_v, scales, shock, current_probs, regime_stats, horizon=21):
    """
    feature vector에 shock 적용 → 새 Regime 확률 계산 → 국면 전환 감지.

    KL(current || shocked) = Σ p_c · log(p_c / p_s)  → 전환 강도 (0이면 변화 없음)

    P50 근사: Regime별 사전계산 통계를 확률 가중 평균으로 결합.
    구매 관점: Regime A/D 전환 → 매수 검토, B/C 전환 → 보수적 대응
    """
    f1s = f1v + shock.get('f1', 0)
    f2s = max(f2v + shock.get('f2', 0), 0.05)  # vol_ratio 음수 방지
    ss  = slope_v + shock.get('slope', 0)

    probs_s = _compute_regime_probs(f1s, f2s, ss, scales)
    dom_c   = max(current_probs, key=current_probs.get)
    dom_s   = max(probs_s,       key=probs_s.get)

    # KL divergence (전환 강도)
    kl = sum(current_probs[r] * math.log(current_probs[r] / max(probs_s[r], 1e-10))
             for r in 'ABCD' if current_probs[r] > 1e-10)

    # Regime 가중 P50 (O(1) 근사)
    stats = regime_stats.get(str(horizon), {})
    def weighted_p50(probs):
        tw, tv = 0.0, 0.0
        for r in 'ABCD':
            if r in stats:
                tw += probs[r]
                tv += probs[r] * stats[r]['p50']
        return tv / tw if tw > 0 else None

    p50_c = weighted_p50(current_probs)
    p50_s = weighted_p50(probs_s)

    # 충격 설명 문자열
    parts = []
    if 'f1' in shock:
        parts.append(f'가격 {shock["f1"]*100:+.0f}%')
    if 'f2' in shock:
        parts.append(f'변동성 {shock["f2"]:+.1f}×')
    if 'slope' in shock:
        parts.append('추세 ' + ('상향' if shock['slope'] > 0 else '하향'))

    return {
        'regime_shocked':   probs_s,
        'dominant_current': dom_c,
        'dominant_shocked': dom_s,
        'regime_changed':   dom_s != dom_c,
        'kl':               round(kl, 3),
        'kl_strength':      ('강' if kl > 0.8 else '중' if kl > 0.3 else '약'),
        'p50_current':      round(p50_c, 4) if p50_c is not None else None,
        'p50_shocked':      round(p50_s, 4) if p50_s is not None else None,
        'p50_delta':        round(p50_s - p50_c, 4) if (p50_s is not None and p50_c is not None) else None,
        'shock_desc':       ' · '.join(parts),
    }

# ── XAI: 변수 기여도 (수치 미분) ─────────────────────────────────
def regime_attribution(f1v, f2v, slope_v, probs, scales):
    """
    각 변수를 1σ 섭동 → 지배 Regime 확률 변화량 측정.

    contrib_x = |P_dom(x + σ_x) - P_dom(x)|
    기여도(%) = contrib_x / Σ contrib  → 정규화

    XAI 관점: '어떤 변수가 왜 이 국면을 만들었는가'를 경영진에 설명 가능
    """
    dominant = max(probs, key=probs.get)
    base_p   = probs[dominant]

    p_f1    = _compute_regime_probs(f1v + scales['f1'], f2v, slope_v, scales)
    p_f2    = _compute_regime_probs(f1v, f2v + scales['f2'], slope_v, scales)
    p_slope = _compute_regime_probs(f1v, f2v, slope_v + scales['slope'], scales)

    deltas = {
        'f1':    abs(p_f1[dominant]    - base_p),
        'f2':    abs(p_f2[dominant]    - base_p),
        'slope': abs(p_slope[dominant] - base_p),
    }
    total = sum(deltas.values()) or 1.0

    meta = {
        'f1':    ('60일 평균 대비 가격', f'{f1v * 100:+.1f}%'),
        'f2':    ('변동성 비율',          f'{f2v:.2f}×'),
        'slope': ('MA60 추세 기울기',     f'{slope_v * 100:+.2f}%'),
    }
    return sorted(
        [{'variable': meta[k][0], 'value': meta[k][1],
          'contribution': round(deltas[k] / total, 3)} for k in deltas],
        key=lambda x: x['contribution'], reverse=True,
    )[:2]

# ── Regime 설명 생성 ──────────────────────────────────────────────
def build_regime_explanation(dominant, probs, entropy_info, drivers):
    desc, strategy = REGIME_DESC[dominant]
    pct     = round(probs[dominant] * 100)
    summary = f'Regime {dominant} — {desc} (확률 {pct}%)'

    if drivers:
        nar = f'{drivers[0]["variable"]}({drivers[0]["value"]})이 현재 국면의 핵심 변수입니다.'
        if len(drivers) > 1:
            nar += f' {drivers[1]["variable"]}({drivers[1]["value"]}) 또한 유의미합니다.'
    else:
        nar = '국면 판단에 충분한 데이터가 없습니다.'
    if entropy_info['high_uncertainty']:
        nar += ' 단, 국면 불확실성이 높아 관망을 권고합니다.'

    return {'summary': summary, 'strategy': strategy,
            'drivers': drivers, 'narrative': nar}

# ── 구매 의사결정 권고 ────────────────────────────────────────────
def procurement_action(dominant, entropy_high, match_21, match_63):
    """
    Regime + 엔트로피 → 구매팀 행동 권고.
    엔트로피 ≥ 0.8 → 신중 관망 우선.
    p50 방향이 Regime 신호와 반대이면 단서 추가.

    구매 관점:
    A(상승 초입) → 선제 매입  |  B(과열) → 분할/헤지
    C(패닉)     → 최소 재고  |  D(바닥) → 재고 확대
    """
    if entropy_high:
        return {
            'action': '신중 관망',
            'detail': '시장 국면이 불분명합니다. 정기 발주 외 추가 매입은 보류하고, 신호가 뚜렷해질 때까지 기다리세요.',
            'strength': 'neutral', 'icon': '⚖',
        }

    base = {
        'A': {'action': '선제 매입 검토',
              'detail': '저변동 상승 초입 구간입니다. 재고를 정상 수준보다 2~4주 앞당겨 확보하는 것을 검토하세요.',
              'strength': 'buy', 'icon': '↑'},
        'B': {'action': '분할 매입 · 헤지 검토',
              'detail': '고변동 상승 후기(과열) 구간입니다. 일괄 매입보다 분할 발주하고, 가격 고정(헤지) 비중을 높이세요.',
              'strength': 'caution', 'icon': '⚡'},
        'C': {'action': '최소 재고 유지',
              'detail': '고변동 하락 구간(패닉)입니다. 안전 재고 수준만 유지하고, 추가 발주는 추세 반전 확인 후 결정하세요.',
              'strength': 'sell', 'icon': '↓'},
        'D': {'action': '재고 확대 검토',
              'detail': '저변동 바닥 다지기 구간입니다. 과거 유사 시기에 반등 전환 사례가 많았습니다. 전략 재고 확대를 검토하세요.',
              'strength': 'buy', 'icon': '⬆'},
    }[dominant].copy()

    p50_21 = match_21.get('p50') if match_21.get('n', 0) >= 5 else None
    if p50_21 is not None:
        if base['strength'] == 'buy' and p50_21 < -0.02:
            base['detail'] += ' 단, 단기 하락 여지가 있으므로 분할 접근을 권장합니다.'
        elif base['strength'] == 'sell' and p50_21 > 0.02:
            base['detail'] += ' 단, 단기 반등 가능성도 있으니 일부 재고는 유지하세요.'
    return base

# ── 체크리스트 ────────────────────────────────────────────────────
def checklist(ps, vs, dominant='A', entropy_high=False):
    """
    구매/재고 전략 관점:
    - Regime B/C → urgency high (비용 리스크)
    - Regime A/D → 매수 검토 태그 (저점 구매 기회)
    url 필드: 클릭 시 관련 페이지로 이동
    """
    seen = {}

    def add(id_, text, emphasized, regime_tag, urgency, url=None):
        if id_ not in seen:
            seen[id_] = {'id': id_, 'text': text, 'emphasized': emphasized,
                         'regime_tag': regime_tag, 'urgency': urgency, 'url': url}

    if vs == '시끄럽다' or dominant in ('B', 'C'):
        add('news',
            '니켈 관련 최신 뉴스 확인 (LME 니켈 뉴스)',
            True, dominant, 'high',
            'https://search.naver.com/search.naver?where=news&query=LME+니켈+가격')
    if ps == '비싸다' or dominant == 'B':
        add('lme',
            'LME 공식 사이트 — 니켈 재고·가격 확인',
            True, dominant, 'high',
            'https://www.lme.com/en/metals/non-ferrous/lme-nickel')
    if ps == '싸다' or dominant in ('A', 'D'):
        add('earnings',
            '주요 광산업체 실적 일정 확인 (Vale, BHP, Norilsk)',
            True, dominant, 'medium',
            'https://finance.yahoo.com/calendar/earnings')
    if entropy_high:
        add('uncertainty',
            '국면 불확실성이 높습니다. 단독 포지션 확대를 피하세요',
            True, None, 'high')

    items = list(seen.values())
    items += [
        {'id': 'fx',
         'text': 'USD/KRW 환율 — 니켈 수입 비용에 직접 영향',
         'emphasized': False, 'regime_tag': None, 'urgency': 'low',
         'url': 'https://finance.yahoo.com/quote/KRW=X/'},
        {'id': 'horizon',
         'text': '내 포지션이 단기(21일)인지 중기(3개월)인지 다시 확인',
         'emphasized': False, 'regime_tag': None, 'urgency': 'low',
         'url': None},
        {'id': 'disclaimer',
         'text': '이 앱은 보조 도구입니다. 단독 근거로 사용하지 마세요',
         'emphasized': False, 'regime_tag': None, 'urgency': 'low',
         'url': None},
    ]
    return items

# ─────────────────────────────────────────────────────────────────
# API
# ─────────────────────────────────────────────────────────────────
@app.after_request
def add_cors(resp):
    resp.headers['Access-Control-Allow-Origin'] = '*'
    return resp

@app.route('/api/health')
def api_health():
    daily, _ = get_data()
    return jsonify({'status': 'ok', 'data_last_updated': daily[-1]['date'],
                    'records': len(daily), 'data_source': 'FRED PNICKUSDM'})

@app.route('/api/snapshot')
def api_snapshot():
    date_str = request.args.get('date', datetime.today().strftime('%Y-%m-%d'))
    daily, feat = get_data()

    ref = next((r for r in daily if r['date'] >= date_str), None) or daily[-1]
    idx = daily.index(ref)

    if idx < 250:
        return jsonify({'error': 'out_of_range',
                        'message': '선택한 날짜의 데이터가 없습니다.'}), 400

    price   = ref['price']
    f1v     = feat['f1'][idx]           or 0.0
    f2v     = feat['f2'][idx]           or 1.0
    slope_v = feat['ma_slope_60'][idx]  or 0.0
    ma60v   = feat['ma60'][idx]
    ma250v  = feat['ma250'][idx]
    vol60v  = feat['vol60'][idx]        or 0.25

    # 기존 상태 분류 (하위 호환 유지)
    ps, vs, ts = classify(f1v, f2v, ma60v, ma250v)

    # Phase 1: Regime 분류
    rp       = feat['regime_probs'][idx] or _compute_regime_probs(f1v, f2v, slope_v, feat['scales'])
    dominant = max(rp, key=rp.get)
    entropy  = compute_regime_entropy(rp)
    drivers  = regime_attribution(f1v, f2v, slope_v, rp, feat['scales'])
    reg_exp  = build_regime_explanation(dominant, rp, entropy, drivers)

    # 현재 레짐 연속 기간
    current_run = 0
    for i in range(idx, max(idx - 600, -1), -1):
        rpi = feat['regime_probs'][i]
        if rpi is None:
            break
        d = max(rpi, key=rpi.get)
        if d == dominant and rpi[d] >= 0.45:
            current_run += 1
        else:
            break
    trans_21 = feat['transition_matrix'].get('21', {}).get(dominant, {})
    trans_63 = feat['transition_matrix'].get('63', {}).get(dominant, {})

    # Regime 가중 경험적 매칭 — 단기(21일) + 중기(63일)
    match_21 = regime_weighted_distribution(feat, idx, horizon=21)
    match_63 = regime_weighted_distribution(feat, idx, horizon=63)
    match    = match_21
    nar      = narrative(ps, vs, f1v, f2v, match, price=price)
    hl       = headline(dominant)

    # 카드 표시값 (구매 언어)
    dev_pct    = f1v * 100
    price_card = (f'평균 대비 +{dev_pct:.0f}%' if dev_pct > 5
                  else f'평균 대비 {dev_pct:.0f}%' if dev_pct < -5
                  else '평균 수준')
    vol_card   = (f'불안정 ({f2v:.1f}×)' if f2v > 1.3
                  else f'안정적 ({f2v:.1f}×)' if f2v < 0.7
                  else f'보통 ({f2v:.1f}×)')

    # 1년 이력
    hist_idx = list(range(max(0, idx - 252), idx + 1, 3))
    history  = {
        'dates':      [daily[i]['date']            for i in hist_idx],
        'prices':     [round(daily[i]['price'])    for i in hist_idx],
        'ma60':       [round(feat['ma60'][i])  if feat['ma60'][i]  is not None else None for i in hist_idx],
        'ma250':      [round(feat['ma250'][i]) if feat['ma250'][i] is not None else None for i in hist_idx],
        'tier_price': 'fact', 'tier_ma': 'derived',
    }

    def _emp_horizon(m):
        h = {'n_matches': m['n'], 'effective_n': m.get('ess'),
             'reliability': m.get('reliability', '낮음')}
        if m['n'] >= 5:
            h['pct_returns'] = {k: m[k] for k in ('p10', 'p25', 'p50', 'p75', 'p90')}
        return h

    # 경험적 분포 (기존 필드 유지 + horizons 추가)
    emp = {
        'n_matches':    match_21['n'],
        'effective_n':  match_21.get('ess'),
        'horizon_days': 21,
        'tier':         'derived',
        'reliability':  match_21.get('reliability', '낮음'),
        'note':         '과거 유사 Regime 구간의 수익률 분포',
        'horizons': {
            '21': _emp_horizon(match_21),
            '63': _emp_horizon(match_63),
        },
    }
    if match_21['n'] >= 5:
        emp['pct_returns'] = {k: match_21[k] for k in ('p10', 'p25', 'p50', 'p75', 'p90')}

    # ── Phase 2: Hamilton HMM + Expert Models + Signals ───────────
    _, hmm_probs, hmm_surprises, hmm_reg_returns = get_hmm()

    rp_filtered       = hmm_probs[idx] or rp
    dominant_filtered = max(rp_filtered, key=rp_filtered.get)

    # Bayesian 서프라이즈 + 국면 전환 신호
    shift_signal = compute_shift_signal(hmm_surprises)
    idx_7d = max(0, idx - 7)
    rp_7d  = hmm_probs[idx_7d] if hmm_probs[idx_7d] is not None else rp_filtered
    shift_signal['kl_7d'] = compute_kl_divergence(rp_filtered, rp_7d)

    # Regime별 전문가 예측 (21일 + 63일)
    forecast_raw = run_experts(
        feat['prices'], hmm_probs, hmm_reg_returns,
        f1v, f2v, price, rp_filtered, horizons=(21, 63),
    )

    def _fmt_forecast(fd):
        """Expert 예측 결과를 API 응답 형식으로 정리."""
        if not fd:
            return {}
        return {
            'mean':           fd.get('mean'),
            'p10':            fd.get('p10'),
            'p25':            fd.get('p25'),
            'p50':            fd.get('p50'),
            'p75':            fd.get('p75'),
            'p90':            fd.get('p90'),
            'price_mean_usd': fd.get('price_mean_usd'),
            'price_p50_usd':  fd.get('price_p50_usd'),
            'by_regime': {
                r: {'mu': v.get('mu'), 'sigma': v.get('sigma'),
                    'p50': v.get('p50'), 'weight': v.get('weight')}
                for r, v in (fd.get('by_regime') or {}).items()
            },
        }

    # 거시지표
    try:
        macro_snap = macro_snapshot(get_macro(), ref['date'])
    except Exception:
        macro_snap = {'usd_strength_60d': None, 'oil_60d': None,
                      'data_age_hours': None, 'source': 'unavailable'}

    return jsonify({
        # ── 기존 필드 (삭제 금지) ──────────────────────────────
        'as_of':   ref['date'],
        'price':   {'value': round(price), 'currency': 'USD/MT',
                    'source': 'FRED PNICKUSDM', 'tier': 'fact'},
        'state':   {
            'price_state':      ps,     'vol_state':  vs,  'trend_state': ts,
            'price_dev60_pct':  round(dev_pct, 1),
            'vol_ratio':        round(f2v, 2),
            'ma60':             round(ma60v)  if ma60v  else None,
            'ma250':            round(ma250v) if ma250v else None,
            'vol60':            round(vol60v, 3),
            'price_card':       price_card,
            'vol_card':         vol_card,
            'regime':           '경계' if f2v > 1.3 else '평상',
            'tier':             'derived',
        },
        'headline':               hl,
        'narrative':              nar,
        'history':                history,
        'empirical_distribution': emp,
        'checklist':              checklist(ps, vs, dominant, entropy['high_uncertainty']),
        # ── 구매 의사결정 요약 ─────────────────────────────────
        'procurement': {
            **procurement_action(dominant, entropy['high_uncertainty'], match_21, match_63),
            'price_now_usd':       round(price),
            'price_21d_p50_usd':   round(price * (1 + (match_21.get('p50', 0) if match_21.get('n', 0) >= 5 else 0))),
            'price_63d_p50_usd':   round(price * (1 + (match_63.get('p50', 0) if match_63.get('n', 0) >= 5 else 0))),
            'price_21d_range_usd': {
                'low':  round(price * (1 + (match_21.get('p10', 0) if match_21.get('n', 0) >= 5 else -0.05))),
                'high': round(price * (1 + (match_21.get('p90', 0) if match_21.get('n', 0) >= 5 else  0.05))),
            },
            'sensitivity_5pct_usd': round(price * 0.05),
        },
        # ── 시나리오 분석 ──────────────────────────────────────
        'scenarios': [
            {'id': sc['id'], 'name': sc['name'], 'desc': sc['desc'],
             **run_scenario(f1v, f2v, slope_v, feat['scales'],
                            sc['shock'], rp, feat['regime_stats'], horizon=21)}
            for sc in SCENARIOS
        ],
        # ── Regime (기존 필드 유지 + HMM 필드 추가) ──────────────
        'regime': {
            # 기존 필드 (삭제 금지)
            'current':           dominant,
            'probs':             rp,
            'entropy':           entropy['value'],
            'entropy_pct':       entropy['pct'],
            'confidence_label':  entropy['label'],
            'high_uncertainty':  entropy['high_uncertainty'],
            'transition_21':     trans_21,
            'transition_63':     trans_63,
            'current_run_days':  current_run,
            'avg_duration_days': feat['regime_avg_duration'].get(dominant),
            # HMM 추가 필드
            'probs_filtered':    rp_filtered,
            'probs_independent': rp,
            'dominant_filtered': dominant_filtered,
            'hmm_trained_at':    _hmm.trained_at if _hmm else None,
        },
        'regime_explanation': reg_exp,
        # ── Bayesian 서프라이즈 + 국면 전환 신호 ──────────────────
        'regime_shift_alert': shift_signal,
        'surprise_series': rolling_surprise_series(hmm_surprises)[-252:] if hmm_surprises is not None else [],
        # ── Expert 예측 분포 (Regime 가중 모델 평균) ──────────────
        'forecast': {
            'horizon_21d': _fmt_forecast(forecast_raw.get('21', {})),
            'horizon_63d': _fmt_forecast(forecast_raw.get('63', {})),
            'method': 'bayesian_model_averaging',
            'tier':   'derived',
        },
        # ── 거시지표 ────────────────────────────────────────────────
        'macro': macro_snap,
        # ── 변동 원인 자동 탐지 (5~6개 후보) ────────────────────────
        'price_drivers': detect_price_drivers(
            f1v, f2v, slope_v, rp_filtered, macro_snap, price,
            feat['ma60'][idx],
            surprise_score=shift_signal.get('surprise_score'),
        ),
    })

# ─────────────────────────────────────────────────────────────────
# Phase 2 신규 엔드포인트
# ─────────────────────────────────────────────────────────────────

def _shocked_regime_probs(base_probs, regime_bias, intensity, weight_overrides=None):
    """
    시나리오 충격 → Regime 확률 조정.

    base_probs:      현재 HMM filtered probs
    regime_bias:     시나리오별 방향성 (예: {'B': +0.3, 'D': -0.5})
    intensity:       0~1 (사용자 슬라이더)
    weight_overrides: expert_priors.regime_weights (사용자 사전확률 배율)
    """
    raw = {r: max(base_probs.get(r, 0.0) + regime_bias.get(r, 0.0) * intensity, 0.0)
           for r in 'ABCD'}
    if weight_overrides:
        for r, w in weight_overrides.items():
            if r in raw:
                raw[r] = max(raw[r] * float(w), 0.0)
    total = sum(raw.values())
    if total < 1e-10:
        return {r: 0.25 for r in 'ABCD'}
    return {r: round(raw[r] / total, 4) for r in 'ABCD'}


def _feature_similarity(state1, state2, scales):
    """
    정규화 피처 공간에서 코사인 유사도 → [0, 1] 변환.
    값 클수록 현재 상황과 유사.
    """
    sf1    = max(scales.get('f1',    0.05),  1e-8)
    sf2    = max(scales.get('f2',    0.30),  1e-8)
    sslope = max(scales.get('slope', 0.005), 1e-8)

    v1 = np.array([state1[0] / sf1, state1[1] / sf2, state1[2] / sslope])
    v2 = np.array([state2[0] / sf1, state2[1] / sf2, state2[2] / sslope])

    n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
    if n1 < 1e-10 or n2 < 1e-10:
        return 0.0
    cosine = float(np.dot(v1, v2) / (n1 * n2))
    return round((cosine + 1.0) / 2.0, 3)   # [-1,1] → [0,1]


@app.route('/api/simulate', methods=['POST', 'OPTIONS'])
def api_simulate():
    """
    시나리오 충격 적용 → 베이스라인 vs 시나리오 예측 비교.

    Request: {scenarios: [{id, intensity}], expert_priors: {regime_weights, scenario_probs},
              date: (선택), user_inputs: {monthly_volume_mt, target_price, fx_krw_usd}}
    """
    if request.method == 'OPTIONS':
        return '', 204

    body          = request.get_json(force=True) or {}
    date_str      = body.get('date', datetime.today().strftime('%Y-%m-%d'))
    scenarios_req = body.get('scenarios', [])
    expert_priors = body.get('expert_priors', {}) or {}
    user_inputs   = body.get('user_inputs', {}) or {}

    daily, feat = get_data()
    _, hmm_probs, _, hmm_reg_returns = get_hmm()

    ref = next((r for r in daily if r['date'] >= date_str), None) or daily[-1]
    idx = daily.index(ref)
    if idx < 250:
        return jsonify({'error': 'out_of_range'}), 400

    price   = ref['price']
    f1v     = feat['f1'][idx]          or 0.0
    f2v     = feat['f2'][idx]          or 1.0
    slope_v = feat['ma_slope_60'][idx] or 0.0

    rp_base = hmm_probs[idx] or _compute_regime_probs(f1v, f2v, slope_v, feat['scales'])

    # ── 베이스라인 예측 ───────────────────────────────────────────
    baseline_fc = run_experts(
        feat['prices'], hmm_probs, hmm_reg_returns,
        f1v, f2v, price, rp_base, horizons=(21, 63),
    )

    # ── 시나리오 충격 누적 ────────────────────────────────────────
    f1_s, f2_s, slope_s = f1v, f2v, slope_v
    regime_bias_total    = {r: 0.0 for r in 'ABCD'}

    for sc_req in scenarios_req:
        sc_id     = sc_req.get('id', '')
        intensity = float(sc_req.get('intensity', 1.0))
        if sc_id not in SCENARIOS_V2:
            continue
        sc = SCENARIOS_V2[sc_id]
        shocks = sc.get('shocks', {})
        f1_s     += shocks.get('f1',    0.0) * intensity
        f2_s      = max(f2_s + shocks.get('f2', 0.0) * intensity, 0.05)
        slope_s  += shocks.get('slope', 0.0) * intensity
        for r, bias in sc.get('regime_bias', {}).items():
            regime_bias_total[r] += bias * intensity

    # ── 충격 후 Regime 확률 ───────────────────────────────────────
    weight_overrides = expert_priors.get('regime_weights')
    rp_shocked = _shocked_regime_probs(rp_base, regime_bias_total, 1.0, weight_overrides)

    # ── 충격 후 예측 ──────────────────────────────────────────────
    shocked_fc = run_experts(
        feat['prices'], hmm_probs, hmm_reg_returns,
        f1_s, f2_s, price, rp_shocked, horizons=(21, 63),
    )

    # ── 델타 계산 ─────────────────────────────────────────────────
    base21  = baseline_fc.get('21', {})
    shock21 = shocked_fc.get('21',  {})
    base63  = baseline_fc.get('63', {})
    shock63 = shocked_fc.get('63',  {})

    p50_base21  = base21.get('price_p50_usd',  round(price))
    p50_shock21 = shock21.get('price_p50_usd', round(price))
    p50_base63  = base63.get('price_p50_usd',  round(price))
    p50_shock63 = shock63.get('price_p50_usd', round(price))

    pct_21 = round((p50_shock21 - p50_base21) / max(p50_base21, 1) * 100, 2)
    pct_63 = round((p50_shock63 - p50_base63) / max(p50_base63, 1) * 100, 2)

    # 비용 영향 (user_inputs 있으면 계산)
    monthly_vol = float(user_inputs.get('monthly_volume_mt') or 0)
    fx_krw      = float(user_inputs.get('fx_krw_usd')        or 1380)
    cost_impact_krw = None
    if monthly_vol > 0:
        cost_impact_krw = round((p50_shock21 - p50_base21) * monthly_vol * 3 * fx_krw)

    return jsonify({
        'as_of':    ref['date'],
        'baseline': {
            'regime':          max(rp_base,    key=rp_base.get),
            'probs':           rp_base,
            'price_21d_p50':   p50_base21,
            'price_63d_p50':   p50_base63,
            'p10_21d':         base21.get('p10'),
            'p90_21d':         base21.get('p90'),
        },
        'scenario': {
            'regime':          max(rp_shocked, key=rp_shocked.get),
            'probs':           rp_shocked,
            'price_21d_p50':   p50_shock21,
            'price_63d_p50':   p50_shock63,
            'p10_21d':         shock21.get('p10'),
            'p90_21d':         shock21.get('p90'),
            'shocked_f1':      round(f1_s,    4),
            'shocked_f2':      round(f2_s,    4),
        },
        'delta': {
            'price_pct_21d':       pct_21,
            'price_pct_63d':       pct_63,
            'price_usd_21d':       p50_shock21 - p50_base21,
            'cost_impact_krw':     cost_impact_krw,
        },
        'scenarios_applied': [
            {'id': s['id'], 'label': SCENARIOS_V2[s['id']]['label'],
             'intensity': s.get('intensity', 1.0)}
            for s in scenarios_req if s.get('id') in SCENARIOS_V2
        ],
        'available_scenarios': [
            {'id': sid, 'label': sc['label'], 'desc': sc['desc']}
            for sid, sc in SCENARIOS_V2.items()
        ],
    })


@app.route('/api/backtest', methods=['POST', 'OPTIONS'])
def api_backtest():
    """
    과거 날짜의 상태와 실제 결과를 조회, 오늘 상태와 유사도 계산.

    Request: {"target_date": "2020-03-15"}
    """
    if request.method == 'OPTIONS':
        return '', 204

    body        = request.get_json(force=True) or {}
    target_date = body.get('target_date', '')
    if not target_date:
        return jsonify({'error': 'target_date_required'}), 400

    daily, feat  = get_data()
    _, hmm_probs, _, _ = get_hmm()

    ref = next((r for r in daily if r['date'] >= target_date), None)
    if not ref:
        return jsonify({'error': 'date_not_found',
                        'message': f'{target_date} 이후 데이터가 없습니다.'}), 400

    idx = daily.index(ref)
    if idx < 250:
        return jsonify({'error': 'insufficient_history',
                        'message': '250일 이상 이력이 필요합니다.'}), 400

    # ── 과거 상태 ─────────────────────────────────────────────────
    f1h     = feat['f1'][idx]          or 0.0
    f2h     = feat['f2'][idx]          or 1.0
    slope_h = feat['ma_slope_60'][idx] or 0.0
    price_h = daily[idx]['price']
    rp_hist = hmm_probs[idx] or _compute_regime_probs(f1h, f2h, slope_h, feat['scales'])
    dom_h   = max(rp_hist, key=rp_hist.get)

    # ── 오늘 상태 ─────────────────────────────────────────────────
    today_idx   = len(daily) - 1
    f1t         = feat['f1'][today_idx]          or 0.0
    f2t         = feat['f2'][today_idx]          or 1.0
    slope_t     = feat['ma_slope_60'][today_idx] or 0.0
    rp_today    = hmm_probs[today_idx] or _compute_regime_probs(f1t, f2t, slope_t, feat['scales'])
    dom_t       = max(rp_today, key=rp_today.get)

    # ── 유사도 ────────────────────────────────────────────────────
    sim = _feature_similarity((f1h, f2h, slope_h), (f1t, f2t, slope_t), feat['scales'])

    # ── 실제 수익률 ───────────────────────────────────────────────
    def _ret(days):
        ti = idx + days
        if ti >= len(daily):
            return None, None
        p = daily[ti]['price']
        return round(p), round((p - price_h) / price_h, 4)

    price_21, ret_21 = _ret(21)
    price_63, ret_63 = _ret(63)

    return jsonify({
        'as_of_today':    daily[today_idx]['date'],
        'target_date':    ref['date'],
        'historical_state': {
            'regime':          dom_h,
            'probs_filtered':  rp_hist,
            'f1':              round(f1h,     4),
            'f2':              round(f2h,     4),
            'slope':           round(slope_h, 4),
            'price':           round(price_h),
        },
        'today_state': {
            'regime': dom_t,
            'f1':     round(f1t, 4),
            'f2':     round(f2t, 4),
        },
        'similarity_to_today': sim,
        'what_happened_next': {
            'price_21d':  price_21,
            'return_21d': ret_21,
            'price_63d':  price_63,
            'return_63d': ret_63,
        },
    })


@app.route('/api/similar_dates')
def api_similar_dates():
    """현재(또는 지정) 날짜와 피처 유사도 높은 과거 날짜 상위 N개 반환."""
    ref_date = request.args.get('date', datetime.today().strftime('%Y-%m-%d'))
    n        = min(int(request.args.get('n', 5)), 10)

    daily, feat        = get_data()
    _, hmm_probs, _, _ = get_hmm()

    ref     = next((r for r in daily if r['date'] >= ref_date), None) or daily[-1]
    ref_idx = daily.index(ref)
    if ref_idx < 250:
        return jsonify({'error': 'insufficient_history'}), 400

    f1t     = feat['f1'][ref_idx]          or 0.0
    f2t     = feat['f2'][ref_idx]          or 1.0
    slope_t = feat['ma_slope_60'][ref_idx] or 0.0

    scored = []
    for i in range(250, ref_idx - 90):
        f1h = feat['f1'][i]
        f2h = feat['f2'][i]
        if f1h is None or f2h is None:
            continue
        slope_h = feat['ma_slope_60'][i] or 0.0
        sim = _feature_similarity((f1h, f2h, slope_h), (f1t, f2t, slope_t), feat['scales'])
        scored.append((i, sim))

    scored.sort(key=lambda x: x[1], reverse=True)

    results   = []
    used_idxs = []
    for idx, sim in scored:
        if any(abs(idx - u) < 90 for u in used_idxs):
            continue
        price_h = daily[idx]['price']
        rp_h    = hmm_probs[idx] or {}
        dom_h   = max(rp_h, key=rp_h.get) if rp_h else '?'

        ret_21 = ret_63 = None
        if idx + 21 < len(daily):
            ret_21 = round((daily[idx + 21]['price'] - price_h) / price_h, 4)
        if idx + 63 < len(daily):
            ret_63 = round((daily[idx + 63]['price'] - price_h) / price_h, 4)

        results.append({
            'date':       daily[idx]['date'],
            'similarity': round(sim, 3),
            'regime':     dom_h,
            'price':      round(price_h),
            'return_21d': ret_21,
            'return_63d': ret_63,
        })
        used_idxs.append(idx)
        if len(results) >= n:
            break

    return jsonify({'ref_date': ref['date'], 'similar_dates': results})


@app.route('/api/decision', methods=['POST', 'OPTIONS'])
def api_decision():
    """
    사용자 입력값(재고, 발주량, 환율 등) → 구매 의사결정 + PnL 시뮬레이션 + 보고서.

    서버 stateless: 모든 사용자 상태를 request body로 전달.
    """
    if request.method == 'OPTIONS':
        return '', 204

    body = request.get_json(force=True) or {}

    daily, feat  = get_data()
    _, hmm_probs, hmm_surprises, hmm_reg_returns = get_hmm()
    macro = get_macro()

    # 최신 날짜 기준 (또는 요청 날짜)
    date_str = body.get('date', datetime.today().strftime('%Y-%m-%d'))
    ref      = next((r for r in daily if r['date'] >= date_str), None) or daily[-1]
    idx      = daily.index(ref)
    if idx < 250:
        return jsonify({'error': 'out_of_range'}), 400

    price   = ref['price']
    f1v     = feat['f1'][idx]          or 0.0
    f2v     = feat['f2'][idx]          or 1.0
    slope_v = feat['ma_slope_60'][idx] or 0.0

    rp_filtered = hmm_probs[idx] or _compute_regime_probs(f1v, f2v, slope_v, feat['scales'])
    dominant    = max(rp_filtered, key=rp_filtered.get)
    entropy     = compute_regime_entropy(rp_filtered)

    # ── Expert 예측 ───────────────────────────────────────────────
    forecast_raw = run_experts(
        feat['prices'], hmm_probs, hmm_reg_returns,
        f1v, f2v, price, rp_filtered, horizons=(21, 63),
    )
    forecast_api = {
        '21': forecast_raw.get('21', {}),
        '63': forecast_raw.get('63', {}),
    }

    # ── 사용자 입력값 파싱 (nested user_inputs 또는 top-level 모두 지원) ──
    _ui = body.get('user_inputs') or body
    user_inputs = {
        'target_price':         float(_ui.get('target_price')         or price),
        'monthly_volume_mt':    float(_ui.get('monthly_volume_mt')    or 100),
        'lead_time_days':       int(_ui.get('lead_time_days')         or 21),
        'current_inventory_mt': float(_ui.get('current_inventory_mt') or 0),
        'sales_plan_mt':        float(_ui.get('sales_plan_mt')        or float(_ui.get('monthly_volume_mt') or 100) * 3),
        'fx_krw_usd':           float(_ui.get('fx_krw_usd')           or 1380),
    }

    # ── 의사결정 ──────────────────────────────────────────────────
    decision = decide_inventory_action(
        user_inputs, price, rp_filtered, dominant,
        entropy['pct'], forecast_api,
    )

    # ── 변동 원인 탐지 ────────────────────────────────────────────
    macro_snap = macro_snapshot(macro, ref['date'])
    surp_valid = hmm_surprises[~np.isnan(hmm_surprises)]
    surp_score = float(surp_valid[-1]) if len(surp_valid) > 0 else None

    drivers = detect_price_drivers(
        f1v, f2v, slope_v, rp_filtered, macro_snap, price,
        feat['ma60'][idx], surprise_score=surp_score,
    )

    # ── 자연어 보고서 ─────────────────────────────────────────────
    narrative_text = generate_narrative(
        price, rp_filtered, dominant, forecast_api,
        decision, user_inputs, as_of=ref['date'],
    )

    return jsonify({
        'as_of':        ref['date'],
        'price_now':    round(price),
        'recommendation': {
            'action':               decision['action'],
            'action_label':         decision['action_label'],
            'inventory_change_pct': decision['inventory_change_pct'],
            'order_volume_mt':      decision['order_volume_mt'],
            'order_timing':         decision['order_timing'],
            'order_timing_label':   decision['order_timing_label'],
            'lead_time_days':       decision['lead_time_days'],
            'order_deadline_note':  decision['order_deadline_note'],
            'rationale':            decision['rationale'],
            'budget_gap_pct':       decision['budget_gap_pct'],
            'confidence':           decision['confidence'],
        },
        'pnl_simulation': decision['pnl_simulation'],
        'price_drivers':  drivers,
        'narrative':      narrative_text,
        'forecast_summary': {
            '21d': {
                'p50_usd': forecast_api['21'].get('price_p50_usd'),
                'p10_usd': round(price * (1 + (forecast_api['21'].get('p10') or 0))),
                'p90_usd': round(price * (1 + (forecast_api['21'].get('p90') or 0))),
            },
            '63d': {
                'p50_usd': forecast_api['63'].get('price_p50_usd'),
            },
        },
    })

# ── 정적 파일 ─────────────────────────────────────────────────────
@app.route('/')
def index():
    return send_from_directory('.', 'index.html')

@app.route('/<path:filename>')
def static_files(filename):
    return send_from_directory('.', filename)

if __name__ == '__main__':
    port = int(os.getenv('PORT', 5001))
    print('\n  LME Nickel Monitor v2.0 (Phase 2: Hamilton HMM + Expert Models)')
    print(f'  http://localhost:{port}')
    print('  Ctrl+C 로 종료\n')
    print('  데이터 로드 + 피처 계산 중...')
    daily, _ = get_data()
    print(f'  완료: {len(daily)}일  (마지막: {daily[-1]["date"]})')
    print('  HMM 초기화 중...')
    get_hmm()
    print('  준비 완료\n')
    app.run(host='0.0.0.0', port=port, debug=False)
