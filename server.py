"""
server.py — LME Nickel Monitor v1
실행: python3 server.py
접속: http://localhost:5001
"""

import os, json, math, bisect, urllib.request
from datetime import datetime, timedelta
from flask import Flask, jsonify, send_from_directory, request

app = Flask(__name__, static_folder='.')
app.config['JSON_AS_ASCII'] = False

FRED_KEY = os.getenv('FRED_API_KEY', '3e8fec0350438db49596994ee97165e3')

# ── FRED 월별 데이터 ──────────────────────────────────────────────
def fetch_fred_nickel():
    url = (
        f'https://api.stlouisfed.org/fred/series/observations'
        f'?series_id=PNICKUSDM&api_key={FRED_KEY}&file_type=json&sort_order=asc'
    )
    with urllib.request.urlopen(url, timeout=15) as r:
        data = json.loads(r.read())
    return [
        {'date': o['date'], 'price': float(o['value'])}
        for o in data['observations'] if o['value'] != '.'
    ]

# ── 월별 → 일별 선형 보간 ─────────────────────────────────────────
def interpolate_daily(monthly):
    daily = []
    for i in range(len(monthly) - 1):
        d0 = datetime.strptime(monthly[i]['date'],   '%Y-%m-%d')
        d1 = datetime.strptime(monthly[i+1]['date'], '%Y-%m-%d')
        p0, p1 = monthly[i]['price'], monthly[i+1]['price']
        days = (d1 - d0).days
        cur = d0
        while cur < d1:
            t = (cur - d0).days / days
            if cur.weekday() < 5:
                daily.append({'date': cur.strftime('%Y-%m-%d'), 'price': p0 + (p1-p0)*t})
            cur += timedelta(days=1)
    last = monthly[-1]
    d = datetime.strptime(last['date'], '%Y-%m-%d')
    for i in range(45):
        cur = d + timedelta(days=i)
        if cur.weekday() < 5 and cur <= datetime.today():
            daily.append({'date': cur.strftime('%Y-%m-%d'), 'price': last['price']})
    return daily

# ── 롤링 중앙값 (bisect sorted-list) ──────────────────────────────
def rolling_median(vals, window):
    """O(n*w) rolling median using sorted list."""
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

# ── 피처 사전계산 ─────────────────────────────────────────────────
def precompute_features(daily):
    n = len(daily)
    prices = [d['price'] for d in daily]

    # Log returns
    log_rets = [0.0]
    for i in range(1, n):
        p = prices[i-1]
        log_rets.append(math.log(prices[i] / p) if p > 0 else 0.0)

    # MA60, MA250 (cumsum for speed)
    cum = [0.0] * (n + 1)
    for i in range(n):
        cum[i+1] = cum[i] + prices[i]
    ma60  = [None] * n
    ma250 = [None] * n
    for i in range(n):
        if i >= 59:
            ma60[i]  = (cum[i+1] - cum[i-59])  / 60
        if i >= 249:
            ma250[i] = (cum[i+1] - cum[i-249]) / 250

    # 60일 실현 변동성 (연율화)
    vol60 = [None] * n
    for i in range(60, n):
        rets = log_rets[i-59:i+1]
        mu  = sum(rets) / len(rets)
        var = sum((r - mu)**2 for r in rets) / max(len(rets) - 1, 1)
        vol60[i] = math.sqrt(var) * math.sqrt(252)

    # 5년(1260 평일) 롤링 중앙값
    vol_median = rolling_median(vol60, 1260)

    # f1 = 60일 괴리율, f2 = vol 비율
    f1 = [None] * n
    f2 = [None] * n
    for i in range(n):
        if ma60[i] and ma60[i] > 0:
            f1[i] = (prices[i] - ma60[i]) / ma60[i]
        if vol60[i] and vol_median[i] and vol_median[i] > 0:
            f2[i] = vol60[i] / vol_median[i]

    return dict(ma60=ma60, ma250=ma250, vol60=vol60,
                vol_median=vol_median, f1=f1, f2=f2, prices=prices)

# ── 캐시 ─────────────────────────────────────────────────────────
_daily    = None
_features = None

def get_data():
    global _daily, _features
    if _daily is None:
        _daily    = interpolate_daily(fetch_fred_nickel())
        _features = precompute_features(_daily)
    return _daily, _features

# ── 상태 분류 ─────────────────────────────────────────────────────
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
def headline(ps, vs):
    if vs == '시끄럽다': return '오늘은 평소보다 시끄러운 구간입니다'
    if vs == '잠잠하다': return '오늘은 평소보다 조용한 구간입니다'
    if ps == '비싸다':   return '가격이 평소보다 비싼 구간입니다'
    if ps == '싸다':     return '가격이 평소보다 싼 구간입니다'
    return '오늘은 특별한 신호가 없는 구간입니다'

# ── 내러티브 ─────────────────────────────────────────────────────
CONCLUSIONS = {
    ('비싸다','시끄럽다'): '고점 우려와 변동성이 겹치는 구간입니다. 신규 매수는 보수적으로 접근하는 것이 합리적입니다.',
    ('싸다',  '시끄럽다'): '낙폭과 고변동성이 겹치는 구간입니다. 바닥 잡기보다는 추세 확인 후 진입이 안전합니다.',
    ('평년',  '시끄럽다'): '방향성 없이 변동성만 높은 구간입니다. 진입 타이밍보다는 포지션 축소가 어울리는 구간입니다.',
    ('비싸다','잠잠하다'): '가격은 높지만 변동성은 낮은 안정 상승 구간입니다. 추격보다는 조정 대기가 합리적입니다.',
    ('싸다',  '잠잠하다'): '가격은 낮고 변동성도 낮은 바닥 다지기 구간일 수 있습니다.',
    ('비싸다','평년'):     '가격이 고점 부근입니다. 추가 매수의 근거가 충분한지 다시 점검하는 것이 좋습니다.',
    ('싸다',  '평년'):     '가격이 저점 부근입니다. 매수 전에 추세 반전 신호를 함께 확인하세요.',
    ('평년',  '잠잠하다'): '특별한 신호가 없는 구간입니다. 큰 베팅보다는 관망이 합리적입니다.',
    ('평년',  '평년'):     '전형적인 평년 구간입니다. 평소의 투자 원칙을 그대로 적용해도 무리가 없는 시점입니다.',
}

def narrative(ps, vs, f1v, f2v, match):
    n = match['n']
    abs_dev = abs(f1v) * 100
    dev_w = '비싸고' if f1v > 0.05 else ('싸고' if f1v < -0.05 else '비슷한 수준이고')
    vol_w = '시끄러움' if f2v > 1.3 else ('잠잠함' if f2v < 0.7 else '평년 수준')

    line1 = (f'니켈은 60일 평균보다 {abs_dev:.0f}% {dev_w}, '
             f'변동성은 5년 중앙값의 {f2v:.1f}배({vol_w})입니다.')

    if n >= 5:
        p25, p50, p75 = match['p25'], match['p50'], match['p75']
        line2 = (f'과거 비슷한 구간이 {n}번 있었고, '
                 f'한 달 뒤 가격은 보통 {p25*100:+.0f}%에서 {p75*100:+.0f}% '
                 f'사이에서 움직였습니다(중앙값 {p50*100:+.0f}%).')
        line3 = CONCLUSIONS.get((ps, vs), '평소의 투자 원칙을 그대로 적용해도 무리가 없는 시점입니다.')
    else:
        line2 = (f'과거에 이와 비슷한 구간이 거의 없었습니다({n}건). '
                 f'이런 경우 통계적 결론을 내기 어렵습니다.')
        line3 = '통계적 근거가 부족하므로, 평소보다 신중하게 추가 정보를 확인하는 것이 좋습니다.'

    return {'line1': line1, 'line2': line2, 'line3': line3}

# ── 과거 유사 구간 매칭 ───────────────────────────────────────────
def empirical_match(features, ref_idx):
    f1, f2 = features['f1'], features['f2']
    prices = features['prices']
    n = len(prices)

    f1d = f1[ref_idx]
    f2d = f2[ref_idx]
    if f1d is None or f2d is None:
        return {'n': 0}

    rets = []
    for i in range(n - 21):
        if abs(i - ref_idx) <= 90:
            continue
        if f1[i] is None or f2[i] is None:
            continue
        if abs(f1[i] - f1d) < 0.03 and abs(f2[i] - f2d) < 0.20:
            rets.append((prices[i+21] - prices[i]) / prices[i])

    nm = len(rets)
    if nm < 5:
        return {'n': nm}

    rets.sort()
    def pct(p):
        idx = max(0, min(int(p * nm / 100), nm - 1))
        return round(rets[idx], 4)

    return {'n': nm, 'p10': pct(10), 'p25': pct(25), 'p50': pct(50),
            'p75': pct(75), 'p90': pct(90)}

# ── 체크리스트 ────────────────────────────────────────────────────
def checklist(ps, vs):
    items = []
    if vs == '시끄럽다':
        items.append({'id':'news',    'text':'최근 1주일 뉴스 헤드라인을 직접 확인하세요', 'emphasized': True})
    if ps == '비싸다':
        items.append({'id':'lme',     'text':'LME 재고 수준을 LME 공식 사이트에서 확인', 'emphasized': True})
    if ps == '싸다':
        items.append({'id':'earnings','text':'주요 광산업체의 분기 실적 발표 일정을 확인', 'emphasized': True})
    items += [
        {'id':'fx',         'text':'환율(USD/원)이 같은 방향으로 움직이는지 확인',           'emphasized': False},
        {'id':'horizon',    'text':'내 포지션이 단기인지 장기인지 다시 한번 생각',           'emphasized': False},
        {'id':'disclaimer', 'text':'이 앱은 보조 도구입니다. 단독 근거로 사용하지 마세요',   'emphasized': False},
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
    return jsonify({'status': 'ok', 'data_last_updated': daily[-1]['date'], 'records': len(daily)})

@app.route('/api/snapshot')
def api_snapshot():
    date_str = request.args.get('date', datetime.today().strftime('%Y-%m-%d'))
    daily, feat = get_data()

    # 기준일 찾기
    ref = next((r for r in daily if r['date'] >= date_str), None) or daily[-1]
    idx = daily.index(ref)

    if idx < 250:
        return jsonify({'error': 'out_of_range', 'message': '선택한 날짜의 데이터가 없습니다.'}), 400

    price  = ref['price']
    f1v    = feat['f1'][idx]   or 0.0
    f2v    = feat['f2'][idx]   or 1.0
    ma60v  = feat['ma60'][idx]
    ma250v = feat['ma250'][idx]
    vol60v = feat['vol60'][idx] or 0.25

    ps, vs, ts = classify(f1v, f2v, ma60v, ma250v)
    match = empirical_match(feat, idx)
    nar   = narrative(ps, vs, f1v, f2v, match)
    hl    = headline(ps, vs)

    # 카드 표시값
    dev_pct = f1v * 100
    price_card = (f'{dev_pct:.0f}% 비쌈' if dev_pct > 5
                  else f'{abs(dev_pct):.0f}% 쌈' if dev_pct < -5
                  else '평년')
    vol_card   = (f'{f2v:.1f}× 시끄러움' if f2v > 1.3
                  else f'{f2v:.1f}× 잠잠'  if f2v < 0.7
                  else '평년')

    # 1년 이력 (3일 샘플)
    hist_idx = list(range(max(0, idx - 252), idx + 1, 3))
    history = {
        'dates':      [daily[i]['date']            for i in hist_idx],
        'prices':     [round(daily[i]['price'])    for i in hist_idx],
        'ma60':       [round(feat['ma60'][i])  if feat['ma60'][i]  is not None else None for i in hist_idx],
        'ma250':      [round(feat['ma250'][i]) if feat['ma250'][i] is not None else None for i in hist_idx],
        'tier_price': 'fact',
        'tier_ma':    'derived',
    }

    # 경험적 분포
    emp = {'n_matches': match['n'], 'horizon_days': 21, 'tier': 'derived',
           'note': '과거 비슷한 구간의 21일 수익률 분포'}
    if match['n'] >= 5:
        emp['pct_returns'] = {k: match[k] for k in ('p10','p25','p50','p75','p90')}

    return jsonify({
        'as_of': ref['date'],
        'price': {'value': round(price), 'currency': 'USD/MT',
                  'source': 'FRED PNICKUSDM', 'tier': 'fact'},
        'state': {
            'price_state':    ps,
            'vol_state':      vs,
            'trend_state':    ts,
            'price_dev60_pct': round(dev_pct, 1),
            'vol_ratio':      round(f2v, 2),
            'ma60':           round(ma60v)  if ma60v  else None,
            'ma250':          round(ma250v) if ma250v else None,
            'vol60':          round(vol60v, 3),
            'price_card':     price_card,
            'vol_card':       vol_card,
            'regime':         '경계' if f2v > 1.3 else '평상',
            'tier':           'derived',
        },
        'headline':               hl,
        'narrative':              nar,
        'history':                history,
        'empirical_distribution': emp,
        'checklist':              checklist(ps, vs),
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
    print('\n  LME Nickel Monitor v1')
    print(f'  http://localhost:{port}')
    print('  Ctrl+C 로 종료\n')
    print('  데이터 로드 + 피처 계산 중...')
    daily, _ = get_data()
    print(f'  완료: {len(daily)}일 데이터  (마지막: {daily[-1]["date"]})\n')
    app.run(host='0.0.0.0', port=port, debug=False)
