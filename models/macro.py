"""
models/macro.py — FRED 거시지표 fetch + 디스크 캐시

지표:
  DTWEXBGS : USD 광역지수 (주별 → forward-fill)
  DCOILWTICO: WTI 원유 (일별)

캐시: cache/fred_macro.json (24h TTL, FRED 실패 시 마지막 캐시 사용)

비즈니스 임팩트: USD 강세 → 달러 표시 니켈 가격 하락 압력 (역상관),
  WTI 상승 → 광산 에너지 비용 상승 → 니켈 공급 비용 증가 (양상관)
"""

import json
import os
import time
from datetime import datetime, timedelta

import requests

CACHE_PATH = os.path.join(os.path.dirname(__file__), '..', 'cache', 'fred_macro.json')
CACHE_TTL_H = 24
FRED_BASE = 'https://api.stlouisfed.org/fred/series/observations'


def _fetch_fred(series_id, api_key, sort_order='asc'):
    url = (f'{FRED_BASE}?series_id={series_id}'
           f'&api_key={api_key}&file_type=json&sort_order={sort_order}')
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    obs = resp.json()['observations']
    return [
        {'date': o['date'], 'value': float(o['value'])}
        for o in obs if o['value'] != '.'
    ]


def _ffill_to_dates(series, target_dates):
    """
    series: [{'date':..., 'value':...}] (sparse, e.g. weekly)
    target_dates: list of 'YYYY-MM-DD' strings (dense daily)
    Returns: dict {date: value} forward-filled.
    """
    ser_dict = {row['date']: row['value'] for row in series}
    result = {}
    last_val = None
    for d in target_dates:
        if d in ser_dict:
            last_val = ser_dict[d]
        if last_val is not None:
            result[d] = last_val
    return result


def _pct_change_60d(date_value_dict, target_date):
    """60일 전 대비 변화율. 없으면 None."""
    try:
        d0 = datetime.strptime(target_date, '%Y-%m-%d')
        d60 = (d0 - timedelta(days=84)).strftime('%Y-%m-%d')   # ~60 평일 ≈ 84 달력일
        dates = sorted(date_value_dict.keys())
        # 가장 가까운 날짜 찾기
        ref_d  = next((d for d in reversed(dates) if d <= target_date), None)
        past_d = next((d for d in reversed(dates) if d <= d60),          None)
        if ref_d and past_d:
            v1, v0 = date_value_dict[ref_d], date_value_dict[past_d]
            return round((v1 - v0) / max(abs(v0), 1e-10), 4) if v0 else None
    except Exception:
        pass
    return None


def _cache_valid():
    if not os.path.exists(CACHE_PATH):
        return False
    return (time.time() - os.path.getmtime(CACHE_PATH)) / 3600 < CACHE_TTL_H


def fetch_macro(api_key, target_dates=None):
    """
    USD + WTI 데이터 fetch (캐시 우선).

    target_dates: list of daily dates (dense, for ffill alignment)
    Returns: {'usd': {date: value}, 'wti': {date: value}, 'fetched_at': ...}
    """
    os.makedirs(os.path.dirname(os.path.abspath(CACHE_PATH)), exist_ok=True)

    if _cache_valid():
        try:
            with open(CACHE_PATH) as f:
                return json.load(f)
        except Exception:
            pass

    cache = {'usd': {}, 'wti': {}, 'fetched_at': None, 'error': None}
    try:
        usd_raw = _fetch_fred('DTWEXBGS',   api_key)
        wti_raw = _fetch_fred('DCOILWTICO', api_key)

        if target_dates:
            cache['usd'] = _ffill_to_dates(usd_raw, target_dates)
            cache['wti'] = _ffill_to_dates(wti_raw, target_dates)
        else:
            cache['usd'] = {r['date']: r['value'] for r in usd_raw}
            cache['wti'] = {r['date']: r['value'] for r in wti_raw}

        cache['fetched_at'] = datetime.utcnow().isoformat()
        with open(CACHE_PATH, 'w') as f:
            json.dump(cache, f)
    except Exception as e:
        cache['error'] = str(e)
        # 오래된 캐시라도 반환
        if os.path.exists(CACHE_PATH):
            try:
                with open(CACHE_PATH) as f:
                    return json.load(f)
            except Exception:
                pass

    return cache


def macro_snapshot(macro_data, as_of_date):
    """
    특정 기준일의 거시 스냅샷.
    Returns: {usd_strength_60d, oil_60d, data_age_hours, source}
    """
    fetched_at = macro_data.get('fetched_at')
    age_h = None
    if fetched_at:
        try:
            dt = datetime.fromisoformat(fetched_at)
            age_h = round((datetime.utcnow() - dt).total_seconds() / 3600, 1)
        except Exception:
            pass

    return {
        'usd_strength_60d': _pct_change_60d(macro_data.get('usd', {}), as_of_date),
        'oil_60d':          _pct_change_60d(macro_data.get('wti', {}), as_of_date),
        'data_age_hours':   age_h,
        'source':           'FRED DTWEXBGS + DCOILWTICO',
    }
