#!/usr/bin/env python3
"""
agent_news.py — 비정형 뉴스 수집 + Claude NLP 분석 에이전트

실행:
    cd ~/Desktop/nickel_project
    python agent_news.py              # 기본 (15분 간격)
    python agent_news.py -i 10        # 10분 간격
    python agent_news.py --dry-run    # 1회 실행 후 종료

흐름:
  RSS 수집 → 중복 제거 → Claude Haiku NLP 분석 (API key 없으면 규칙 기반)
  → 복합 신호 집계 → cache/news_signal.json 저장
  → agent_model.py 가 읽어 Bayesian 사전확률에 반영

Claude 분석 결과:
  sentiment   : -1(극도 하락) ~ +1(극도 상승)
  event_type  : SUPPLY_SHOCK / DEMAND_DROP / GEOPOLITICAL / POLICY / INVENTORY / NORMAL
  price_dir   : UP / DOWN / NEUTRAL
  impact      : 0~1
"""

import sys, os, re, json, time, math, hashlib, argparse, threading
from pathlib import Path
from datetime import datetime, timezone
from typing import Optional

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

# ── 의존성 ──────────────────────────────────────────────────────────
try:
    import feedparser
except ImportError:
    print("feedparser 필요: pip install feedparser")
    sys.exit(1)

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / '.env')
except ImportError:
    pass

try:
    import anthropic as _anthropic
    HAS_ANTHROPIC = True
except ImportError:
    HAS_ANTHROPIC = False

try:
    from rich.console import Console
    from rich.live import Live
    from rich.panel import Panel
    from rich.table import Table
    from rich import box
    HAS_RICH = True
except ImportError:
    HAS_RICH = False

console = Console() if HAS_RICH else None

CACHE_DIR       = ROOT / 'cache'
NEWS_SIGNAL_PATH = CACHE_DIR / 'news_signal.json'
SEEN_CACHE_PATH  = CACHE_DIR / 'news_seen.json'

# ── RSS 피드 소스 ────────────────────────────────────────────────────
RSS_FEEDS = [
    {
        'name': 'GNews:nickel-price',
        'url':  'https://news.google.com/rss/search?q=nickel+LME+price&hl=en&gl=US&ceid=US:en',
        'kw':   ['nickel', 'lme', 'price', 'metal'],
    },
    {
        'name': 'GNews:nickel-supply',
        'url':  'https://news.google.com/rss/search?q=nickel+supply+Indonesia+mine&hl=en&gl=US&ceid=US:en',
        'kw':   ['nickel', 'indonesia', 'supply', 'mine', 'norilsk', 'tsingshan'],
    },
    {
        'name': 'GNews:nickel-battery',
        'url':  'https://news.google.com/rss/search?q=nickel+battery+EV+demand&hl=en&gl=US&ceid=US:en',
        'kw':   ['nickel', 'battery', 'ev', 'demand', 'sulfate'],
    },
    {
        'name': 'GNews:니켈-KR',
        'url':  'https://news.google.com/rss/search?q=니켈+LME&hl=ko&gl=KR&ceid=KR:ko',
        'kw':   ['니켈', 'lme', '비철', '금속'],
    },
    {
        'name': 'Mining.com',
        'url':  'https://www.mining.com/feed/',
        'kw':   ['nickel', 'lme', 'battery metal', 'stainless', 'norilsk'],
    },
]

# ── 규칙 기반 분류 (Claude 없을 때 폴백) ─────────────────────────────
RULE_MAP = {
    'SUPPLY_SHOCK': {
        'kw':  ['export ban', 'mine shutdown', 'supply disruption', 'strike',
                'production cut', 'ore ban', 'quota', '수출 금지', '광산 폐쇄'],
        'dir': 'UP', 'base': 0.55,
    },
    'DEMAND_DROP': {
        'kw':  ['demand collapse', 'recession', 'steel mill', 'EV slowdown',
                'demand weakness', 'slowdown', '수요 급감'],
        'dir': 'DOWN', 'base': 0.50,
    },
    'GEOPOLITICAL': {
        'kw':  ['sanction', 'war', 'invasion', 'conflict', 'norilsk ban',
                '제재', '전쟁'],
        'dir': 'UP', 'base': 0.65,
    },
    'POLICY': {
        'kw':  ['export quota', 'tariff', 'regulation', 'tax hike', 'ban',
                '수출 쿼터', '관세'],
        'dir': 'UP', 'base': 0.45,
    },
    'INVENTORY': {
        'kw':  ['LME inventory', 'warehouse', 'stockpile', 'warrant cancel',
                'inventory rise', '재고'],
        'dir': 'DOWN', 'base': 0.35,
    },
}
_NEG = ['falls', 'drops', 'decline', 'slump', 'crash', 'collapse', 'bearish']
_POS = ['surges', 'jumps', 'rally', 'spike', 'soars', 'rises', 'bullish']


def _rule_classify(title: str, summary: str) -> dict:
    txt = (title + ' ' + summary).lower()
    best_type, best_score, direction = None, 0.0, 'NEUTRAL'
    for etype, rule in RULE_MAP.items():
        hits = sum(1 for k in rule['kw'] if k in txt)
        if hits:
            score = rule['base'] * min(hits / 2, 1.0)
            if score > best_score:
                best_score, best_type, direction = score, etype, rule['dir']

    neg = sum(1 for w in _NEG if w in txt)
    pos = sum(1 for w in _POS if w in txt)
    raw_sent = (pos - neg) / max(pos + neg, 1)
    if direction == 'NEUTRAL':
        direction = 'UP' if raw_sent > 0 else ('DOWN' if raw_sent < 0 else 'NEUTRAL')

    sentiment = raw_sent if not best_type else (
        raw_sent * 0.4 + (0.4 if direction == 'UP' else -0.4)
    )
    return {
        'event_type':    best_type or 'NORMAL',
        'price_dir':     direction,
        'impact':        round(best_score, 3),
        'sentiment':     round(max(-1.0, min(1.0, sentiment)), 3),
        'reasoning':     f'규칙 기반: {best_type or "일반 뉴스"}',
        'method':        'rule',
    }


# ── Claude Haiku NLP 분석 ────────────────────────────────────────────

_CLAUDE_SYSTEM = """당신은 LME 니켈 시장 뉴스를 분석하는 전문가입니다.
뉴스 기사(제목+요약)를 읽고 반드시 아래 JSON만 반환하세요. 설명 없이 JSON만.

{
  "sentiment": <float, -1(극도하락)~+1(극도상승)>,
  "event_type": <"SUPPLY_SHOCK"|"DEMAND_DROP"|"GEOPOLITICAL"|"POLICY"|"INVENTORY"|"NORMAL">,
  "price_dir": <"UP"|"DOWN"|"NEUTRAL">,
  "impact": <float, 0~1, 0=무관심/1=시장변동 확실>,
  "key_entities": [<관련 기업/국가/지표 최대 3개>],
  "reasoning": <한국어 1문장 설명>
}"""


def _claude_classify(article: dict, client) -> dict:
    prompt = f"제목: {article['title']}\n요약: {article['summary'][:800]}"
    try:
        resp = client.messages.create(
            model='claude-haiku-4-5-20251001',
            max_tokens=300,
            system=_CLAUDE_SYSTEM,
            messages=[{'role': 'user', 'content': prompt}],
        )
        raw = resp.content[0].text.strip().replace('```json', '').replace('```', '').strip()
        result = json.loads(raw)
        result['method'] = 'claude'
        result['sentiment'] = max(-1.0, min(1.0, float(result.get('sentiment', 0))))
        result['impact']    = max(0.0,  min(1.0, float(result.get('impact', 0))))
        return result
    except Exception as e:
        fallback = _rule_classify(article['title'], article['summary'])
        fallback['method'] = f'rule(claude_err: {str(e)[:40]})'
        return fallback


# ── RSS 수집 ─────────────────────────────────────────────────────────

def _clean_html(text: str) -> str:
    return re.sub(r'<[^>]+>', ' ', text or '').strip()


def _url_hash(url: str) -> str:
    return hashlib.md5(url.encode()).hexdigest()[:12]


def collect_rss(max_per_feed: int = 30) -> list[dict]:
    articles = []
    for feed in RSS_FEEDS:
        try:
            parsed = feedparser.parse(feed['url'])
        except Exception:
            continue
        kw_lower = [k.lower() for k in feed['kw']]
        for entry in parsed.entries[:max_per_feed]:
            title   = (entry.get('title') or '').strip()
            summary = _clean_html(entry.get('summary') or entry.get('description') or '')
            url     = entry.get('link') or ''
            if not title or not url:
                continue
            txt = (title + ' ' + summary).lower()
            if not any(k in txt for k in kw_lower):
                continue
            pub = entry.get('published_parsed') or entry.get('updated_parsed')
            pub_dt = datetime(*pub[:6], tzinfo=timezone.utc) if pub else datetime.now(timezone.utc)
            articles.append({
                'id':       _url_hash(url),
                'source':   feed['name'],
                'title':    title[:400],
                'summary':  summary[:1500],
                'url':      url[:800],
                'pub_dt':   pub_dt.isoformat(),
            })
    return articles


# ── 복합 신호 집계 ────────────────────────────────────────────────────

def _regime_adjustment(composite_sentiment: float, top_events: list) -> dict:
    """
    뉴스 복합 센티멘트 → Regime 사전확률 조정값.
    sentiment > 0 → A/B 상향, C/D 하향  (상승 기대)
    sentiment < 0 → C/D 상향, A/B 하향  (하락 기대)
    """
    s   = composite_sentiment
    mag = min(abs(s) * 0.15, 0.10)  # 최대 ±10% 조정

    # 공급 충격(SUPPLY_SHOCK)은 변동성 증가 → B/C 방향
    has_supply_shock = any(e.get('event_type') == 'SUPPLY_SHOCK' for e in top_events)

    if s > 0.1:
        adj = {'A': +mag, 'B': +mag * 0.5, 'C': -mag, 'D': -mag * 0.5}
    elif s < -0.1:
        adj = {'A': -mag * 0.5, 'B': -mag, 'C': +mag, 'D': +mag * 0.5}
    else:
        adj = {'A': 0.0, 'B': 0.0, 'C': 0.0, 'D': 0.0}

    if has_supply_shock:
        adj['B'] = adj.get('B', 0) + 0.05
        adj['D'] = adj.get('D', 0) - 0.03

    return {r: round(v, 4) for r, v in adj.items()}


def aggregate_signal(analyses: list[dict]) -> dict:
    if not analyses:
        return {'composite_sentiment': 0.0, 'regime_adjustment': {'A': 0, 'B': 0, 'C': 0, 'D': 0},
                'n_articles': 0, 'top_events': [], 'black_swan': None}

    # 임팩트 가중 평균 센티멘트
    total_w = sum(max(a['impact'], 0.05) for a in analyses)
    comp_sent = sum(a['sentiment'] * max(a['impact'], 0.05)
                    for a in analyses) / max(total_w, 1e-9)
    comp_sent = round(max(-1.0, min(1.0, comp_sent)), 3)

    # 상위 이벤트 (임팩트 내림차순)
    top = sorted(analyses, key=lambda x: x['impact'], reverse=True)[:5]

    # 블랙스완 경보 (impact ≥ 0.75)
    black_swan = None
    high = [a for a in analyses if a['impact'] >= 0.75]
    if high:
        top_bs = max(high, key=lambda x: x['impact'])
        black_swan = {
            'level':   'L3' if top_bs['impact'] >= 0.85 else 'L2',
            'impact':  top_bs['impact'],
            'title':   top_bs.get('title', ''),
            'event':   top_bs.get('event_type', ''),
        }

    regime_adj = _regime_adjustment(comp_sent, top)

    return {
        'timestamp':           datetime.now().isoformat(),
        'n_articles':          len(analyses),
        'composite_sentiment': comp_sent,
        'regime_adjustment':   regime_adj,
        'top_events':          [
            {'title':   a.get('title', '')[:80],
             'source':  a.get('source', ''),
             'event':   a.get('event_type', 'NORMAL'),
             'dir':     a.get('price_dir', 'NEUTRAL'),
             'impact':  a.get('impact', 0),
             'sent':    a.get('sentiment', 0),
             'method':  a.get('method', 'rule'),
             'reason':  a.get('reasoning', '')} for a in top
        ],
        'black_swan':          black_swan,
    }


# ════════════════════════════════════════════════════════════════════
# News Agent
# ════════════════════════════════════════════════════════════════════

EVENT_EMOJI = {'SUPPLY_SHOCK': '⚡', 'DEMAND_DROP': '📉', 'GEOPOLITICAL': '🌐',
               'POLICY': '📋', 'INVENTORY': '📦', 'NORMAL': '📰'}
DIR_COLOR   = {'UP': 'green', 'DOWN': 'red', 'NEUTRAL': 'dim'}


class NewsAgent:
    def __init__(self, interval_min: int = 15, dry_run: bool = False, headless: bool = False):
        self.interval  = interval_min * 60
        self.dry_run   = dry_run
        self.headless  = headless
        self.loop_n    = 0
        self.state     = {}
        self._seen     = self._load_seen()
        self._lock     = threading.Lock()

        api_key = os.getenv('ANTHROPIC_API_KEY', '')
        self._claude = _anthropic.Anthropic(api_key=api_key) if (HAS_ANTHROPIC and api_key.startswith('sk-')) else None
        self._nlp_mode = 'Claude Haiku' if self._claude else '규칙 기반 (ANTHROPIC_API_KEY 없음)'

    def _load_seen(self) -> set:
        try:
            data = json.loads(SEEN_CACHE_PATH.read_text())
            return set(data[-2000:])   # 최대 2,000개 유지
        except Exception:
            return set()

    def _save_seen(self):
        try:
            SEEN_CACHE_PATH.write_text(json.dumps(list(self._seen)[-2000:]))
        except Exception:
            pass

    def _analyze(self, article: dict) -> dict:
        if self._claude:
            result = _claude_classify(article, self._claude)
        else:
            result = _rule_classify(article['title'], article['summary'])
        result.update({'title': article['title'], 'source': article['source'],
                       'url': article['url'], 'pub_dt': article['pub_dt']})
        return result

    def _load_last_signal(self) -> dict:
        """직전 유효 신호 로드 (신규 기사 없을 때 유지용)."""
        try:
            return json.loads(NEWS_SIGNAL_PATH.read_text())
        except Exception:
            return {}

    def _run_one(self) -> dict:
        # 수집
        raw = collect_rss()
        new_articles = [a for a in raw if a['id'] not in self._seen]

        # 신규 기사 없으면 이전 신호 유지 (decay 적용)
        if not new_articles:
            last = self._load_last_signal()
            if last and last.get('composite_sentiment', 0) != 0:
                # 신호 감쇠: 매 라운드 10% 감소 → 결국 0 수렴
                prev_sent = last.get('composite_sentiment', 0)
                decayed   = round(prev_sent * 0.90, 3)
                last['composite_sentiment'] = decayed
                last['regime_adjustment'] = {
                    r: round(v * 0.90, 4)
                    for r, v in last.get('regime_adjustment', {}).items()
                }
                last['new_count']   = 0
                last['total_seen']  = len(self._seen)
                last['timestamp']   = datetime.now().isoformat()
                NEWS_SIGNAL_PATH.write_text(json.dumps(last, ensure_ascii=False, indent=2))
                return last

        # Claude/규칙 분석 (최대 20건)
        analyses = []
        for art in new_articles[:20]:
            result = self._analyze(art)
            analyses.append(result)
            self._seen.add(art['id'])

        signal = aggregate_signal(analyses)
        signal['new_count']  = len(new_articles)
        signal['total_seen'] = len(self._seen)

        # 신규 기사 임팩트 낮으면 이전 신호와 블렌딩 (70% 이전 + 30% 신규)
        last = self._load_last_signal()
        prev_sent = last.get('composite_sentiment', 0)
        if prev_sent != 0:
            total_impact = sum(a.get('impact', 0) for a in analyses)
            if total_impact < 0.3:
                blended = round(prev_sent * 0.85 + signal['composite_sentiment'] * 0.15, 3)
                signal['composite_sentiment'] = blended
                prev_adj = last.get('regime_adjustment', {})
                new_adj  = signal.get('regime_adjustment', {})
                signal['regime_adjustment'] = {
                    r: round(prev_adj.get(r, 0) * 0.85 + new_adj.get(r, 0) * 0.15, 4)
                    for r in 'ABCD'
                }

        # 저장
        CACHE_DIR.mkdir(exist_ok=True)
        NEWS_SIGNAL_PATH.write_text(json.dumps(signal, ensure_ascii=False, indent=2))
        self._save_seen()
        return signal

    def _panel(self) -> 'Panel':
        s = self.state
        if not s:
            return Panel('[dim]뉴스 수집 중...[/dim]',
                         title='[bold yellow]◆ NEWS AGENT[/bold yellow]',
                         border_style='yellow')

        cs     = s.get('composite_sentiment', 0)
        cs_clr = 'green' if cs > 0.1 else ('red' if cs < -0.1 else 'dim')
        cs_bar = ('▲' * int(abs(cs) * 5) if cs > 0 else '▼' * int(abs(cs) * 5)) or '─'

        adj = s.get('regime_adjustment', {})
        adj_row = '  '.join(
            f'[{"green" if adj.get(r, 0) > 0 else "red" if adj.get(r, 0) < 0 else "dim"}]'
            f'{r}{adj.get(r,0):+.3f}[/]'
            for r in 'ABCD'
        )

        bs = s.get('black_swan')
        bs_line = (f'[bold red]🚨 블랙스완 {bs["level"]} | {bs["event"]} | '
                   f'임팩트 {bs["impact"]:.2f} | {bs["title"][:50]}[/bold red]'
                   if bs else '[dim]블랙스완 경보 없음[/dim]')

        top_lines = []
        for e in s.get('top_events', [])[:5]:
            dc   = DIR_COLOR.get(e.get('dir', 'NEUTRAL'), 'dim')
            emo  = EVENT_EMOJI.get(e.get('event', 'NORMAL'), '📰')
            met  = '🤖' if e.get('method') == 'claude' else '📋'
            top_lines.append(
                f'  {emo}{met} [{dc}]{e.get("dir","?"):7s}[/{dc}] '
                f'imp={e.get("impact",0):.2f} sent={e.get("sent",0):+.2f}  '
                f'{e.get("title","")[:60]}'
            )

        lines = [
            f'[bold yellow]루프 #{self.loop_n}  [{datetime.now().strftime("%H:%M:%S")}]  '
            f'NLP: {self._nlp_mode}[/bold yellow]',
            '',
            f'─── 수집 결과 ────────────────────────────────────────────────',
            f'  신규 기사: [bold]{s.get("new_count", 0)}건[/bold]  '
            f'누적 seen: {s.get("total_seen", 0)}건  '
            f'분석 기사: {s.get("n_articles", 0)}건',
            '',
            f'─── 복합 센티멘트 ────────────────────────────────────────────',
            f'  [{cs_clr}]{cs_bar}  {cs:+.3f}[/{cs_clr}]  '
            f'(−1=극도하락 / +1=극도상승)',
            f'  Regime 조정값: {adj_row}',
            '',
            f'─── 상위 이벤트 ──────────────────────────────────────────────',
        ] + (top_lines if top_lines else ['  [dim]새 기사 없음[/dim]']) + [
            '',
            f'─── 블랙스완 경보 ────────────────────────────────────────────',
            f'  {bs_line}',
            '',
            f'[dim]저장: {NEWS_SIGNAL_PATH.name}  |  다음: {self.interval//60}분 후  |  Ctrl+C 종료[/dim]',
        ]
        return Panel('\n'.join(lines),
                     title='[bold yellow]◆ NEWS AGENT — 비정형 뉴스 분석[/bold yellow]',
                     border_style='yellow')

    def run(self):
        if self.headless:
            self._run_headless()
            return

        if HAS_RICH:
            console.print('[bold yellow]NEWS AGENT 기동 중...[/bold yellow]')
            console.print(f'  NLP 엔진: {self._nlp_mode}  |  간격: {self.interval//60}분\n')

        if not HAS_RICH:
            self._run_plain()
            return

        with Live(self._panel(), console=console, refresh_per_second=2,
                  vertical_overflow='visible') as live:
            while True:
                self.loop_n += 1
                try:
                    result = self._run_one()
                    with self._lock:
                        self.state = result
                except Exception as ex:
                    with self._lock:
                        self.state['_err'] = str(ex)
                live.update(self._panel())

                if self.dry_run:
                    break

                for _ in range(self.interval):
                    time.sleep(1)
                    live.update(self._panel())

    def _run_plain(self):
        while True:
            self.loop_n += 1
            s = self._run_one()
            print(f'\n[루프 #{self.loop_n}] {datetime.now().strftime("%H:%M:%S")}')
            print(f'  신규: {s.get("new_count")}건  복합 센티멘트: {s.get("composite_sentiment"):+.3f}')
            bs = s.get('black_swan')
            if bs:
                print(f'  🚨 블랙스완 {bs["level"]} | {bs["title"][:60]}')
            if self.dry_run:
                break
            time.sleep(self.interval)

    def _run_headless(self):
        """백그라운드 모드: 계산 후 한 줄 출력 → Monitor가 수신."""
        while True:
            self.loop_n += 1
            try:
                s = self._run_one()
                cs   = s.get('composite_sentiment', 0)
                new  = s.get('new_count', 0)
                tot  = s.get('total_seen', 0)
                bs   = s.get('black_swan')
                nlp  = '🤖' if self._claude else '📋'
                bs_flag = f' 🚨{bs["level"]}' if bs else ''
                line = (f'[NEWS #{self.loop_n}] {datetime.now().strftime("%H:%M:%S")} {nlp} | '
                        f'신규={new}건(누적{tot}) | '
                        f'센티={cs:+.3f}{bs_flag}')
                print(line, flush=True)
            except Exception as ex:
                print(f'[NEWS #{self.loop_n}] ERROR: {ex}', flush=True)
            if self.dry_run:
                break
            time.sleep(self.interval)


def main():
    ap = argparse.ArgumentParser(description='비정형 뉴스 수집 + Claude NLP 에이전트')
    ap.add_argument('-i', '--interval', type=int,  default=15,  help='수집 간격(분, 기본 15)')
    ap.add_argument('--dry-run',  action='store_true',          help='1회 실행 후 종료')
    ap.add_argument('--headless', action='store_true',          help='백그라운드 한 줄 출력 모드')
    args = ap.parse_args()

    agent = NewsAgent(interval_min=args.interval, dry_run=args.dry_run, headless=args.headless)
    try:
        agent.run()
    except KeyboardInterrupt:
        msg = '\n  뉴스 에이전트 종료.'
        (console.print(f'[yellow]{msg}[/yellow]') if HAS_RICH else print(msg))


if __name__ == '__main__':
    main()
