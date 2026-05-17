// ── 날짜 유틸 ────────────────────────────────────────────────────
function today() { return new Date().toISOString().slice(0, 10); }
function fmt(d)  { return (d || '').replace(/-/g, '.'); }

// 초기 날짜 세팅
(function () {
  const inp = document.getElementById('refDate');
  inp.value = today();
  inp.max   = today();
})();

// ── 상태 ─────────────────────────────────────────────────────────
let S = null;

// ── 분석 실행 ────────────────────────────────────────────────────
async function runAnalysis() {
  const date = document.getElementById('refDate').value || today();
  const btn  = document.getElementById('runBtn');
  const pw   = document.getElementById('pw');
  const pf   = document.getElementById('pf');

  document.getElementById('placeholder').style.display = 'none';
  document.getElementById('main').style.display        = 'none';
  document.getElementById('loading').style.display     = 'block';
  document.getElementById('h-sub').textContent =
    fmt(date) + ' 기준으로 분석합니다 · FRED PNICKUSDM';

  btn.textContent  = '로드 중...';
  btn.className    = 'run-btn loading';
  pw.style.display = 'block';
  pf.style.width   = '30%';

  try {
    pf.style.width = '70%';
    const res = await fetch(`/api/snapshot?date=${date}`);
    pf.style.width = '100%';

    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.message || `HTTP ${res.status}`);
    }

    S = await res.json();

    pw.style.display                             = 'none';
    document.getElementById('loading').style.display = 'none';
    document.getElementById('main').style.display   = 'block';
    btn.textContent = '재분석';
    btn.className   = 'run-btn done';

    renderAll();
  } catch (e) {
    pw.style.display                                 = 'none';
    document.getElementById('loading').style.display = 'none';
    document.getElementById('placeholder').style.display = 'block';
    document.getElementById('placeholder').innerHTML = `
      <div class="icon">⚠</div>
      <p style="color:var(--danger)">${e.message}</p>
      <p style="margin-top:8px;font-size:12px">터미널에서 <strong>python3 server.py</strong> 를 실행했는지 확인하세요</p>
    `;
    btn.textContent = '분석';
    btn.className   = 'run-btn';
  }
}

// ── 전체 렌더 ─────────────────────────────────────────────────────
function renderAll() {
  renderB();
  renderC();
  renderD();
  renderE();
  renderF();
}

// ── B: 오늘의 한 줄 진단 ─────────────────────────────────────────
function renderB() {
  const card = document.getElementById('sec-b');
  const st   = S.state;

  card.className = 'card read-card fade';
  if (st.vol_state === '시끄럽다') {
    card.classList.add('alert');
  } else if (st.vol_state === '잠잠하다') {
    card.classList.add('quiet');
  } else if (st.price_state === '싸다') {
    card.classList.add('cheap');
  }

  const concClass = st.vol_state === '시끄럽다' ? ' alert'
    : st.price_state === '비싸다' ? ' alert' : '';

  card.innerHTML = `
    <div class="read-headline">${S.headline}</div>
    <div class="read-line">${S.narrative.line1}</div>
    <div class="read-line">${S.narrative.line2}</div>
    <div class="read-conclusion${concClass}">${S.narrative.line3}</div>
  `;
}

// ── C: 상태 카드 3개 ─────────────────────────────────────────────
function renderC() {
  const st = S.state;

  const priceColor = st.price_state === '비싸다' ? 'var(--warn)'
    : st.price_state === '싸다'   ? 'var(--accent)' : 'var(--text)';
  const volColor   = st.vol_state === '시끄럽다' ? 'var(--warn)'
    : st.vol_state === '잠잠하다' ? 'var(--green)' : 'var(--text)';
  const trendColor = st.trend_state === '상승' ? 'var(--green)'
    : st.trend_state === '하락'  ? 'var(--danger)' : 'var(--text2)';
  const trendIcon  = st.trend_state === '상승' ? '↑ ' : st.trend_state === '하락' ? '↓ ' : '→ ';

  document.getElementById('sec-c').innerHTML = `
    <div class="state-card">
      <div class="sc-label"><span class="dot dot-derived"></span>가격</div>
      <div class="sc-val" style="color:${priceColor}">${st.price_card}</div>
      <div class="sc-cap">60일 평균 대비</div>
    </div>
    <div class="state-card">
      <div class="sc-label"><span class="dot dot-derived"></span>변동성</div>
      <div class="sc-val" style="color:${volColor}">${st.vol_card}</div>
      <div class="sc-cap">5년 중앙값 대비</div>
    </div>
    <div class="state-card">
      <div class="sc-label"><span class="dot dot-derived"></span>추세</div>
      <div class="sc-val" style="color:${trendColor}">${trendIcon}${st.trend_state}</div>
      <div class="sc-cap">MA60 vs MA250</div>
    </div>
  `;
}

// ── D: 가격 이력 차트 ────────────────────────────────────────────
function renderD() {
  const h  = S.history;
  const W  = Math.min(window.innerWidth - 64, 420);
  const H  = 175;

  const prices = h.prices;
  const ma60   = h.ma60;
  const ma250  = h.ma250;
  const n      = prices.length;

  const allVals = [...prices,
    ...ma60.filter(v => v != null),
    ...ma250.filter(v => v != null)];
  const minV = Math.min(...allVals);
  const maxV = Math.max(...allVals);
  const rng  = maxV - minV || 1;

  const sx = i => (i / (n - 1 || 1)) * (W - 24) + 12;
  const sy = v => H - 26 - ((v - minV) / rng) * (H - 48);

  const pts = prices.map((p, i) => `${sx(i)},${sy(p)}`).join(' ');
  const area = `12,${H - 26} ${pts} ${sx(n - 1)},${H - 26}`;

  // MA60 path
  let path60 = '';
  ma60.forEach((v, i) => {
    if (v == null) return;
    path60 += (path60 ? 'L' : 'M') + `${sx(i)},${sy(v)} `;
  });

  // MA250 path
  let path250 = '';
  ma250.forEach((v, i) => {
    if (v == null) return;
    path250 += (path250 ? 'L' : 'M') + `${sx(i)},${sy(v)} `;
  });

  // Y labels
  const yLabels = [minV, (minV + maxV) / 2, maxV].map(v =>
    `<text x="4" y="${sy(v) + 4}" fill="#5A6B7A" font-size="9">$${(v / 1000).toFixed(0)}k</text>`
  ).join('');

  // Current price dot
  const curX = sx(n - 1);
  const curY = sy(prices[n - 1]);

  const svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:${H}px">
    <defs>
      <linearGradient id="pg" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="#4DA6FF" stop-opacity=".18"/>
        <stop offset="100%" stop-color="#4DA6FF" stop-opacity="0"/>
      </linearGradient>
    </defs>
    ${yLabels}
    <polygon points="${area}" fill="url(#pg)"/>
    <polyline points="${pts}" fill="none" stroke="#4DA6FF" stroke-width="1.8"/>
    ${path60  ? `<path d="${path60}"  fill="none" stroke="#2BCBA0" stroke-width="1.5"/>` : ''}
    ${path250 ? `<path d="${path250}" fill="none" stroke="#F5A524" stroke-width="1.2" stroke-dasharray="4,3"/>` : ''}
    <circle cx="${curX}" cy="${curY}" r="3.5" fill="#4DA6FF"/>
    <text x="${sx(0)}"   y="${H - 10}" fill="#5A6B7A" font-size="9" text-anchor="start">${h.dates[0]?.slice(0, 7) || ''}</text>
    <text x="${sx(n - 1)}" y="${H - 10}" fill="#5A6B7A" font-size="9" text-anchor="end">${h.dates[n - 1]?.slice(0, 7) || ''}</text>
  </svg>`;

  document.getElementById('chart-svg').innerHTML = svg;
}

// ── E: 경험적 분포 ────────────────────────────────────────────────
function renderE() {
  const ed = S.empirical_distribution;
  const el = document.getElementById('dist-content');

  if (!ed || ed.n_matches < 5) {
    el.innerHTML = `
      <div class="dist-intro">과거 비슷한 구간이 충분하지 않습니다 (<strong>${ed?.n_matches || 0}건</strong>).</div>
      <div class="dist-no-data">
        매칭 기준: 60일 괴리율 ±3%p, 변동성 비율 ±20%<br>
        이 기준을 만족하는 과거 구간이 5건 미만이면 통계적 결론을 내기 어렵습니다.
      </div>`;
    return;
  }

  const pr = ed.pct_returns;
  const col = v => v >= 0 ? 'var(--green)' : 'var(--danger)';
  const pf  = v => `${v >= 0 ? '+' : ''}${(v * 100).toFixed(1)}%`;

  const pts = [
    { k: 'p10', label: 'P10', sub: '비관' },
    { k: 'p25', label: 'P25', sub: ''     },
    { k: 'p50', label: 'P50', sub: '중앙' },
    { k: 'p75', label: 'P75', sub: ''     },
    { k: 'p90', label: 'P90', sub: '낙관' },
  ];

  el.innerHTML = `
    <div class="dist-intro">
      과거 비슷한 구간 <strong>${ed.n_matches}건</strong>에서,
      21일 뒤 가격은 이렇게 움직였습니다.
    </div>
    <div class="dist-row">
      ${pts.map(({ k, label, sub }) => {
        const v = pr[k];
        const isMid = k === 'p50';
        return `<div class="dist-pt${isMid ? ' mid' : ''}">
          <div class="dist-pt-val" style="color:${col(v)}">${pf(v)}</div>
          <div class="dist-pt-lbl">${label}${sub ? '<br>' + sub : ''}</div>
        </div>`;
      }).join('')}
    </div>
    <div class="dist-cap">
      현재 가격 대비 % 변화 · 매칭 기간 1996~현재<br>
      매칭 기준: 60일 괴리율 ±3%p, 변동성 비율 ±20% · 자기 자신 90일 내 제외
    </div>`;
}

// ── F: 체크리스트 ─────────────────────────────────────────────────
function renderF() {
  const ul = document.getElementById('checklist');
  ul.innerHTML = S.checklist.map((item, i) => `
    <li class="${item.emphasized ? 'emph' : ''}">
      <input type="checkbox" class="check-box" id="chk${i}">
      <label for="chk${i}">${item.text}</label>
    </li>`).join('');
}

// ── 서비스워커 ───────────────────────────────────────────────────
if ('serviceWorker' in navigator) navigator.serviceWorker.register('sw.js').catch(() => {});
