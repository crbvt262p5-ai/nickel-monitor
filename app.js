// ── 날짜 유틸 ────────────────────────────────────────────────────
function today() { return new Date().toISOString().slice(0, 10); }
function fmt(d)  { return (d || '').replace(/-/g, '.'); }

// ── 초기화 ─────────────────────────────────────────────────────
(function init() {
  const inp = document.getElementById('refDate');
  inp.value = today();
  inp.max   = today();
  loadInputs();
})();

// ── 상태 ─────────────────────────────────────────────────────────
let S   = null;   // snapshot
let SIM = null;   // simulation result
let DEC = null;   // decision result
let activeTab = 1;

// ── 탭 전환 ──────────────────────────────────────────────────────
function switchTab(n) {
  activeTab = n;
  [1, 2, 3].forEach(i => {
    document.getElementById('tab-btn-' + i).classList.toggle('active', i === n);
    document.getElementById('panel-' + i).classList.toggle('active', i === n);
  });
}

// ── 입력값 패널 ───────────────────────────────────────────────────
function toggleInputPanel() {
  const panel  = document.getElementById('inp-panel');
  const toggle = document.getElementById('inpToggle');
  const open   = panel.classList.toggle('open');
  toggle.classList.toggle('open', open);
}

// ── localStorage 입력값 ───────────────────────────────────────────
const INP_FIELDS = {
  'inp-target-price':      'target_price',
  'inp-monthly-volume':    'monthly_volume_mt',
  'inp-current-inventory': 'current_inventory_mt',
  'inp-sales-plan':        'sales_plan_mt',
  'inp-fx-krw':            'fx_krw_usd',
  'inp-lead-time':         'lead_time_days',
};

function saveInputs() {
  const obj = {};
  Object.entries(INP_FIELDS).forEach(([id, key]) => {
    obj[key] = document.getElementById(id).value;
  });
  localStorage.setItem('nickel_inputs', JSON.stringify(obj));
}

function loadInputs() {
  try {
    const saved = JSON.parse(localStorage.getItem('nickel_inputs') || '{}');
    Object.entries(INP_FIELDS).forEach(([id, key]) => {
      if (saved[key] != null && saved[key] !== '') {
        document.getElementById(id).value = saved[key];
      }
    });
  } catch (_) {}
}

function getUserInputs() {
  const obj = {};
  Object.entries(INP_FIELDS).forEach(([id, key]) => {
    const v = document.getElementById(id).value;
    if (v !== '') obj[key] = parseFloat(v);
  });
  // fx fallback
  if (!obj.fx_krw_usd) obj.fx_krw_usd = 1380;
  return obj;
}

// ── 분석 실행 ────────────────────────────────────────────────────
async function runAnalysis() {
  const date = document.getElementById('refDate').value || today();
  const btn  = document.getElementById('runBtn');
  const pw   = document.getElementById('pw');
  const pf   = document.getElementById('pf');

  document.getElementById('placeholder').style.display = 'none';
  document.getElementById('main').style.display        = 'none';
  document.getElementById('loading').style.display     = 'block';
  document.getElementById('h-sub').textContent         = fmt(date) + ' 기준 분석 중...';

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
    SIM = null;
    DEC = null;

    pw.style.display                                   = 'none';
    document.getElementById('loading').style.display  = 'none';
    document.getElementById('main').style.display     = 'block';
    document.getElementById('sim-placeholder').style.display = 'none';
    document.getElementById('sim-main').style.display        = 'block';
    document.getElementById('rep-placeholder').style.display = 'none';
    document.getElementById('rep-main').style.display        = 'block';
    document.getElementById('sim-results').style.display     = 'none';

    btn.textContent = '재분석';
    btn.className   = 'run-btn done';
    document.getElementById('h-sub').textContent = fmt(date) + ' 기준 분석 완료';

    renderAll();
  } catch (e) {
    pw.style.display                                        = 'none';
    document.getElementById('loading').style.display       = 'none';
    document.getElementById('placeholder').style.display   = 'block';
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
  renderShiftBanner();
  renderB();
  renderC();
  renderDrivers();
  renderE();
  renderD();
  renderF();
  renderSimSliders();
  renderReport();
}

// ── Regime shift banner ───────────────────────────────────────────
function renderShiftBanner() {
  const banner = document.getElementById('shift-banner');
  const alert  = S.regime_shift_alert;
  if (alert && alert.active) {
    banner.style.display = 'block';
    const kl = alert.kl_7d != null ? ` · KL=${alert.kl_7d}` : '';
    banner.textContent = `⚡ 국면 전환 신호 감지 — Surprise ${alert.surprise_score} (임계 ${alert.threshold_95pct})${kl} · 포지션 확대 전 재확인 권고`;
  } else {
    banner.style.display = 'none';
  }
}

// ── B: 오늘의 한 줄 진단 ─────────────────────────────────────────
function renderB() {
  const card = document.getElementById('sec-b');
  const st   = S.state;
  const rg   = S.regime;
  const re   = S.regime_explanation;

  card.className = 'card read-card fade';
  if (st.vol_state === '시끄럽다')      card.classList.add('alert');
  else if (st.vol_state === '잠잠하다') card.classList.add('quiet');
  else if (st.price_state === '싸다')   card.classList.add('cheap');

  const concClass = st.vol_state === '시끄럽다' ? ' alert'
    : st.price_state === '비싸다' ? ' alert' : '';

  const REGIME_PROC = { A:'매입 적기', B:'고점 주의', C:'관망', D:'바닥 신호' };
  const regimeBadge = rg ? `
    <div class="regime-badge regime-${rg.current}" style="min-width:52px">
      <span class="regime-letter">${rg.current}</span>
      <span class="regime-pct">${Math.round((rg.probs_filtered || rg.probs)[rg.current] * 100)}%</span>
      <span style="font-size:9px;font-weight:600;margin-top:1px">${REGIME_PROC[rg.current] || ''}</span>
    </div>` : '';

  // XAI driver bars (top 3 from regime_explanation)
  const drivers = re && re.drivers && re.drivers.length ? re.drivers : [];
  const driverBars = drivers.length ? `
    <div class="driver-bars">
      ${drivers.map(d => `
        <div class="driver-bar-row">
          <span class="driver-label">${d.variable}</span>
          <div class="driver-bar-track">
            <div class="driver-bar-fill" style="width:${Math.round(d.contribution * 100)}%"></div>
          </div>
          <span class="driver-val">${d.value}</span>
        </div>`).join('')}
    </div>` : '';

  // Regime transition forecast
  const REGIME_COLORS = { A:'var(--green)', B:'var(--warn)', C:'var(--danger)', D:'var(--accent)' };
  const trans21 = rg && rg.transition_21 ? rg.transition_21 : null;
  const curRun  = rg ? rg.current_run_days : null;
  const avgDur  = rg ? rg.avg_duration_days : null;

  let transHtml = '';
  if (trans21 && rg) {
    const rows = ['A','B','C','D'].map(r => {
      const pct  = Math.round((trans21[r] || 0) * 100);
      const stay = r === rg.current;
      const tag  = stay ? ' <span style="font-size:9px;color:var(--text2)">(유지)</span>'
                        : pct >= 20 ? ' <span style="font-size:9px;color:var(--warn)">⚠</span>' : '';
      return `
        <div class="trans-row">
          <span class="regime-mini regime-${r}">${r}</span>
          <span style="font-size:10px;color:var(--text2);flex:0 0 54px">${REGIME_PROC[r]}</span>
          <div class="trans-bar-track">
            <div class="trans-bar-fill" style="width:${pct}%;background:${REGIME_COLORS[r]}"></div>
          </div>
          <span class="trans-pct">${pct}%${tag}</span>
        </div>`;
    }).join('');

    const durStr = (curRun && avgDur)
      ? `현재 Regime <strong>${rg.current}</strong> 지속 <strong>${curRun}일</strong> · 역사 평균 ${avgDur}일`
      : curRun ? `현재 Regime <strong>${rg.current}</strong> 지속 <strong>${curRun}일</strong>` : '';

    transHtml = `
      <div class="trans-section">
        <div class="trans-title">21일 후 국면 전환 전망 (경험적 마르코프)</div>
        ${rows}
        ${durStr ? `<div class="trans-dur">${durStr}</div>` : ''}
      </div>`;
  }

  card.innerHTML = `
    <div class="read-headline-row">
      <div class="read-headline">${S.headline}</div>
      ${regimeBadge}
    </div>
    <div class="read-line">${S.narrative.line1}</div>
    <div class="read-line">${S.narrative.line2}</div>
    <div class="read-conclusion${concClass}">${S.narrative.line3}</div>
    ${driverBars}
    ${transHtml}
  `;
}

// ── C: 상태 카드 ─────────────────────────────────────────────────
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
      <div class="sc-label"><span class="dot dot-derived"></span>시장 불안정도</div>
      <div class="sc-val" style="color:${volColor}">${st.vol_card}</div>
      <div class="sc-cap">5년 중앙값 대비</div>
    </div>
    <div class="state-card">
      <div class="sc-label"><span class="dot dot-derived"></span>추세</div>
      <div class="sc-val" style="color:${trendColor}">${trendIcon}${st.trend_state}</div>
      <div class="sc-cap">60일 추세선 방향</div>
    </div>
  `;
}

// ── Price Drivers ────────────────────────────────────────────────
function renderDrivers() {
  const el = document.getElementById('drivers-list');
  const pd = S.price_drivers;
  if (!pd || !pd.length) {
    el.innerHTML = '<div class="dist-no-data">변동 원인 데이터가 없습니다.</div>';
    return;
  }

  const DIR_LABELS = { up: '상승 압력', down: '하락 압력', risk: '리스크', neutral: '중립' };
  const DIR_COLORS = {
    up:      '#1a8a6e',
    down:    '#b5292d',
    risk:    '#b37a00',
    neutral: 'var(--text2)',
  };
  const BAR_COLORS = {
    up:      'var(--green)',
    down:    'var(--danger)',
    risk:    'var(--warn)',
    neutral: 'var(--border)',
  };

  el.innerHTML = pd.map(d => {
    const barW  = Math.round(Math.min(d.magnitude, 1) * 100);
    return `
      <div class="driver-item">
        <div class="driver-header">
          <span class="driver-name">${d.label}</span>
          <span class="driver-dir ${d.direction}" style="color:${DIR_COLORS[d.direction]}">
            ${DIR_LABELS[d.direction] || d.direction}
          </span>
        </div>
        <div class="driver-desc">${d.description}</div>
        <div class="driver-mag-bar">
          <div class="driver-mag-fill" style="width:${barW}%;background:${BAR_COLORS[d.direction]}"></div>
        </div>
      </div>`;
  }).join('');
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

  const allVals = [...prices, ...ma60.filter(v => v != null), ...ma250.filter(v => v != null)];
  const minV = Math.min(...allVals);
  const maxV = Math.max(...allVals);
  const rng  = maxV - minV || 1;

  const sx = i => (i / (n - 1 || 1)) * (W - 24) + 12;
  const sy = v => H - 26 - ((v - minV) / rng) * (H - 48);

  const pts  = prices.map((p, i) => `${sx(i)},${sy(p)}`).join(' ');
  const area = `12,${H - 26} ${pts} ${sx(n - 1)},${H - 26}`;

  let path60 = '';
  ma60.forEach((v, i) => {
    if (v == null) return;
    path60 += (path60 ? 'L' : 'M') + `${sx(i)},${sy(v)} `;
  });

  let path250 = '';
  ma250.forEach((v, i) => {
    if (v == null) return;
    path250 += (path250 ? 'L' : 'M') + `${sx(i)},${sy(v)} `;
  });

  const yLabels = [minV, (minV + maxV) / 2, maxV].map(v =>
    `<text x="4" y="${sy(v) + 4}" fill="#5A6B7A" font-size="9">$${(v / 1000).toFixed(0)}k</text>`
  ).join('');

  const curX = sx(n - 1);
  const curY = sy(prices[n - 1]);

  document.getElementById('chart-svg').innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:${H}px">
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
      <text x="${sx(0)}"     y="${H-10}" fill="#5A6B7A" font-size="9" text-anchor="start">${h.dates[0]?.slice(0,7)||''}</text>
      <text x="${sx(n-1)}"   y="${H-10}" fill="#5A6B7A" font-size="9" text-anchor="end">${h.dates[n-1]?.slice(0,7)||''}</text>
    </svg>`;
}

// ── E: 예측 분포 ─────────────────────────────────────────────────
function renderE() {
  const fc = S.forecast;
  const ed = S.empirical_distribution;
  const el = document.getElementById('dist-content');
  const col = v => v >= 0 ? 'var(--green)' : 'var(--danger)';
  const pf  = v => `${v >= 0 ? '+' : ''}${(v * 100).toFixed(1)}%`;

  // Prefer expert forecast; fallback to empirical
  function forecastPanel(fd, label) {
    if (fd && fd.p10 != null) {
      const price = S.price?.value || S.procurement?.price_now_usd || 0;
      const p50   = fd.price_p50_usd || Math.round(price * (1 + (fd.p50 || 0)));
      const p10p  = fd.p10 || 0;
      const p90p  = fd.p90 || 0;
      const p50p  = fd.p50 || 0;
      return `
        <div class="dist-intro">
          <strong>Expert 모델 (Bayesian 평균)</strong> 기반 ${label} 예측 분포
        </div>
        <div class="dist-row">
          <div class="dist-pt">
            <div class="dist-pt-val" style="color:${col(p10p)}">${pf(p10p)}</div>
            <div class="dist-pt-lbl">P10<br>하락 리스크</div>
          </div>
          <div class="dist-pt">
            <div class="dist-pt-val" style="color:${col((p10p+p50p)/2)}">${pf((p10p+p50p)/2)}</div>
            <div class="dist-pt-lbl">P25</div>
          </div>
          <div class="dist-pt mid">
            <div class="dist-pt-val">${'$' + (p50).toLocaleString()}</div>
            <div class="dist-pt-lbl">P50<br>중앙값</div>
          </div>
          <div class="dist-pt">
            <div class="dist-pt-val" style="color:${col((p50p+p90p)/2)}">${pf((p50p+p90p)/2)}</div>
            <div class="dist-pt-lbl">P75</div>
          </div>
          <div class="dist-pt">
            <div class="dist-pt-val" style="color:${col(p90p)}">${pf(p90p)}</div>
            <div class="dist-pt-lbl">P90<br>상승 여지</div>
          </div>
        </div>`;
    }
    // fallback empirical
    if (!ed) return '<div class="dist-no-data">데이터 없음</div>';
    const h = label === '21일' ? (ed.horizons?.['21'] || ed) : (ed.horizons?.['63'] || {});
    if (!h || h.n_matches < 5) return `<div class="dist-no-data">과거 유사 구간 부족 (${h?.n_matches || 0}건)</div>`;
    const pts = [
      { k: 'p10', label: 'P10', sub: '하락<br>리스크' },
      { k: 'p25', label: 'P25', sub: ''               },
      { k: 'p50', label: 'P50', sub: '중앙값'          },
      { k: 'p75', label: 'P75', sub: ''               },
      { k: 'p90', label: 'P90', sub: '상승<br>여지'    },
    ];
    return `
      <div class="dist-intro">과거 유사 Regime <strong>${h.effective_n || h.n_matches}건</strong> · ${label} 실현 수익률</div>
      <div class="dist-row">
        ${pts.map(({ k, label: lbl, sub }) => `
          <div class="dist-pt${k === 'p50' ? ' mid' : ''}">
            <div class="dist-pt-val" style="color:${col(h.pct_returns[k])}">${pf(h.pct_returns[k])}</div>
            <div class="dist-pt-lbl">${lbl}${sub ? '<br>' + sub : ''}</div>
          </div>`).join('')}
      </div>
      <div class="dist-cap">신뢰도: <strong>${h.reliability}</strong> · ESS: ${Math.round(h.effective_n || 0)}건</div>`;
  }

  const fc21 = fc?.horizon_21d;
  const fc63 = fc?.horizon_63d;

  el.innerHTML = `
    <div class="horizon-tabs">
      <div class="horizon-tab active" id="tab-21" onclick="switchHorizon('21')">단기 21일</div>
      <div class="horizon-tab"        id="tab-63" onclick="switchHorizon('63')">중기 3개월</div>
    </div>
    <div class="horizon-panel active" id="panel-21">${forecastPanel(fc21, '21일')}</div>
    <div class="horizon-panel"        id="panel-63">${forecastPanel(fc63, '3개월')}</div>
    <div class="dist-cap" style="margin-top:10px">
      Regime 가중 Bayesian 모델 평균 · MC 2000 샘플 · 월별 데이터 기반
    </div>`;
}

function switchHorizon(h) {
  ['21','63'].forEach(k => {
    document.getElementById('tab-' + k).classList.toggle('active', k === h);
    document.getElementById('panel-' + k).classList.toggle('active', k === h);
  });
}

// ── F: 체크리스트 ─────────────────────────────────────────────────
function renderF() {
  const ul = document.getElementById('checklist');
  ul.innerHTML = S.checklist.map((item, i) => {
    const link = item.url
      ? `<a class="checklist-link" href="${item.url}" target="_blank" rel="noopener">→ 바로가기</a>`
      : '';
    return `
      <li class="${item.emphasized ? 'emph' : ''}">
        <input type="checkbox" class="check-box" id="chk${i}">
        <label for="chk${i}">${item.text}${link}</label>
      </li>`;
  }).join('');
}

// ── Backtest (historical comparison) ─────────────────────────────
async function runBacktest() {
  const histDate = document.getElementById('backDate').value;
  if (!histDate) return;
  const el = document.getElementById('back-result');
  el.innerHTML = '<div style="font-size:12px;color:var(--text2)">조회 중...</div>';

  try {
    const res = await fetch('/api/backtest', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ target_date: histDate }),
    });
    const d = await res.json();
    if (!res.ok) throw new Error(d.message || d.error || 'backtest 실패');

    const hs   = d.historical_state || {};
    const wh   = d.what_happened_next || {};
    const r21  = wh.return_21d;
    const r63  = wh.return_63d;
    const col  = v => v == null ? '' : v >= 0 ? 'color:var(--green)' : 'color:var(--danger)';
    const pf   = v => v == null ? '—' : `${v >= 0 ? '+' : ''}${(v * 100).toFixed(1)}%`;
    const sim  = Math.round((d.similarity_to_today || 0) * 100);
    const regime = hs.regime || '—';
    const price  = hs.price  || 0;

    el.innerHTML = `
      <div class="back-result">
        <div style="margin-bottom:6px">
          <span class="back-similarity">현재와 유사도 ${sim}%</span>
          <span style="font-size:12px;color:var(--text2);margin-left:8px">피처 공간 코사인 유사도</span>
        </div>
        <div style="font-size:13px;line-height:1.9">
          <strong>${fmt(d.target_date || histDate)}</strong> — Regime <strong>${regime}</strong>
          · 당시 단가 <strong>$${price.toLocaleString()}/MT</strong><br>
          21일 후 실현: <span style="${col(r21)};font-weight:700">${pf(r21)}</span>
          &nbsp;·&nbsp;
          3개월 후 실현: <span style="${col(r63)};font-weight:700">${pf(r63)}</span>
        </div>
      </div>`;
  } catch (e) {
    el.innerHTML = `<div class="dist-no-data" style="color:var(--danger)">${e.message}</div>`;
  }
}

// ── Similar dates auto-suggest ────────────────────────────────────
async function loadSimilarDates() {
  if (!S) return;
  const date = document.getElementById('refDate').value || today();
  const el   = document.getElementById('similar-list');
  el.innerHTML = '<div style="font-size:12px;color:var(--text2);padding:8px 0">유사 날짜 탐색 중...</div>';

  try {
    const res = await fetch(`/api/similar_dates?date=${date}&n=5`);
    const d   = await res.json();
    if (!res.ok || !d.similar_dates) throw new Error(d.error || '탐색 실패');

    const REGIME_COLORS = { A:'var(--green)', B:'var(--warn)', C:'var(--danger)', D:'var(--accent)' };
    const col = v => v == null ? '' : v >= 0 ? 'color:var(--green)' : 'color:var(--danger)';
    const pf  = v => v == null ? '—' : `${v >= 0 ? '+' : ''}${(v * 100).toFixed(1)}%`;

    el.innerHTML = `
      <div style="font-size:10px;color:var(--text2);margin-bottom:6px;padding-top:4px">
        클릭하면 해당 날짜 자동 조회 ↓
      </div>
      <div class="similar-list">
        ${d.similar_dates.map(item => `
          <div class="similar-item" onclick="selectSimilarDate('${item.date}')">
            <span class="similar-date">${fmt(item.date)}</span>
            <span class="similar-sim">${Math.round(item.similarity * 100)}%</span>
            <span class="similar-regime regime-${item.regime}"
                  style="background:none;color:${REGIME_COLORS[item.regime] || 'var(--text2)'}">
              ${item.regime}
            </span>
            <span class="similar-rets">
              <span style="${col(item.return_21d)}">${pf(item.return_21d)}</span> 21d<br>
              <span style="${col(item.return_63d)}">${pf(item.return_63d)}</span> 63d
            </span>
          </div>`).join('')}
      </div>`;
  } catch (e) {
    el.innerHTML = `<div class="dist-no-data" style="color:var(--danger)">${e.message}</div>`;
  }
}

function selectSimilarDate(date) {
  document.getElementById('backDate').value = date;
  runBacktest();
}

// ── Tab 2: Scenario selector ──────────────────────────────────────
const SIM_SCENARIOS = [
  { key: 'indonesia_mine_closure', name: '인도네시아 광산 폐쇄', desc: '공급 충격 → 가격 상방 압력' },
  { key: 'china_demand_drop',      name: '중국 수요 급감',       desc: '수요 충격 → 가격 하방 압력' },
  { key: 'usd_surge',              name: 'USD 강세 급등',         desc: 'USD↑ → 달러 니켈 하방' },
  { key: 'lme_inventory_drop',     name: 'LME 재고 급감',         desc: '재고 감소 → 수급 타이트' },
  { key: 'short_covering',         name: '숏커버링 랠리',          desc: '기술적 반등 → 과열 유의' },
  { key: 'stabilize',              name: '변동성 안정화',           desc: '리스크 프리미엄 해소' },
];

let selectedScenario = SIM_SCENARIOS[0].key;

function renderSimSliders() {
  const el = document.getElementById('sim-sliders');
  el.innerHTML = SIM_SCENARIOS.map(sc => `
    <div class="sc-card${sc.key === selectedScenario ? ' selected' : ''}"
         id="sc-card-${sc.key}" onclick="selectScenario('${sc.key}')">
      <div class="sc-card-head">
        <span class="sc-card-name">${sc.name}</span>
        <span class="sc-card-check">${sc.key === selectedScenario ? '●' : ''}</span>
      </div>
      <div class="sc-card-desc">${sc.desc}</div>
    </div>`).join('');
}

function selectScenario(key) {
  selectedScenario = key;
  SIM_SCENARIOS.forEach(sc => {
    const card  = document.getElementById('sc-card-' + sc.key);
    const check = card.querySelector('.sc-card-check');
    const sel   = sc.key === key;
    card.classList.toggle('selected', sel);
    check.textContent = sel ? '●' : '';
  });
}

function updatePriorLabel(r, val) {
  document.getElementById('prior-' + r + '-lbl').textContent = parseFloat(val).toFixed(1);
}

function togglePriors() {
  const btn  = document.getElementById('priors-toggle');
  const body = document.getElementById('priors-body');
  btn.classList.toggle('open');
  body.classList.toggle('open');
}

// ── Run simulation ────────────────────────────────────────────────
async function runSimulation() {
  if (!S) return;
  const btn = document.getElementById('simRunBtn');
  btn.textContent = '계산 중...';
  btn.className   = 'sim-run-btn loading';

  const date    = document.getElementById('refDate').value || today();
  const inputs  = getUserInputs();
  const priors  = {
    A: parseFloat(document.getElementById('prior-a').value),
    B: parseFloat(document.getElementById('prior-b').value),
    C: parseFloat(document.getElementById('prior-c').value),
    D: parseFloat(document.getElementById('prior-d').value),
  };

  const activeKey = selectedScenario;
  const activeInt = parseInt(document.getElementById('sim-intensity').value);

  try {
    const [simRes, decRes] = await Promise.all([
      fetch('/api/simulate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          date, scenario_key: activeKey, intensity: activeInt / 100,
          user_inputs: inputs, expert_priors: { regime_weights: priors },
        }),
      }),
      fetch('/api/decision', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ date, user_inputs: inputs }),
      }),
    ]);

    SIM = await simRes.json();
    DEC = await decRes.json();

    renderSimResults();
    document.getElementById('sim-results').style.display = 'block';
  } catch (e) {
    alert('시뮬레이션 실패: ' + e.message);
  } finally {
    btn.textContent = '시뮬레이션 실행';
    btn.className   = 'sim-run-btn';
  }
}

function renderSimResults() {
  renderSimChart();
  renderSimCost();
  renderSimDecision();
  // also update Tab 3 report if decision came back
  renderReport();
}

// ── Simulation distribution overlay chart ────────────────────────
function renderSimChart() {
  const el = document.getElementById('sim-chart');
  if (!SIM) { el.innerHTML = ''; return; }
  const W  = Math.min(window.innerWidth - 64, 420);
  const H  = 100;

  const bl = SIM.baseline || {};
  const sh = SIM.scenario  || {};
  const price = S.price?.value || S.procurement?.price_now_usd || 1;

  // p10_21d / p90_21d are return pcts; price_21d_p50 is absolute
  const bl_p50 = bl.price_21d_p50 || price;
  const sh_p50 = sh.price_21d_p50 || price;

  const pts_b = [
    { pct: bl.p10_21d || 0, label: 'P10' },
    { pct: (bl_p50 - price) / price, label: 'P50' },
    { pct: bl.p90_21d || 0, label: 'P90' },
  ];
  const pts_s = [
    { pct: sh.p10_21d || 0, label: 'P10' },
    { pct: (sh_p50 - price) / price, label: 'P50' },
    { pct: sh.p90_21d || 0, label: 'P90' },
  ];

  const allPcts = [...pts_b, ...pts_s].map(p => p.pct);
  const minP    = Math.min(...allPcts) - 0.02;
  const maxP    = Math.max(...allPcts) + 0.02;
  const range   = maxP - minP || 0.01;

  const xOf  = p => Math.round(((p - minP) / range) * (W - 40) + 20);
  const xZero = xOf(0);

  const pf = v => `${v >= 0 ? '+' : ''}${(v * 100).toFixed(1)}%`;
  const col_b = '#4DA6FF';
  const col_s = '#E5484D';

  // Draw bracket lines for baseline and shocked
  function bracketSVG(pts, color, y) {
    const x0 = xOf(pts[0].pct);
    const x1 = xOf(pts[1].pct);
    const x2 = xOf(pts[2].pct);
    return `
      <line x1="${x0}" y1="${y}" x2="${x2}" y2="${y}" stroke="${color}" stroke-width="2" opacity="0.3"/>
      <circle cx="${x0}" cy="${y}" r="3" fill="${color}" opacity="0.5"/>
      <circle cx="${x1}" cy="${y}" r="5" fill="${color}"/>
      <circle cx="${x2}" cy="${y}" r="3" fill="${color}" opacity="0.5"/>
      <text x="${x1}" y="${y - 8}" fill="${color}" font-size="10" text-anchor="middle" font-weight="700">${pf(pts[1].pct)}</text>
    `;
  }

  el.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:${H}px">
      <line x1="${xZero}" y1="10" x2="${xZero}" y2="${H - 20}" stroke="#E4E9EE" stroke-width="1" stroke-dasharray="3,2"/>
      <text x="${xZero}" y="${H - 8}" fill="#5A6B7A" font-size="9" text-anchor="middle">0%</text>
      ${bracketSVG(pts_b, col_b, 38)}
      ${bracketSVG(pts_s, col_s, 68)}
      <text x="4" y="42"  fill="${col_b}" font-size="9" font-weight="600">기준</text>
      <text x="4" y="72"  fill="${col_s}" font-size="9" font-weight="600">충격</text>
    </svg>
    <div style="font-size:10px;color:var(--text2);margin-top:4px">21일 후 P10 / P50(●) / P90</div>`;
}

// ── Simulation cost impact ────────────────────────────────────────
function renderSimCost() {
  const el  = document.getElementById('sim-cost');
  const val = document.getElementById('sim-cost-val');
  const sub = document.getElementById('sim-cost-sub');
  if (!DEC) return;

  const pnl = DEC.pnl_simulation || {};
  const krw = pnl.expected_cost_impact_krw || 0;
  const abs = Math.abs(krw);
  const sign = krw > 0 ? 1 : krw < 0 ? -1 : 0;

  el.className = 'cost-impact fade ' + (sign > 0 ? 'loss' : sign < 0 ? 'save' : 'neutral');

  if (abs >= 1e8) {
    val.textContent = `${sign > 0 ? '+' : sign < 0 ? '-' : ''}${(abs / 1e8).toFixed(2)}억 원`;
  } else if (abs >= 1e4) {
    val.textContent = `${sign > 0 ? '+' : sign < 0 ? '-' : ''}${(abs / 1e4).toFixed(0)}만 원`;
  } else {
    val.textContent = `${sign >= 0 ? '+' : '-'}${abs.toLocaleString()} 원`;
  }
  sub.textContent = sign > 0 ? '예산 기준가 대비 추가 비용 (3개월)' : sign < 0 ? '예산 기준가 대비 절감 기대 (3개월)' : '기준가 수준';
}

// ── Simulation decision card ─────────────────────────────────────
function renderSimDecision() {
  const el = document.getElementById('sim-decision-content');
  if (!DEC) return;
  const dec = DEC.recommendation || {};
  const pnl = DEC.pnl_simulation || {};

  const ACTION_CLS = {
    INCREASE_INVENTORY: 'buy',
    REDUCE_INVENTORY:   'sell',
    HOLD:               'neutral',
  };
  const ACTION_ICON = {
    INCREASE_INVENTORY: '📦',
    REDUCE_INVENTORY:   '📉',
    HOLD:               '⏸',
  };

  const cls  = ACTION_CLS[dec.action] || 'neutral';
  const icon = ACTION_ICON[dec.action] || '—';
  const chg  = dec.inventory_change_pct || 0;

  const krwFmt = v => {
    const a = Math.abs(v);
    const s = v >= 0 ? '+' : '-';
    if (a >= 1e8) return `${s}${(a / 1e8).toFixed(1)}억원`;
    if (a >= 1e4) return `${s}${(a / 1e4).toFixed(0)}만원`;
    return `${s}${a.toLocaleString()}원`;
  };

  el.innerHTML = `
    <div class="decision-action ${cls}">
      <div class="decision-icon">${icon}</div>
      <div>
        <div class="decision-label">${dec.action_label || '—'}</div>
        <div class="decision-sub">${dec.order_timing_label || ''} · 발주량 ${(dec.order_volume_mt || 0).toLocaleString()} MT</div>
      </div>
    </div>
    <div class="decision-detail">${dec.rationale || ''}</div>
    <div class="pnl-row">
      <div class="pnl-box worst">
        <div class="pnl-box-val" style="color:var(--danger)">${krwFmt(pnl.worst_case_krw || 0)}</div>
        <div class="pnl-box-lbl">최악 (P10)</div>
      </div>
      <div class="pnl-box">
        <div class="pnl-box-val">${krwFmt(pnl.expected_cost_impact_krw || 0)}</div>
        <div class="pnl-box-lbl">기대값</div>
      </div>
      <div class="pnl-box best">
        <div class="pnl-box-val" style="color:var(--green)">${krwFmt(pnl.best_case_krw || 0)}</div>
        <div class="pnl-box-lbl">최선 (P90)</div>
      </div>
    </div>
    <div class="rationale-box">
      신뢰도 ${Math.round((dec.confidence || 0) * 100)}% · 예산 대비 ${dec.budget_gap_pct >= 0 ? '+' : ''}${dec.budget_gap_pct || 0}% · 재고 ${chg >= 0 ? '+' : ''}${chg}%
      ${dec.order_deadline_note ? `<br><span style="color:var(--warn);font-size:11px">⏱ ${dec.order_deadline_note}</span>` : ''}
    </div>`;
}

// ── Tab 3: Report ─────────────────────────────────────────────────
function renderReport() {
  if (!S) return;

  // Use DEC narrative if available, else build from snapshot
  const narrative = DEC?.narrative || buildFallbackNarrative();
  document.getElementById('rep-narrative').textContent = narrative;

  // Top 3 drivers
  renderRepDrivers();

  // Surprise chart
  renderSurpriseChart();
}

function buildFallbackNarrative() {
  if (!S) return '';
  const rg   = S.regime;
  const fc   = S.forecast?.horizon_21d;
  const date = document.getElementById('refDate').value || today();
  const price = S.price?.value || S.procurement?.price_now_usd || 0;
  const p50   = fc?.price_p50_usd || price;
  const dom   = rg?.current || '—';
  const pct   = Math.round((rg?.probs_filtered || rg?.probs || {})[dom] * 100 || 0);
  const REGIME_DESC = { A:'저변동 상승 초입', B:'고변동 상승 과열', C:'고변동 하락 패닉', D:'저변동 바닥 다지기' };

  return `[${date} 기준] LME 니켈 현재가 $${price.toLocaleString()}/MT, Regime ${dom} — ${REGIME_DESC[dom] || ''}(확률 ${pct}%). 21일 후 예상가 $${p50.toLocaleString()}/MT(중앙값). 분석 후 시뮬레이션 탭에서 구매 의사결정을 실행하세요.`;
}

function renderRepDrivers() {
  const el = document.getElementById('rep-drivers');
  const pd = (DEC?.price_drivers || S?.price_drivers || []).slice(0, 3);

  if (!pd.length) { el.innerHTML = '<div class="dist-no-data">데이터 없음</div>'; return; }

  const BAR_COLORS = { up:'var(--green)', down:'var(--danger)', risk:'var(--warn)', neutral:'var(--border)' };

  el.innerHTML = pd.map((d, i) => `
    <div class="contrib-item">
      <div class="contrib-header">
        <span class="contrib-name">${i + 1}. ${d.label}</span>
        <span style="font-size:10px;color:var(--text2)">${Math.round(d.magnitude * 100)}점</span>
      </div>
      <div class="contrib-desc">${d.description}</div>
      <div class="contrib-bar-track">
        <div class="contrib-bar-fill" style="width:${Math.min(d.magnitude, 1) * 100}%;background:${BAR_COLORS[d.direction] || 'var(--accent)'}"></div>
      </div>
    </div>`).join('');
}

// ── Bayesian surprise timeline ────────────────────────────────────
function renderSurpriseChart() {
  const el  = document.getElementById('surprise-chart');
  const ser = S.surprise_series;
  if (!ser || ser.length < 10) {
    el.innerHTML = '<div class="dist-no-data">서프라이즈 시계열 데이터가 없습니다.</div>';
    return;
  }

  const alert = S.regime_shift_alert || {};
  const thresh = alert.threshold_95pct;

  const W = Math.min(window.innerWidth - 64, 420);
  const H = 110;
  const n = ser.length;

  const minV = Math.min(...ser);
  const maxV = Math.max(...ser, thresh || 0);
  const rng  = maxV - minV || 0.01;

  const sx = i => Math.round((i / (n - 1 || 1)) * (W - 20) + 10);
  const sy = v => Math.round(H - 22 - ((v - minV) / rng) * (H - 36));

  const pts = ser.map((v, i) => `${sx(i)},${sy(v)}`).join(' ');

  let threshLine = '';
  if (thresh != null) {
    const ty = sy(thresh);
    threshLine = `<line x1="10" y1="${ty}" x2="${W - 10}" y2="${ty}" stroke="#F5A524" stroke-width="1" stroke-dasharray="4,3"/>
      <text x="${W - 10}" y="${ty - 3}" fill="#F5A524" font-size="8" text-anchor="end">95pct</text>`;
  }

  const curV  = ser[n - 1];
  const curX  = sx(n - 1);
  const curY  = sy(curV);
  const curCol = (thresh != null && curV > thresh) ? '#E5484D' : '#4DA6FF';

  el.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:${H}px">
      ${threshLine}
      <polyline points="${pts}" fill="none" stroke="#4DA6FF" stroke-width="1.5" opacity="0.8"/>
      <circle cx="${curX}" cy="${curY}" r="4" fill="${curCol}"/>
      <text x="${sx(0)}"   y="${H - 6}" fill="#5A6B7A" font-size="8" text-anchor="start">-252일</text>
      <text x="${sx(n-1)}" y="${H - 6}" fill="#5A6B7A" font-size="8" text-anchor="end">현재</text>
      <text x="10" y="${sy(maxV) - 2}" fill="#5A6B7A" font-size="8">${maxV.toFixed(2)}</text>
      <text x="10" y="${sy(minV) + 10}" fill="#5A6B7A" font-size="8">${minV.toFixed(2)}</text>
    </svg>`;
}

// ── Copy report ───────────────────────────────────────────────────
async function copyReport() {
  const btn  = document.getElementById('copyBtn');
  const text = document.getElementById('rep-narrative').textContent;
  try {
    await navigator.clipboard.writeText(text);
    btn.textContent = '✓ 복사됨';
    btn.className   = 'copy-btn copied';
    setTimeout(() => {
      btn.textContent = '보고서 복사';
      btn.className   = 'copy-btn';
    }, 2000);
  } catch (_) {
    // fallback
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.style.position = 'fixed'; ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    document.execCommand('copy');
    document.body.removeChild(ta);
    btn.textContent = '✓ 복사됨';
    btn.className   = 'copy-btn copied';
    setTimeout(() => { btn.textContent = '보고서 복사'; btn.className = 'copy-btn'; }, 2000);
  }
}

// ── PDF export (browser print dialog) ────────────────────────────
function exportPDF() {
  // Switch to Tab 3 so print CSS captures the report panel
  switchTab(3);
  setTimeout(() => window.print(), 150);
}

// ── CSV export ────────────────────────────────────────────────────
function exportCSV() {
  if (!S) return;

  const date    = document.getElementById('refDate').value || today();
  const rg      = S.regime || {};
  const fc21    = S.forecast?.horizon_21d || {};
  const fc63    = S.forecast?.horizon_63d || {};
  const price   = S.price?.value || S.procurement?.price_now_usd || 0;
  const drivers = S.price_drivers || [];
  const dec     = DEC?.recommendation || {};
  const pnl     = DEC?.pnl_simulation || {};
  const inputs  = getUserInputs();

  const rows = [
    ['항목', '값', '단위'],
    ['분석 기준일', date, ''],
    ['현재가', price, 'USD/MT'],
    ['Regime', rg.current || '', ''],
    ['Regime 확률', Math.round(((rg.probs_filtered || rg.probs || {})[rg.current] || 0) * 100), '%'],
    ['엔트로피', (rg.entropy_pct || 0).toFixed(3), ''],
    ['21일 예측 P10', fc21.p10 != null ? (fc21.p10 * 100).toFixed(2) : '', '%'],
    ['21일 예측 P50', fc21.price_p50_usd || '', 'USD/MT'],
    ['21일 예측 P90', fc21.p90 != null ? (fc21.p90 * 100).toFixed(2) : '', '%'],
    ['63일 예측 P50', fc63.price_p50_usd || '', 'USD/MT'],
    ['---구매 의사결정---', '', ''],
    ['권고 액션', dec.action_label || '', ''],
    ['재고 조정', dec.inventory_change_pct || 0, '%'],
    ['발주량', dec.order_volume_mt || 0, 'MT'],
    ['발주 타이밍', dec.order_timing_label || '', ''],
    ['리드타임', dec.lead_time_days || inputs.lead_time_days || '', '일'],
    ['리드타임 마감 안내', dec.order_deadline_note || '', ''],
    ['예산 대비 갭', dec.budget_gap_pct || 0, '%'],
    ['신뢰도', Math.round((dec.confidence || 0) * 100), '%'],
    ['---PnL 시뮬레이션---', '', ''],
    ['기대 원가 영향', pnl.expected_cost_impact_krw || '', 'KRW'],
    ['최악 케이스', pnl.worst_case_krw || '', 'KRW'],
    ['최선 케이스', pnl.best_case_krw || '', 'KRW'],
    ['절감 확률', Math.round((pnl.probability_of_savings || 0) * 100), '%'],
    ['---변동 원인---', '', ''],
    ...drivers.map((d, i) => [`원인${i + 1}: ${d.label}`, d.description, d.direction]),
    ['---입력값---', '', ''],
    ['예산 기준가', inputs.target_price || '', 'USD/MT'],
    ['월 구매량', inputs.monthly_volume_mt || '', 'MT'],
    ['현재 재고', inputs.current_inventory_mt || '', 'MT'],
    ['3개월 판매계획', inputs.sales_plan_mt || '', 'MT'],
    ['환율', inputs.fx_krw_usd || 1380, 'KRW/USD'],
  ];

  const csv = rows.map(r =>
    r.map(v => `"${String(v).replace(/"/g, '""')}"`).join(',')
  ).join('\n');

  const blob = new Blob(['﻿' + csv], { type: 'text/csv;charset=utf-8' });
  const url  = URL.createObjectURL(blob);
  const a    = document.createElement('a');
  a.href     = url;
  a.download = `nickel_analysis_${date}.csv`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

// ── 서비스워커 ───────────────────────────────────────────────────
if ('serviceWorker' in navigator) navigator.serviceWorker.register('sw.js').catch(() => {});
