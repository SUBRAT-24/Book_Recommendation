// BookMind AI • Interactive Frontend Application Logic
// Communicates directly with FastAPI REST endpoints (`/api/...`)

const STATE = {
  currentView: 'home',
  currentUserId: 1,
  alpha: 0.70,
  beta: 0.20,
  gamma: 0.10,
  k: 10,
  selectedGatewayIds: new Set([1, 2, 24]),
  gatewayBooks: [],
  selectedEventType: 'view',
  mixerTimer: null
};

// =========================================================================
// 1. INTERACTIVE NEURAL CONSTELLATION BACKGROUND CANVAS
// =========================================================================
function initNeuralCanvas() {
  const canvas = document.getElementById('neuralCanvas');
  const ctx = canvas.getContext('2d');
  let width, height, particles;
  const mouse = { x: null, y: null, radius: 150 };
  const colors = ['rgba(99, 102, 241, 0.6)', 'rgba(16, 185, 129, 0.55)', 'rgba(245, 158, 11, 0.5)'];

  function resize() {
    width = canvas.width = window.innerWidth;
    height = canvas.height = window.innerHeight;
  }

  function createParticles() {
    const count = Math.min(75, Math.floor((width * height) / 20000));
    particles = Array.from({ length: count }, (_, i) => ({
      x: Math.random() * width,
      y: Math.random() * height,
      vx: (Math.random() - 0.5) * 0.55,
      vy: (Math.random() - 0.5) * 0.55,
      r: Math.random() * 2.2 + 1.2,
      color: colors[i % colors.length]
    }));
  }

  window.addEventListener('resize', () => { resize(); createParticles(); });
  window.addEventListener('mousemove', (e) => { mouse.x = e.clientX; mouse.y = e.clientY; });

  function animate() {
    ctx.clearRect(0, 0, width, height);
    for (let i = 0; i < particles.length; i++) {
      const p = particles[i];
      p.x += p.vx;
      p.y += p.vy;
      if (p.x < 0 || p.x > width) p.vx *= -1;
      if (p.y < 0 || p.y > height) p.vy *= -1;

      if (mouse.x !== null) {
        const dx = p.x - mouse.x;
        const dy = p.y - mouse.y;
        const dist = Math.hypot(dx, dy);
        if (dist < mouse.radius) {
          const force = (mouse.radius - dist) / mouse.radius;
          p.x += (dx / dist) * force * 1.4;
          p.y += (dy / dist) * force * 1.4;
        }
      }

      ctx.beginPath();
      ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
      ctx.fillStyle = p.color;
      ctx.fill();

      for (let j = i + 1; j < particles.length; j++) {
        const q = particles[j];
        const dist = Math.hypot(p.x - q.x, p.y - q.y);
        if (dist < 130) {
          ctx.beginPath();
          ctx.strokeStyle = `rgba(148, 163, 184, ${(1 - dist / 130) * 0.14})`;
          ctx.lineWidth = 1;
          ctx.moveTo(p.x, p.y);
          ctx.lineTo(q.x, q.y);
          ctx.stroke();
        }
      }
    }
    requestAnimationFrame(animate);
  }

  resize();
  createParticles();
  animate();
}

// =========================================================================
// 2. NAVIGATION & HEALTH CHECK
// =========================================================================
function switchView(viewName) {
  STATE.currentView = viewName;
  document.querySelectorAll('.view-section').forEach(el => el.classList.remove('active'));
  document.getElementById(`view-${viewName}`).classList.add('active');

  document.querySelectorAll('.nav-pill').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.view === viewName);
  });

  if (viewName === 'mixer') loadMixerRecommendations();
  if (viewName === 'coldstart' && STATE.gatewayBooks.length === 0) loadGatewayBooks();
  if (viewName === 'explorer') runCatalogSearch();
  if (viewName === 'telemetry') drawDecayCurve(0);
  if (viewName === 'benchmarks') loadMetrics();
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

document.querySelectorAll('.nav-pill').forEach(btn => {
  btn.addEventListener('click', () => switchView(btn.dataset.view));
});

async function checkApiHealth() {
  const textEl = document.getElementById('apiHealthText');
  try {
    const res = await fetch('/api/health');
    const data = await res.json();
    if (data.status === 'healthy') {
      textEl.textContent = `FastAPI Live • ${data.total_books.toLocaleString()} Books`;
    }
  } catch (err) {
    textEl.textContent = 'API Offline';
  }
}

// =========================================================================
// 3. SVG COVER FALLBACK & 3D TILT BOOK CARD RENDERER
// =========================================================================
function getCoverUrl(book) {
  const url = (book.image_url || '').trim();
  if (!url || url.includes('nophoto')) {
    return `https://picsum.photos/seed/${book.book_id}/240/340`;
  }
  return url;
}

function attachCardTilt(card) {
  card.addEventListener('mousemove', (e) => {
    const rect = card.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const rotateY = ((x / rect.width) - 0.5) * 14;
    const rotateX = ((0.5 - (y / rect.height)) * 12);
    card.style.transform = `perspective(900px) rotateX(${rotateX}deg) rotateY(${rotateY}deg) scale3d(1.02, 1.02, 1.02)`;
    const glare = card.querySelector('.card-glare');
    if (glare) {
      glare.style.background = `radial-gradient(circle at ${(x / rect.width) * 100}% ${(y / rect.height) * 100}%, rgba(255,255,255,0.18), transparent 65%)`;
    }
  });
  card.addEventListener('mouseleave', () => {
    card.style.transform = 'perspective(900px) rotateX(0deg) rotateY(0deg) scale3d(1, 1, 1)';
  });
}

function createBookCardElement(book, idx, options = {}) {
  const card = document.createElement('div');
  card.className = 'book-card-3d';
  card.style.animationDelay = `${Math.min(idx * 45, 450)}ms`;

  const tags = (book.top_tags || '').split(',').map(t => t.trim()).filter(Boolean).slice(0, 3);
  const scoreVal = book.final !== undefined
    ? book.final
    : (book.trending_score !== undefined ? book.trending_score : (book.average_rating || 0));
  const scoreLabel = book.final !== undefined
    ? `${(book.final * 100).toFixed(0)}% Match`
    : (book.trending_score !== undefined ? `🔥 ${book.trending_score.toFixed(0)}` : `★ ${Number(book.average_rating || 0).toFixed(2)}`);

  const hasSignals = book.cf !== undefined && book.cbf !== undefined && book.beh !== undefined;
  const cfPct = hasSignals ? Math.round(book.cf * 100) : 0;
  const cbfPct = hasSignals ? Math.round(book.cbf * 100) : 0;
  const behPct = hasSignals ? Math.round(book.beh * 100) : 0;

  card.innerHTML = `
    <div class="card-glare"></div>
    <div>
      <div class="cover-wrap">
        <span class="rank-pill">#${idx + 1}</span>
        <span class="score-ring-badge">${scoreLabel}</span>
        <img src="${getCoverUrl(book)}" alt="${book.title}" loading="lazy"
             onerror="this.src='https://picsum.photos/seed/${book.book_id}/240/340';" />
      </div>
      <div class="book-card-title" title="${book.title}">${book.title}</div>
      <div class="book-card-author">${book.authors || 'Unknown Author'} • ★ ${Number(book.average_rating || 0).toFixed(1)}</div>
      <div class="card-tags-row">
        ${tags.map(t => `<span class="mini-tag">${t}</span>`).join('')}
      </div>
      ${hasSignals ? `
        <div class="signal-mini-bars">
          <div class="sig-row"><span>CF</span><div class="sig-track"><div class="sig-fill cf" style="width:${cfPct}%"></div></div><span>${cfPct}%</span></div>
          <div class="sig-row"><span>CBF</span><div class="sig-track"><div class="sig-fill cbf" style="width:${cbfPct}%"></div></div><span>${cbfPct}%</span></div>
          <div class="sig-row"><span>BEH</span><div class="sig-track"><div class="sig-fill beh" style="width:${behPct}%"></div></div><span>${behPct}%</span></div>
        </div>
      ` : ''}
    </div>
    <div class="card-actions">
      <button class="act-btn view-btn" title="Log View (+1)">👁️ View</button>
      <button class="act-btn like like-btn" title="Log Wishlist (+4)">❤️ Like</button>
      <button class="act-btn inspect-btn" title="Inspect Neural Twins">🔍</button>
    </div>
  `;

  card.querySelector('.view-btn').addEventListener('click', (e) => {
    e.stopPropagation();
    emitQuickEvent(STATE.currentUserId, book.book_id, 'view', book.title);
  });
  card.querySelector('.like-btn').addEventListener('click', (e) => {
    e.stopPropagation();
    emitQuickEvent(STATE.currentUserId, book.book_id, 'wishlist', book.title);
  });
  card.querySelector('.inspect-btn').addEventListener('click', (e) => {
    e.stopPropagation();
    openBookDrawer(book);
  });
  card.addEventListener('click', () => openBookDrawer(book));

  attachCardTilt(card);
  return card;
}

// =========================================================================
// 4. TRENDING & HYBRID MIXER
// =========================================================================
async function loadTrending() {
  const grid = document.getElementById('homeTrendingGrid');
  grid.innerHTML = '<div class="section-sub">Loading live momentum...</div>';
  const res = await fetch('/api/trending?k=5');
  const data = await res.json();
  grid.innerHTML = '';
  data.trending_books.forEach((b, i) => grid.appendChild(createBookCardElement(b, i)));
}

async function loadSampleUsers() {
  const select = document.getElementById('userSelect');
  const res = await fetch('/api/users/samples');
  const data = await res.json();
  select.innerHTML = data.users.map(u => `
    <option value="${u.user_id}">
      Reader #${u.user_id} (${u.ratings_count} books • ★${u.avg_rating})
    </option>
  `).join('');
  updateUserMiniStats(data.users[0]);

  select.addEventListener('change', () => {
    STATE.currentUserId = Number(select.value);
    const chosen = data.users.find(x => x.user_id === STATE.currentUserId);
    updateUserMiniStats(chosen);
    loadMixerRecommendations();
  });
}

function updateUserMiniStats(u) {
  if (!u) return;
  const genres = u.top_genres.length ? u.top_genres.join(', ') : 'diverse fiction';
  document.getElementById('userStatsMini').innerHTML =
    `<strong>${u.ratings_count}</strong> verified ratings • Top affinities: <em>${genres}</em>`;
}

function updateBlendVisuals() {
  const sum = STATE.alpha + STATE.beta + STATE.gamma || 1;
  const pCf = Math.round((STATE.alpha / sum) * 100);
  const pCbf = Math.round((STATE.beta / sum) * 100);
  const pBeh = 100 - pCf - pCbf;

  document.getElementById('alphaReadout').textContent = STATE.alpha.toFixed(2);
  document.getElementById('betaReadout').textContent = STATE.beta.toFixed(2);
  document.getElementById('gammaReadout').textContent = STATE.gamma.toFixed(2);
  document.getElementById('kReadout').textContent = STATE.k;

  document.getElementById('ratioCf').style.width = `${pCf}%`;
  document.getElementById('ratioCbf').style.width = `${pCbf}%`;
  document.getElementById('ratioBeh').style.width = `${pBeh}%`;

  document.getElementById('legCf').textContent = `CF ${pCf}%`;
  document.getElementById('legCbf').textContent = `CBF ${pCbf}%`;
  document.getElementById('legBeh').textContent = `BEH ${pBeh}%`;
}

function applyPreset(a, b, g, el) {
  STATE.alpha = a; STATE.beta = b; STATE.gamma = g;
  document.getElementById('alphaSlider').value = a;
  document.getElementById('betaSlider').value = b;
  document.getElementById('gammaSlider').value = g;
  document.querySelectorAll('.chip-btn').forEach(c => c.classList.remove('active'));
  if (el) el.classList.add('active');
  updateBlendVisuals();
  loadMixerRecommendations();
}

['alphaSlider', 'betaSlider', 'gammaSlider', 'kSlider'].forEach(id => {
  document.getElementById(id).addEventListener('input', () => {
    STATE.alpha = parseFloat(document.getElementById('alphaSlider').value);
    STATE.beta = parseFloat(document.getElementById('betaSlider').value);
    STATE.gamma = parseFloat(document.getElementById('gammaSlider').value);
    STATE.k = parseInt(document.getElementById('kSlider').value, 10);
    updateBlendVisuals();
    clearTimeout(STATE.mixerTimer);
    STATE.mixerTimer = setTimeout(loadMixerRecommendations, 180);
  });
});

async function loadMixerRecommendations() {
  const grid = document.getElementById('mixerRecsGrid');
  const spinner = document.getElementById('mixerSpinner');
  spinner.style.display = 'block';
  document.getElementById('mixerTitle').textContent = `Top-${STATE.k} Personalized Picks for Reader #${STATE.currentUserId}`;

  const url = `/api/recommendations/user/${STATE.currentUserId}?k=${STATE.k}&alpha=${STATE.alpha}&beta=${STATE.beta}&gamma=${STATE.gamma}`;
  const res = await fetch(url);
  const data = await res.json();

  spinner.style.display = 'none';
  grid.innerHTML = '';
  data.recommendations.forEach((b, i) => grid.appendChild(createBookCardElement(b, i)));
}

// =========================================================================
// 5. COLD-START TASTE STUDIO
// =========================================================================
async function loadGatewayBooks() {
  const grid = document.getElementById('gatewayGrid');
  const res = await fetch('/api/books/gateway');
  const data = await res.json();
  STATE.gatewayBooks = data.books;
  renderGatewayGrid();
  runColdStart();
}

function renderGatewayGrid() {
  const grid = document.getElementById('gatewayGrid');
  grid.innerHTML = '';
  STATE.gatewayBooks.forEach(book => {
    const el = document.createElement('div');
    const selected = STATE.selectedGatewayIds.has(book.book_id);
    el.className = `gateway-item ${selected ? 'selected' : ''}`;
    el.innerHTML = `
      <div class="gateway-check">✓</div>
      <img src="${getCoverUrl(book)}" alt="${book.title}" />
      <div class="gateway-title">${book.title}</div>
    `;
    el.addEventListener('click', () => {
      if (STATE.selectedGatewayIds.has(book.book_id)) {
        if (STATE.selectedGatewayIds.size > 1) STATE.selectedGatewayIds.delete(book.book_id);
        else showToast('Select at least 1 gateway book.');
      } else {
        if (STATE.selectedGatewayIds.size < 5) STATE.selectedGatewayIds.add(book.book_id);
        else showToast('Maximum 5 gateway books allowed.');
      }
      renderGatewayGrid();
      updateGatewaySummary();
    });
    grid.appendChild(el);
  });
  updateGatewaySummary();
}

function updateGatewaySummary() {
  document.getElementById('gatewaySelectedCount').textContent = STATE.selectedGatewayIds.size;
  const titles = STATE.gatewayBooks
    .filter(b => STATE.selectedGatewayIds.has(b.book_id))
    .map(b => b.title.split('(')[0].trim());
  document.getElementById('coldSelectedTitles').textContent = titles.join('  •  ');
}

async function runColdStart() {
  const grid = document.getElementById('coldRecsGrid');
  grid.innerHTML = '<div class="section-sub">Synthesizing semantic taste centroid...</div>';
  const res = await fetch('/api/recommendations/cold-start', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ book_ids: Array.from(STATE.selectedGatewayIds), k: 10, beta: 0.65, gamma: 0.35 })
  });
  const data = await res.json();
  grid.innerHTML = '';
  data.recommendations.forEach((b, i) => grid.appendChild(createBookCardElement(b, i)));
}

// =========================================================================
// 6. CATALOG SEARCH & TWINS EXPLORER
// =========================================================================
async function runCatalogSearch() {
  const q = document.getElementById('catalogSearchInput').value;
  const genre = document.getElementById('genreFilterSelect').value;
  const res = await fetch(`/api/books?q=${encodeURIComponent(q)}&genre=${encodeURIComponent(genre)}&limit=12`);
  const data = await res.json();
  document.getElementById('explorerCount').textContent = `Found ${data.total.toLocaleString()} matching titles — click any book to inspect Collaborative & Content twins.`;
  const grid = document.getElementById('explorerResultsGrid');
  grid.innerHTML = '';
  data.books.forEach((b, i) => grid.appendChild(createBookCardElement(b, i)));
}

document.getElementById('catalogSearchInput').addEventListener('keydown', (e) => {
  if (e.key === 'Enter') runCatalogSearch();
});

// =========================================================================
// 7. SLIDE-OVER BOOK DRAWER & TWINS
// =========================================================================
async function openBookDrawer(bookSummary) {
  const drawer = document.getElementById('bookDrawer');
  const backdrop = document.getElementById('drawerBackdrop');
  const content = document.getElementById('drawerContent');
  drawer.classList.add('open');
  backdrop.classList.add('open');
  content.innerHTML = '<p style="color:#94A3B8; padding-top:40px;">Fetching neural book twin vectors...</p>';

  const res = await fetch(`/api/books/${bookSummary.book_id}`);
  const data = await res.json();
  const b = data.book;

  const hasScore = bookSummary.final !== undefined;
  const cfV = Number(bookSummary.cf || 0);
  const cbfV = Number(bookSummary.cbf || 0);
  const behV = Number(bookSummary.beh || 0);

  content.innerHTML = `
    <div class="drawer-hero">
      <img src="${getCoverUrl(b)}" alt="${b.title}" />
      <div>
        <h2 style="font-family:var(--font-display); margin-bottom:6px;">${b.title}</h2>
        <div style="color:#94A3B8; font-size:0.9rem; margin-bottom:10px;">by ${b.authors}</div>
        <div style="font-size:0.84rem; color:#FCD34D; margin-bottom:12px;">
          ★ ${Number(b.average_rating).toFixed(2)} (${Number(b.ratings_count || 0).toLocaleString()} ratings) • ${b.original_publication_year || ''}
        </div>
        <div class="card-tags-row">
          ${(b.top_tags || '').split(',').slice(0, 5).map(t => `<span class="mini-tag">${t.trim()}</span>`).join('')}
        </div>
      </div>
    </div>

    <div class="card-actions" style="margin-bottom:22px;">
      <button class="act-btn" onclick="emitQuickEvent(${STATE.currentUserId}, ${b.book_id}, 'view', '${b.title.replace(/'/g, '')}')">👁️ Log View (+1)</button>
      <button class="act-btn" onclick="emitQuickEvent(${STATE.currentUserId}, ${b.book_id}, 'click', '${b.title.replace(/'/g, '')}')">⚡ Log Click (+2)</button>
      <button class="act-btn like" onclick="emitQuickEvent(${STATE.currentUserId}, ${b.book_id}, 'wishlist', '${b.title.replace(/'/g, '')}')">❤️ Wishlist (+4)</button>
    </div>

    ${hasScore ? `
      <div class="glass-panel" style="margin-bottom:20px; padding:16px;">
        <h4 style="margin-bottom:10px;">🔍 Why This Book? (Normalized Signals)</h4>
        <div class="signal-mini-bars" style="margin-bottom:0;">
          <div class="sig-row"><span>CF</span><div class="sig-track"><div class="sig-fill cf" style="width:${Math.round(cfV*100)}%"></div></div><span>${cfV.toFixed(2)}</span></div>
          <div class="sig-row"><span>CBF</span><div class="sig-track"><div class="sig-fill cbf" style="width:${Math.round(cbfV*100)}%"></div></div><span>${cbfV.toFixed(2)}</span></div>
          <div class="sig-row"><span>BEH</span><div class="sig-track"><div class="sig-fill beh" style="width:${Math.round(behV*100)}%"></div></div><span>${behV.toFixed(2)}</span></div>
        </div>
      </div>
    ` : ''}

    <h4 style="margin-top:16px;">👥 Collaborative Twins (Item-KNN Cosine)</h4>
    <div class="twin-list" id="cfTwinList"></div>

    <h4 style="margin-top:22px;">📖 Content Twins (TF-IDF Semantic Match)</h4>
    <div class="twin-list" id="cbfTwinList"></div>
  `;

  const renderTwins = (containerId, list) => {
    const box = document.getElementById(containerId);
    list.slice(0, 4).forEach(item => {
      const div = document.createElement('div');
      div.className = 'twin-item';
      div.innerHTML = `
        <img src="${getCoverUrl(item)}" alt="${item.title}" />
        <div style="flex:1;">
          <div style="font-weight:700; font-size:0.86rem;">${item.title}</div>
          <div style="font-size:0.76rem; color:#94A3B8;">${item.authors}</div>
        </div>
        <code style="font-size:0.75rem; color:#A5B4FC;">Sim ${(item.similarity * 100).toFixed(0)}%</code>
      `;
      div.addEventListener('click', () => openBookDrawer(item));
      box.appendChild(div);
    });
  };

  renderTwins('cfTwinList', data.collaborative_similar_books);
  renderTwins('cbfTwinList', data.content_similar_books);
}

function closeBookDrawer() {
  document.getElementById('bookDrawer').classList.remove('open');
  document.getElementById('drawerBackdrop').classList.remove('open');
}

// =========================================================================
// 8. LIVE TELEMETRY EVENTS & INTERACTIVE DECAY CANVAS
// =========================================================================
async function emitQuickEvent(userId, bookId, eventType, bookTitle) {
  const res = await fetch('/api/events', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ user_id: userId, book_id: bookId, event_type: eventType })
  });
  const data = await res.json();
  showToast(`Logged ${eventType.toUpperCase()} (#${data.event_id}) on "${bookTitle.slice(0, 26)}..."`);
  if (STATE.currentView === 'home') loadTrending();
  if (STATE.currentView === 'mixer') loadMixerRecommendations();
}

function selectEventType(btn) {
  document.querySelectorAll('.ev-choice').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  STATE.selectedEventType = btn.dataset.type;
}

async function emitCustomEvent() {
  const uid = parseInt(document.getElementById('evUserId').value, 10);
  const bid = parseInt(document.getElementById('evBookId').value, 10);
  const res = await fetch('/api/events', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ user_id: uid, book_id: bid, event_type: STATE.selectedEventType })
  });
  const data = await res.json();
  const feed = document.getElementById('liveEventFeed');
  const item = document.createElement('div');
  item.className = 'feed-item';
  item.textContent = `[SQLite #${data.event_id}] User ${uid} → ${STATE.selectedEventType.toUpperCase()} Book #${bid} | Trending Velocity: ${data.new_trending_score}`;
  feed.prepend(item);
  showToast(`Event #${data.event_id} persisted to recsys.db!`);
}

function drawDecayCurve(hoverDay = null) {
  const canvas = document.getElementById('decayCanvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const w = canvas.width = canvas.parentElement.clientWidth - 44;
  const h = canvas.height = 280;
  ctx.clearRect(0, 0, w, h);

  const padL = 42, padR = 20, padT = 20, padB = 34;
  const pw = w - padL - padR;
  const ph = h - padT - padB;
  const lambda = Math.log(2) / 30;

  // Grid lines
  ctx.strokeStyle = 'rgba(148,163,184,0.12)';
  ctx.lineWidth = 1;
  [0, 0.25, 0.5, 0.75, 1].forEach(val => {
    const y = padT + ph * (1 - val);
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
    ctx.fillStyle = '#64748B';
    ctx.font = '11px JetBrains Mono';
    ctx.fillText(val.toFixed(2), 4, y + 4);
  });

  // Decay Curve Gradient Fill
  ctx.beginPath();
  for (let d = 0; d <= 90; d++) {
    const x = padL + (d / 90) * pw;
    const y = padT + ph * (1 - Math.exp(-lambda * d));
    if (d === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.strokeStyle = '#F59E0B';
  ctx.lineWidth = 3;
  ctx.stroke();

  // Interactive cursor marker
  if (hoverDay !== null) {
    const d = Math.max(0, Math.min(90, hoverDay));
    const mult = Math.exp(-lambda * d);
    const x = padL + (d / 90) * pw;
    const y = padT + ph * (1 - mult);

    ctx.beginPath();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = '#38BDF8';
    ctx.moveTo(x, padT); ctx.lineTo(x, padT + ph);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.beginPath();
    ctx.arc(x, y, 6, 0, Math.PI * 2);
    ctx.fillStyle = '#38BDF8';
    ctx.fill();

    document.getElementById('decayHoverReadout').textContent = `Day ${Math.round(d)} → ${mult.toFixed(3)}x weight`;
  }
}

document.getElementById('decayCanvas').addEventListener('mousemove', (e) => {
  const rect = e.target.getBoundingClientRect();
  const padL = 42, padR = 20;
  const relX = e.clientX - rect.left - padL;
  const pw = rect.width - padL - padR;
  const day = Math.max(0, Math.min(90, (relX / pw) * 90));
  drawDecayCurve(day);
});

// =========================================================================
// 9. READER HISTORY MODAL & METRICS BENCHMARKS
// =========================================================================
async function toggleHistoryModal() {
  const modal = document.getElementById('historyModal');
  if (modal.classList.contains('open')) {
    modal.classList.remove('open');
    return;
  }
  modal.classList.add('open');
  document.getElementById('historyModalTitle').textContent = `Reader #${STATE.currentUserId} History & Live Telemetry`;
  const body = document.getElementById('historyModalBody');
  body.innerHTML = 'Loading SQLite history...';

  const res = await fetch(`/api/users/${STATE.currentUserId}/history`);
  const data = await res.json();
  body.innerHTML = `
    <p class="section-sub" style="margin-bottom:14px;">Total rated books in training split: <strong>${data.total_rated}</strong></p>
    <h4 style="margin-bottom:8px;">Top Rated Books</h4>
    <div class="twin-list" style="margin-bottom:20px;">
      ${data.ratings.slice(0, 8).map(r => `
        <div class="twin-item">
          <img src="${getCoverUrl(r)}" alt="${r.title}" />
          <div style="flex:1;">
            <div style="font-weight:700;">${r.title}</div>
            <div style="font-size:0.78rem; color:#94A3B8;">${r.authors}</div>
          </div>
          <span class="sig sig-beh">★ ${r.rating}</span>
        </div>
      `).join('')}
    </div>
    <h4 style="margin-bottom:8px;">Recent Telemetry Events</h4>
    <div class="event-feed" style="max-height:160px;">
      ${data.recent_events.map(ev => `
        <div class="feed-item">
          ${ev.is_simulated ? '[SIM]' : '[LIVE]'} ${ev.event_type.toUpperCase()} — ${ev.title || 'Book #' + ev.book_id} (weight ${ev.weight})
        </div>
      `).join('')}
    </div>
  `;
}

async function loadMetrics() {
  const res = await fetch('/api/metrics');
  const data = await res.json();
  const rows = data.results;
  const mainRows = rows.slice(0, 5);
  const maxNdcg = Math.max(...mainRows.map(r => r['NDCG@10'] || 0), 0.18);

  document.getElementById('benchmarkBars').innerHTML = mainRows.map(r => {
    const val = Number(r['NDCG@10'] || 0);
    const pct = (val / maxNdcg) * 100;
    return `
      <div class="bench-row">
        <span>${r.Model}</span>
        <div class="bench-track"><div class="bench-fill" style="width:${pct}%"></div></div>
        <code>${val.toFixed(4)}</code>
      </div>
    `;
  }).join('');

  const tbody = document.querySelector('#metricsTable tbody');
  tbody.innerHTML = rows.map(r => {
    const isHybrid = r.Model.includes('Hybrid');
    const fmt = v => (v === null || v === undefined) ? '—' : Number(v).toFixed(4);
    return `
      <tr class="${isHybrid ? 'hybrid-row' : ''}">
        <td>${r.Model}</td>
        <td>${fmt(r['P@5'])}</td>
        <td>${fmt(r['NDCG@5'])}</td>
        <td>${fmt(r['P@10'])}</td>
        <td>${fmt(r['R@10'])}</td>
        <td>${fmt(r['NDCG@10'])}</td>
        <td>${fmt(r['MAP@10'])}</td>
        <td>${fmt(r['NDCG@20'])}</td>
        <td>${fmt(r['R@20'])}</td>
      </tr>
    `;
  }).join('');
}

// =========================================================================
// 10. TOAST NOTIFICATIONS & BOOTSTRAP
// =========================================================================
function showToast(msg) {
  const stack = document.getElementById('toastStack');
  const el = document.createElement('div');
  el.className = 'toast-item';
  el.textContent = `✨ ${msg}`;
  stack.appendChild(el);
  setTimeout(() => { el.remove(); }, 3400);
}

window.addEventListener('DOMContentLoaded', () => {
  initNeuralCanvas();
  checkApiHealth();
  loadTrending();
  loadSampleUsers();
  updateBlendVisuals();
});
