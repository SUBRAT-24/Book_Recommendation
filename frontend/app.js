// BookMind AI • Dual-Engine Frontend Application Logic
// Automatically operates in Live FastAPI Mode when connected to a backend,
// OR seamlessly in Static Edge Mode (GitHub Pages / Hugging Face Static Space)
// computing real multi-signal rankings, cold-start cosine blends, and twins client-side.

const STATE = {
  mode: 'detecting', // 'api' | 'static'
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

const STATIC_CACHE = {
  catalog: null,
  catalogMap: null,
  users: null,
  trending: null,
  gateway: null,
  twins: null,
  metrics: null
};

// =========================================================================
// 0. DUAL-MODE DATA LAYER (API + STATIC EDGE ENGINE)
// =========================================================================
async function loadStaticJson(name) {
  if (!STATIC_CACHE[name]) {
    const res = await fetch(`static_data/${name}.json`);
    STATIC_CACHE[name] = await res.json();
    if (name === 'catalog') {
      STATIC_CACHE.catalogMap = new Map(STATIC_CACHE.catalog.map(b => [b.book_id, b]));
    }
  }
  return STATIC_CACHE[name];
}

function getLocalEvents() {
  try {
    return JSON.parse(localStorage.getItem('bookmind_events') || '[]');
  } catch {
    return [];
  }
}

function saveLocalEvent(userId, bookId, eventType) {
  const weights = { view: 1.0, click: 2.0, wishlist: 4.0, high_rating: 5.0 };
  const events = getLocalEvents();
  const newEv = {
    event_id: 900000 + events.length + 1,
    user_id: Number(userId),
    book_id: Number(bookId),
    event_type: eventType,
    weight: weights[eventType] || 1.0,
    timestamp: new Date().toISOString(),
    days_ago: 0.0,
    is_simulated: 0
  };
  events.unshift(newEv);
  localStorage.setItem('bookmind_events', JSON.stringify(events.slice(0, 100)));
  return newEv;
}

const DATA_CLIENT = {
  async init() {
    const textEl = document.getElementById('apiHealthText');
    try {
      const controller = new AbortController();
      const id = setTimeout(() => controller.abort(), 1400);
      const res = await fetch('api/health', { signal: controller.signal });
      clearTimeout(id);
      if (res.ok) {
        const data = await res.json();
        if (data.status === 'healthy') {
          STATE.mode = 'api';
          textEl.textContent = `FastAPI Live • ${data.total_books.toLocaleString()} Books`;
          return;
        }
      }
    } catch {
      // Fallback cleanly to Static Edge Mode
    }
    STATE.mode = 'static';
    await Promise.all([loadStaticJson('trending'), loadStaticJson('users'), loadStaticJson('catalog')]);
    textEl.textContent = `Static Edge Live • ${STATIC_CACHE.catalog.length.toLocaleString()} Books`;
  },

  async getTrending(k = 5) {
    if (STATE.mode === 'api') {
      const res = await fetch(`api/trending?k=${k}`);
      return await res.json();
    }
    const base = await loadStaticJson('trending');
    const localEvs = getLocalEvents();
    const boostMap = {};
    localEvs.forEach(e => { boostMap[e.book_id] = (boostMap[e.book_id] || 0) + e.weight; });
    const list = base.trending_books.map(b => ({
      ...b,
      trending_score: (b.trending_score || 0) + (boostMap[b.book_id] || 0)
    })).sort((a, b) => b.trending_score - a.trending_score);
    return { k, trending_books: list.slice(0, k) };
  },

  async getSampleUsers() {
    if (STATE.mode === 'api') {
      const res = await fetch('api/users/samples');
      return await res.json();
    }
    return await loadStaticJson('users');
  },

  async getUserHistory(userId) {
    if (STATE.mode === 'api') {
      const res = await fetch(`api/users/${userId}/history`);
      return await res.json();
    }
    const data = await loadStaticJson('users');
    const catalogMap = STATIC_CACHE.catalogMap;
    const u = data.users.find(x => x.user_id === Number(userId)) || data.users[0];
    const localEvs = getLocalEvents()
      .filter(e => e.user_id === Number(userId))
      .map(e => ({ ...e, title: catalogMap?.get(e.book_id)?.title || `Book #${e.book_id}` }));
    return {
      user_id: u.user_id,
      total_rated: u.total_rated,
      ratings: u.ratings,
      recent_events: [...localEvs, ...u.recent_events].slice(0, 15)
    };
  },

  async getUserRecommendations(userId, k, alpha, beta, gamma) {
    if (STATE.mode === 'api') {
      const res = await fetch(`api/recommendations/user/${userId}?k=${k}&alpha=${alpha}&beta=${beta}&gamma=${gamma}`);
      return await res.json();
    }
    const data = await loadStaticJson('users');
    const u = data.users.find(x => x.user_id === Number(userId)) || data.users[0];
    const sum = alpha + beta + gamma || 1;
    const wCf = alpha / sum, wCbf = beta / sum, wBeh = gamma / sum;
    const localBoosts = {};
    getLocalEvents().filter(e => e.user_id === Number(userId)).forEach(e => {
      localBoosts[e.book_id] = (localBoosts[e.book_id] || 0) + 0.08 * e.weight;
    });

    const scored = u.candidates.map(c => {
      const behAdj = Math.min(1.0, c.beh + (localBoosts[c.book_id] || 0));
      const final = (wCf * c.cf) + (wCbf * c.cbf) + (wBeh * behAdj);
      return { ...c, beh: behAdj, final };
    }).sort((a, b) => b.final - a.final);

    return { user_id: userId, k, recommendations: scored.slice(0, k) };
  },

  async getGatewayBooks() {
    if (STATE.mode === 'api') {
      const res = await fetch('api/books/gateway');
      return await res.json();
    }
    const gw = await loadStaticJson('gateway');
    return { books: gw.books };
  },

  async getColdStartRecommendations(bookIds, k = 10, beta = 0.65, gamma = 0.35) {
    if (STATE.mode === 'api') {
      const res = await fetch('api/recommendations/cold-start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ book_ids: bookIds, k, beta, gamma })
      });
      return await res.json();
    }
    await loadStaticJson('catalog');
    const gw = await loadStaticJson('gateway');
    const selectedSet = new Set(bookIds);
    const cbfAccum = {};

    bookIds.forEach(gid => {
      const pairs = gw.seed_sims[String(gid)] || [];
      pairs.forEach(([bid, sim]) => {
        if (!selectedSet.has(bid)) {
          cbfAccum[bid] = (cbfAccum[bid] || 0) + sim;
        }
      });
    });

    const maxCbf = Math.max(...Object.values(cbfAccum), 0.01);
    const results = Object.entries(cbfAccum).map(([bidStr, rawCbf]) => {
      const bid = Number(bidStr);
      const book = STATIC_CACHE.catalogMap.get(bid);
      if (!book) return null;
      const cbfNorm = rawCbf / maxCbf;
      const behNorm = gw.beh_scores[bidStr] || 0.1;
      const final = beta * cbfNorm + gamma * behNorm;
      return { ...book, cf: 0.0, cbf: cbfNorm, beh: behNorm, final };
    }).filter(Boolean).sort((a, b) => b.final - a.final);

    return { onboarding_books: bookIds, k, recommendations: results.slice(0, k) };
  },

  async searchBooks(q, genre, limit = 12) {
    if (STATE.mode === 'api') {
      const res = await fetch(`api/books?q=${encodeURIComponent(q)}&genre=${encodeURIComponent(genre)}&limit=${limit}`);
      return await res.json();
    }
    const catalog = await loadStaticJson('catalog');
    const qNorm = (q || '').trim().toLowerCase();
    const gNorm = (genre || 'all').trim().toLowerCase();
    const filtered = catalog.filter(b => {
      const matchQ = !qNorm || b.title.toLowerCase().includes(qNorm) || b.authors.toLowerCase().includes(qNorm);
      const matchG = gNorm === 'all' || (b.top_tags || '').toLowerCase().includes(gNorm);
      return matchQ && matchG;
    });
    return { total: filtered.length, books: filtered.slice(0, limit) };
  },

  async getBookDetails(bookId) {
    if (STATE.mode === 'api') {
      const res = await fetch(`api/books/${bookId}`);
      return await res.json();
    }
    await Promise.all([loadStaticJson('catalog'), loadStaticJson('twins')]);
    const catalogMap = STATIC_CACHE.catalogMap;
    const book = catalogMap.get(Number(bookId));
    const entry = STATIC_CACHE.twins[String(bookId)];

    const mapPairs = (pairs) => (pairs || []).map(([bid, sim]) => {
      const item = catalogMap.get(bid);
      return item ? { ...item, similarity: sim } : null;
    }).filter(Boolean);

    if (entry) {
      return {
        book,
        collaborative_similar_books: mapPairs(entry.cf),
        content_similar_books: mapPairs(entry.cbf)
      };
    }

    // Dynamic Jaccard tag fallback across catalog for any uncached book ID
    const targetTags = new Set((book.top_tags || '').split(',').map(s => s.trim()).filter(Boolean));
    const scored = [];
    for (const cand of STATIC_CACHE.catalog) {
      if (cand.book_id === book.book_id) continue;
      const cTags = (cand.top_tags || '').split(',').map(s => s.trim()).filter(Boolean);
      const overlap = cTags.filter(t => targetTags.has(t)).length;
      if (overlap > 0) {
        const union = targetTags.size + cTags.length - overlap;
        scored.push({ ...cand, similarity: Number((overlap / Math.max(union, 1)).toFixed(3)) });
      }
    }
    scored.sort((a, b) => b.similarity - a.similarity);
    return {
      book,
      collaborative_similar_books: scored.slice(0, 4),
      content_similar_books: scored.slice(0, 4)
    };
  },

  async logEvent(userId, bookId, eventType) {
    if (STATE.mode === 'api') {
      const res = await fetch('api/events', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ user_id: userId, book_id: bookId, event_type: eventType })
      });
      return await res.json();
    }
    const ev = saveLocalEvent(userId, bookId, eventType);
    const tr = await this.getTrending(20);
    const match = tr.trending_books.find(b => b.book_id === Number(bookId));
    return {
      status: 'success',
      event_id: ev.event_id,
      user_id: userId,
      book_id: bookId,
      event_type: eventType,
      new_trending_score: Number((match?.trending_score || ev.weight).toFixed(2))
    };
  },

  async getMetrics() {
    if (STATE.mode === 'api') {
      const res = await fetch('api/metrics');
      return await res.json();
    }
    return await loadStaticJson('metrics');
  }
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
// 2. NAVIGATION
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

function createBookCardElement(book, idx) {
  const card = document.createElement('div');
  card.className = 'book-card-3d';
  card.style.animationDelay = `${Math.min(idx * 45, 450)}ms`;

  const tags = (book.top_tags || '').split(',').map(t => t.trim()).filter(Boolean).slice(0, 3);
  const scoreLabel = book.final !== undefined
    ? `${(book.final * 100).toFixed(0)}% Match`
    : (book.trending_score !== undefined ? `🔥 ${Number(book.trending_score).toFixed(0)}` : `★ ${Number(book.average_rating || 0).toFixed(2)}`);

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
  const data = await DATA_CLIENT.getTrending(5);
  grid.innerHTML = '';
  data.trending_books.forEach((b, i) => grid.appendChild(createBookCardElement(b, i)));
}

async function loadSampleUsers() {
  const select = document.getElementById('userSelect');
  const data = await DATA_CLIENT.getSampleUsers();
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
    STATE.mixerTimer = setTimeout(loadMixerRecommendations, 120);
  });
});

async function loadMixerRecommendations() {
  const grid = document.getElementById('mixerRecsGrid');
  const spinner = document.getElementById('mixerSpinner');
  spinner.style.display = 'block';
  document.getElementById('mixerTitle').textContent = `Top-${STATE.k} Personalized Picks for Reader #${STATE.currentUserId}`;

  const data = await DATA_CLIENT.getUserRecommendations(STATE.currentUserId, STATE.k, STATE.alpha, STATE.beta, STATE.gamma);

  spinner.style.display = 'none';
  grid.innerHTML = '';
  data.recommendations.forEach((b, i) => grid.appendChild(createBookCardElement(b, i)));
}

// =========================================================================
// 5. COLD-START TASTE STUDIO
// =========================================================================
async function loadGatewayBooks() {
  const data = await DATA_CLIENT.getGatewayBooks();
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
  const data = await DATA_CLIENT.getColdStartRecommendations(Array.from(STATE.selectedGatewayIds), 10, 0.65, 0.35);
  grid.innerHTML = '';
  data.recommendations.forEach((b, i) => grid.appendChild(createBookCardElement(b, i)));
}

// =========================================================================
// 6. CATALOG SEARCH & TWINS EXPLORER
// =========================================================================
async function runCatalogSearch() {
  const q = document.getElementById('catalogSearchInput').value;
  const genre = document.getElementById('genreFilterSelect').value;
  const data = await DATA_CLIENT.searchBooks(q, genre, 12);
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

  const data = await DATA_CLIENT.getBookDetails(bookSummary.book_id);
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
  const data = await DATA_CLIENT.logEvent(userId, bookId, eventType);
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
  const data = await DATA_CLIENT.logEvent(uid, bid, STATE.selectedEventType);
  const feed = document.getElementById('liveEventFeed');
  const item = document.createElement('div');
  item.className = 'feed-item';
  const storeTag = STATE.mode === 'api' ? 'SQLite' : 'EdgeLog';
  item.textContent = `[${storeTag} #${data.event_id}] User ${uid} → ${STATE.selectedEventType.toUpperCase()} Book #${bid} | Velocity: ${data.new_trending_score}`;
  feed.prepend(item);
  showToast(`Event #${data.event_id} persisted!`);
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

  ctx.strokeStyle = 'rgba(148,163,184,0.12)';
  ctx.lineWidth = 1;
  [0, 0.25, 0.5, 0.75, 1].forEach(val => {
    const y = padT + ph * (1 - val);
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
    ctx.fillStyle = '#64748B';
    ctx.font = '11px JetBrains Mono';
    ctx.fillText(val.toFixed(2), 4, y + 4);
  });

  ctx.beginPath();
  for (let d = 0; d <= 90; d++) {
    const x = padL + (d / 90) * pw;
    const y = padT + ph * (1 - Math.exp(-lambda * d));
    if (d === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.strokeStyle = '#F59E0B';
  ctx.lineWidth = 3;
  ctx.stroke();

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
  body.innerHTML = 'Loading history...';

  const data = await DATA_CLIENT.getUserHistory(STATE.currentUserId);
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
  const data = await DATA_CLIENT.getMetrics();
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

window.addEventListener('DOMContentLoaded', async () => {
  initNeuralCanvas();
  updateBlendVisuals();
  await DATA_CLIENT.init();
  loadTrending();
  loadSampleUsers();
});
