/* =====================================================================
   BookVerse — Personalized Hybrid Book Discovery Frontend
   Full-stack JWT REST API Client + Static Edge Fallback (GitHub Pages)
   ===================================================================== */

const API_BASE = (() => {
  const host = window.location.hostname;
  const proto = window.location.protocol;
  if (proto === 'file:') return 'http://127.0.0.1:8000';
  if ((host === '127.0.0.1' || host === 'localhost') && window.location.port !== '8000') {
    return 'http://127.0.0.1:8000';
  }
  return '';
})();

const GENRE_PATTERNS = {
  Fiction: /\b(fiction|classics|literature|novels|contemporary)\b/i,
  Mystery: /\b(mystery|thriller|crime|suspense|detective|horror)\b/i,
  Romance: /\b(romance|love|contemporary-romance|chick-lit)\b/i,
  'Science Fiction': /\b(sci-fi|science-fiction|science fiction|scifi|dystopian|dystopia|cyberpunk|space)\b/i,
  Fantasy: /\b(fantasy|magic|paranormal|dragons|vampires|urban-fantasy)\b/i,
  Technology: /\b(technology|programming|computer|coding|software|science|nonfiction|non-fiction|tech)\b/i,
  'Self-Development': /\b(self-help|self help|psychology|philosophy|productivity|business|biography|leadership|memoir)\b/i,
};

const STARTER_BOOK_IDS = [1, 2, 3, 4, 10, 11, 17, 24, 25, 47, 84, 100];

const STATE = {
  mode: 'api', // 'api' when FastAPI responds, 'static' on GitHub Pages
  currentView: 'home',
  prevView: 'home',
  token: localStorage.getItem('bv_token') || null,
  user: (() => {
    try {
      return JSON.parse(localStorage.getItem('bv_user') || 'null');
    } catch {
      return null;
    }
  })(),
  wishlistIds: new Set(),
  homeCategory: 'All Books',
  homeRecMode: 'hybrid',
  exploreCategory: 'All Books',
  explorePage: 1,
  explorePageSize: 12,
  recPageMode: 'hybrid',
  selectedStarterIds: new Set(),
  detailsBookId: null,
  pendingRating: 0,
  searchTimers: {},
  bookCache: new Map(),
  staticData: {
    loaded: false,
    catalog: [],
    catalogMap: new Map(),
    trending: [],
    users: [],
    gateway: { books: [], seed_sims: {}, beh_scores: {} },
    twins: {},
    metrics: [],
  },
};

/* ==================== SAFE UTILITIES ==================== */
function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function makeTypographicCover(title = 'BookVerse', author = '') {
  const safeT = String(title).replace(/[<>&"']/g, '').slice(0, 32) || 'BookVerse Edition';
  const safeA = String(author).replace(/[<>&"']/g, '').slice(0, 26);
  const palettes = [
    ['#132238', '#5B4AE6'],
    ['#1E293B', '#0F766E'],
    ['#311042', '#7C3AED'],
    ['#3B1D1A', '#C2410C'],
    ['#0F2942', '#2563EB'],
  ];
  const hash = [...safeT].reduce((acc, ch) => acc + ch.charCodeAt(0), 0);
  const [c1, c2] = palettes[hash % palettes.length];
  const words = safeT.split(/\s+/);
  const line1 = words.slice(0, 3).join(' ');
  const line2 = words.slice(3, 6).join(' ');
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 240 360">
    <defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="${c1}"/><stop offset="100%" stop-color="${c2}"/>
    </linearGradient></defs>
    <rect width="240" height="360" rx="10" fill="url(#g)"/>
    <rect x="14" y="16" width="212" height="328" rx="6" fill="none" stroke="rgba(255,255,255,0.22)"/>
    <text x="26" y="54" fill="rgba(255,255,255,0.68)" font-family="Georgia,serif" font-size="11" letter-spacing="2">BOOKVERSE EDITION</text>
    <text x="26" y="148" fill="#FFFFFF" font-family="Georgia,serif" font-weight="700" font-size="20">${line1}</text>
    ${line2 ? `<text x="26" y="176" fill="#FFFFFF" font-family="Georgia,serif" font-weight="700" font-size="18">${line2}</text>` : ''}
    <line x1="26" y1="265" x2="110" y2="265" stroke="rgba(255,255,255,0.45)" stroke-width="2"/>
    <text x="26" y="302" fill="rgba(255,255,255,0.88)" font-family="sans-serif" font-size="13">${safeA}</text>
  </svg>`;
  return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`;
}

function safeCover(book) {
  const url = String(book?.image_url || '').trim();
  if (!url || url.includes('nophoto') || url.endsWith('null')) {
    return makeTypographicCover(book?.title, book?.authors);
  }
  return url;
}

function handleCoverError(img, title, authors) {
  img.onerror = null;
  img.src = makeTypographicCover(title, authors);
}

function inferGenre(book) {
  if (book?.genres && String(book.genres).trim()) {
    return String(book.genres).split(',')[0].trim();
  }
  const tags = String(book?.top_tags || '');
  for (const [genre, regex] of Object.entries(GENRE_PATTERNS)) {
    if (regex.test(tags)) return genre;
  }
  return 'General Reading';
}

function formatCompact(n) {
  const num = Number(n || 0);
  if (num >= 1000000) return `${(num / 1000000).toFixed(2)}M`;
  if (num >= 10000) return `${num.toLocaleString()}+`;
  return num.toLocaleString();
}

function showToast(message) {
  const stack = document.getElementById('toastStack');
  if (!stack) return;
  const el = document.createElement('div');
  el.className = 'bv-toast';
  el.textContent = message;
  stack.appendChild(el);
  setTimeout(() => {
    el.style.opacity = '0';
    el.style.transform = 'translateY(8px)';
    el.style.transition = 'all 0.25s ease';
    setTimeout(() => el.remove(), 260);
  }, 3200);
}

/* ==================== API CLIENT WITH JWT AUTH ==================== */
async function authFetch(path, options = {}) {
  const headers = { ...(options.headers || {}) };
  if (STATE.token && !headers.Authorization) {
    headers.Authorization = `Bearer ${STATE.token}`;
  }
  if (options.body && typeof options.body === 'string' && !headers['Content-Type']) {
    headers['Content-Type'] = 'application/json';
  }
  const resp = await fetch(`${API_BASE}${path}`, { ...options, headers });
  if (resp.status === 401 && STATE.token && !path.includes('/auth/login') && !path.includes('/auth/password')) {
    clearSessionState();
  }
  return resp;
}

function saveSessionState(token, user) {
  STATE.token = token || null;
  STATE.user = user || null;
  if (token) localStorage.setItem('bv_token', token);
  else localStorage.removeItem('bv_token');
  if (user) localStorage.setItem('bv_user', JSON.stringify(user));
  else localStorage.removeItem('bv_user');
  updateAuthUI();
}

function clearSessionState() {
  STATE.token = null;
  STATE.user = null;
  STATE.wishlistIds = new Set();
  localStorage.removeItem('bv_token');
  localStorage.removeItem('bv_user');
  updateAuthUI();
}

function getStaticStore() {
  try {
    return JSON.parse(localStorage.getItem('bv_static_store') || '{}');
  } catch {
    return {};
  }
}

function saveStaticStore(store) {
  localStorage.setItem('bv_static_store', JSON.stringify(store));
}

/* ==================== THEME, NAVIGATION & REVEAL ==================== */
function initTheme() {
  const saved = localStorage.getItem('bv_theme') || 'light';
  document.documentElement.setAttribute('data-theme', saved);
  const icon = document.getElementById('themeIcon');
  if (icon) icon.textContent = saved === 'dark' ? '☀️' : '🌙';
}

function toggleTheme() {
  const curr = document.documentElement.getAttribute('data-theme') || 'light';
  const next = curr === 'dark' ? 'light' : 'dark';
  document.documentElement.setAttribute('data-theme', next);
  localStorage.setItem('bv_theme', next);
  const icon = document.getElementById('themeIcon');
  if (icon) icon.textContent = next === 'dark' ? '☀️' : '🌙';
}

function toggleMobileMenu() {
  const menu = document.getElementById('mobileMenu');
  if (menu) menu.classList.toggle('open');
}

function updateAuthUI() {
  const loggedIn = Boolean(STATE.user);
  const isAdmin = STATE.user?.role === 'admin';

  const guestBtns = document.getElementById('guestNavBtns');
  const userBtns = document.getElementById('userNavBtns');
  if (guestBtns) guestBtns.style.display = loggedIn ? 'none' : 'flex';
  if (userBtns) userBtns.style.display = loggedIn ? 'flex' : 'none';

  const navDash = document.getElementById('navDashboardBtn');
  const mobDash = document.getElementById('mobileDashboardLink');
  if (navDash) navDash.style.display = loggedIn ? 'inline-flex' : 'none';
  if (mobDash) mobDash.style.display = loggedIn ? 'block' : 'none';

  const navAdm = document.getElementById('navAdminBtn');
  const mobAdm = document.getElementById('mobileAdminLink');
  if (navAdm) navAdm.style.display = isAdmin ? 'inline-flex' : 'none';
  if (mobAdm) mobAdm.style.display = isAdmin ? 'block' : 'none';

  if (loggedIn) {
    const name = STATE.user.display_name || STATE.user.username || 'Reader';
    const nameEl = document.getElementById('navUserName');
    const initEl = document.getElementById('navUserInitial');
    if (nameEl) nameEl.textContent = name;
    if (initEl) initEl.textContent = name.trim().charAt(0).toUpperCase() || 'R';
  }

  const stripBtn = document.getElementById('homeStripAuthBtn');
  if (stripBtn) {
    if (loggedIn) {
      stripBtn.textContent = 'Go to My Dashboard →';
      stripBtn.onclick = () => navigate('dashboard');
    } else {
      stripBtn.textContent = 'Create Free Account →';
      stripBtn.onclick = () => openAuthModal('register');
    }
  }

  const mobAuth = document.getElementById('mobileAuthRow');
  if (mobAuth) {
    mobAuth.innerHTML = loggedIn
      ? `<button class="bv-btn-secondary" onclick="openProfileSettingsModal(); toggleMobileMenu()">Profile</button>
         <button class="bv-btn-ghost" onclick="signOut(); toggleMobileMenu()">Logout</button>`
      : `<button class="bv-btn-ghost" onclick="openAuthModal('login'); toggleMobileMenu()">Login</button>
         <button class="bv-btn-primary" onclick="openAuthModal('register'); toggleMobileMenu()">Get Started</button>`;
  }
}

function navigate(viewName) {
  if ((viewName === 'dashboard' || viewName === 'onboarding') && !STATE.user) {
    showToast('Please sign in or create an account to continue.');
    openAuthModal('login');
    return;
  }
  if (viewName === 'admin' && STATE.user?.role !== 'admin') {
    showToast('Administrator privileges are required for the Admin Portal.');
    return;
  }

  if (viewName !== 'book-details') {
    STATE.prevView = viewName;
  }
  STATE.currentView = viewName;

  document.querySelectorAll('.bv-view').forEach((v) => v.classList.remove('active'));
  const target = document.getElementById(`view-${viewName}`);
  if (target) target.classList.add('active');

  document.querySelectorAll('.bv-nav-link').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.nav === viewName);
  });

  const mob = document.getElementById('mobileMenu');
  if (mob) mob.classList.remove('open');

  window.scrollTo({ top: 0, behavior: 'smooth' });

  if (viewName === 'home') {
    loadPlatformStats();
    loadHomeFeatured(STATE.homeCategory);
    loadHomeRecommendations(STATE.homeRecMode);
  } else if (viewName === 'explore') {
    runExploreSearch(STATE.explorePage || 1);
  } else if (viewName === 'recommendations') {
    loadRecommendationsPage();
  } else if (viewName === 'onboarding') {
    initOnboardingView();
  } else if (viewName === 'dashboard') {
    loadUserDashboard();
  } else if (viewName === 'admin') {
    loadAdminDashboard();
  } else if (viewName === 'insights') {
    loadInsightsView();
  }
}

function scrollToSection(sectionId) {
  if (STATE.currentView !== 'home') {
    navigate('home');
    setTimeout(() => {
      document.getElementById(sectionId)?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }, 120);
  } else {
    document.getElementById(sectionId)?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }
}

function setupRevealObserver() {
  const reveals = document.querySelectorAll('.reveal');
  if (!('IntersectionObserver' in window)) {
    reveals.forEach((el) => el.classList.add('in-view'));
    return;
  }
  const io = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.add('in-view');
          io.unobserve(entry.target);
        }
      });
    },
    { threshold: 0.08 }
  );
  reveals.forEach((el) => io.observe(el));
}

/* ==================== SKELETON & BOOK CARDS ==================== */
function renderSkeletons(containerId, count = 4) {
  const el = document.getElementById(containerId);
  if (!el) return;
  el.innerHTML = Array.from({ length: count })
    .map(
      () => `<div class="bv-skeleton-card">
        <div class="bv-skel-box"></div>
        <div class="bv-skel-line" style="width:70%;"></div>
        <div class="bv-skel-line" style="width:45%;"></div>
      </div>`
    )
    .join('');
}

function renderBookCardHtml(book, options = {}) {
  const bid = Number(book.book_id);
  STATE.bookCache.set(bid, book);
  const inWishlist = STATE.wishlistIds.has(bid);
  const genre = escapeHtml(inferGenre(book));
  const rating = Number(book.average_rating || 0).toFixed(2);
  const title = escapeHtml(book.title || 'Untitled');
  const authors = escapeHtml(book.authors || 'Unknown Author');
  const coverUrl = safeCover(book);
  const reasonText = book.reason || options.reason;
  const matchBadge =
    typeof book.final === 'number' && options.showMatch
      ? `${Math.round(Math.min(0.99, Math.max(0.5, book.final)) * 100)}% Match`
      : '';

  return `<article class="bv-book-card">
    <div class="bv-cover-box" onclick="handleBookClick(${bid})">
      <img src="${escapeHtml(coverUrl)}" alt="${title}" loading="lazy"
           onerror="handleCoverError(this, '${escapeHtml(title)}', '${escapeHtml(authors)}')">
      <button type="button" class="bv-fav-btn ${inWishlist ? 'active' : ''}"
              aria-label="Toggle wishlist"
              onclick="event.stopPropagation(); toggleWishlist(${bid}, this)">
        ${inWishlist ? '♥' : '♡'}
      </button>
    </div>
    <div>
      <div class="bv-card-meta-top">
        <span class="bv-genre-badge">${genre}</span>
        <span class="bv-rating-chip">★ ${rating}</span>
      </div>
      <h3 class="bv-book-title" title="${title}">${title}</h3>
      <p class="bv-book-author">${authors}</p>
      ${reasonText ? `<div class="bv-reason-badge">${escapeHtml(reasonText)}${matchBadge ? ` · ${matchBadge}` : ''}</div>` : ''}
    </div>
    <div class="bv-card-footer">
      <button type="button" class="bv-details-btn" onclick="handleBookClick(${bid})">View Details →</button>
    </div>
  </article>`;
}

function renderBooksInto(containerId, books, emptyMsg = 'No matching books found.', options = {}) {
  const el = document.getElementById(containerId);
  if (!el) return;
  if (!books || !books.length) {
    el.innerHTML = `<div class="bv-empty-state" style="grid-column: 1 / -1;">${escapeHtml(emptyMsg)}</div>`;
    return;
  }
  el.innerHTML = books.map((b) => renderBookCardHtml(b, options)).join('');
}

/* ==================== BOOTSTRAP & STATIC EDGE DATA ==================== */
async function bootApp() {
  initTheme();
  updateAuthUI();
  setupRevealObserver();

  // Attach autocomplete search listeners
  wireSearchAutocomplete('quickSearchInput', 'quickSearchSuggestions', true);
  wireSearchAutocomplete('exploreSearchInput', 'exploreSearchSuggestions', false);

  document.addEventListener('click', (e) => {
    if (!e.target.closest('.bv-search-wrap-rel') && !e.target.closest('.bv-search-modal-wrap')) {
      document.querySelectorAll('.bv-search-suggestions').forEach((s) => s.classList.remove('open'));
    }
  });

  // Probe live FastAPI backend
  let apiLive = false;
  try {
    const ctrl = new AbortController();
    const t = setTimeout(() => ctrl.abort(), 2500);
    const res = await fetch(`${API_BASE}/api/health`, { signal: ctrl.signal });
    clearTimeout(t);
    apiLive = res.ok;
  } catch {
    apiLive = false;
  }

  STATE.mode = apiLive ? 'api' : 'static';

  if (STATE.mode === 'static') {
    await loadStaticBundle();
  }

  if (STATE.token) {
    await refreshAuthenticatedUser();
  } else {
    syncLocalWishlistFromStore();
  }

  await Promise.all([
    loadPlatformStats(),
    loadHomeFeatured(STATE.homeCategory),
    loadHomeRecommendations(STATE.homeRecMode),
  ]);
}

async function loadStaticBundle() {
  if (STATE.staticData.loaded) return;
  const loadJson = async (file) => {
    try {
      const r = await fetch(`static_data/${file}`);
      return r.ok ? r.json() : null;
    } catch {
      return null;
    }
  };
  const [catalog, trending, users, gateway, twins, metrics] = await Promise.all([
    loadJson('catalog.json'),
    loadJson('trending.json'),
    loadJson('users.json'),
    loadJson('gateway.json'),
    loadJson('twins.json'),
    loadJson('metrics.json'),
  ]);
  STATE.staticData.catalog = Array.isArray(catalog) ? catalog : [];
  STATE.staticData.catalogMap = new Map(STATE.staticData.catalog.map((b) => [Number(b.book_id), b]));
  STATE.staticData.trending = trending?.trending_books || [];
  STATE.staticData.users = users?.users || [];
  STATE.staticData.gateway = gateway || { books: [], seed_sims: {}, beh_scores: {} };
  STATE.staticData.twins = twins || {};
  STATE.staticData.metrics = metrics?.results || [];
  STATE.staticData.loaded = true;
}

async function refreshAuthenticatedUser() {
  if (STATE.mode === 'api' && STATE.token) {
    try {
      const [profRes, wishRes] = await Promise.all([
        authFetch('/api/auth/profile'),
        authFetch('/api/wishlist'),
      ]);
      if (profRes.ok) {
        const userObj = await profRes.json();
        saveSessionState(STATE.token, userObj);
      }
      if (wishRes.ok) {
        const wishJson = await wishRes.json();
        STATE.wishlistIds = new Set((wishJson.books || []).map((b) => Number(b.book_id)));
      }
      return;
    } catch {
      // ignore transient errors
    }
  }
  syncLocalWishlistFromStore();
}

function syncLocalWishlistFromStore() {
  if (!STATE.user) {
    STATE.wishlistIds = new Set();
    return;
  }
  const store = getStaticStore();
  const list = store.wishlists?.[String(STATE.user.user_id)] || [];
  STATE.wishlistIds = new Set(list.map(Number));
}

/* ==================== LIVE STATS & HOME PAGE ==================== */
async function loadPlatformStats() {
  let stats = null;
  if (STATE.mode === 'api') {
    try {
      const r = await fetch(`${API_BASE}/api/stats`);
      if (r.ok) stats = await r.json();
    } catch {
      stats = null;
    }
  }
  if (!stats) {
    const total = STATE.staticData.catalog.length || 10000;
    stats = {
      total_books: total,
      registered_users: Math.max(1, (getStaticStore().localUsers || []).length + STATE.staticData.users.length),
      genre_categories: Object.keys(GENRE_PATTERNS).length + 1,
      total_ratings: 981756,
      live_interactions: 0,
    };
  }
  const setText = (id, val) => {
    const el = document.getElementById(id);
    if (el) el.textContent = val;
  };
  setText('statTotalBooks', `${Number(stats.total_books || 10000).toLocaleString()}`);
  setText('statRegisteredUsers', `${Number(stats.registered_users || 1).toLocaleString()}`);
  setText('statGenres', `${Number(stats.genre_categories || 8)}`);
  const actTotal = Number(stats.live_interactions || 0) + Number(stats.total_ratings || 0);
  setText('statActivity', formatCompact(actTotal));
  setText('heroBookCountLabel', `${Number(stats.total_books || 10000).toLocaleString()}+ Books in Library`);
}

function selectHomeCategory(btn) {
  document.querySelectorAll('#homeCategoryPills .bv-pill').forEach((p) => p.classList.remove('active'));
  btn.classList.add('active');
  STATE.homeCategory = btn.dataset.cat || 'All Books';
  loadHomeFeatured(STATE.homeCategory);
}

async function loadHomeFeatured(category = 'All Books') {
  renderSkeletons('homeFeaturedGrid', 4);
  if (STATE.mode === 'api') {
    try {
      const params = new URLSearchParams({ limit: '8', sort_by: 'popularity' });
      if (category && category !== 'All Books') params.set('genre', category);
      const r = await fetch(`${API_BASE}/api/books?${params.toString()}`);
      if (r.ok) {
        const data = await r.json();
        renderBooksInto('homeFeaturedGrid', data.books || []);
        return;
      }
    } catch {
      // fallback below
    }
  }
  let pool = [...STATE.staticData.catalog];
  if (category && category !== 'All Books' && GENRE_PATTERNS[category]) {
    pool = pool.filter((b) => GENRE_PATTERNS[category].test(String(b.top_tags || '')));
  }
  pool.sort((a, b) => Number(b.ratings_count || 0) - Number(a.ratings_count || 0));
  renderBooksInto('homeFeaturedGrid', pool.slice(0, 8));
}

function selectHomeRecFilter(mode, btn) {
  document.querySelectorAll('#section-recommendations .bv-rec-filter-bar .bv-pill').forEach((b) => b.classList.remove('active'));
  btn.classList.add('active');
  STATE.homeRecMode = mode;
  loadHomeRecommendations(mode);
}

async function loadHomeRecommendations(mode = 'hybrid') {
  renderSkeletons('homeRecGrid', 4);
  const books = await fetchRecommendationsByMode(mode, 4);
  renderBooksInto('homeRecGrid', books, 'Sign in or explore books to unlock personalized recommendations.', {
    showMatch: true,
  });
}

/* ==================== SEARCH & BOOK EXPLORER ==================== */
function openQuickSearch() {
  const overlay = document.getElementById('quickSearchOverlay');
  if (!overlay) return;
  overlay.classList.add('open');
  setTimeout(() => document.getElementById('quickSearchInput')?.focus(), 80);
}

function closeQuickSearch() {
  document.getElementById('quickSearchOverlay')?.classList.remove('open');
  document.getElementById('quickSearchSuggestions')?.classList.remove('open');
}

function submitQuickSearch() {
  const q = (document.getElementById('quickSearchInput')?.value || '').trim();
  closeQuickSearch();
  const exploreInput = document.getElementById('exploreSearchInput');
  if (exploreInput) exploreInput.value = q;
  if (q) logInteraction(0, 'search', q);
  navigate('explore');
}

function wireSearchAutocomplete(inputId, dropdownId, isQuickModal) {
  const input = document.getElementById(inputId);
  const dropdown = document.getElementById(dropdownId);
  if (!input || !dropdown) return;

  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      dropdown.classList.remove('open');
      if (isQuickModal) submitQuickSearch();
      else runExploreSearch(1);
    }
  });

  input.addEventListener('input', () => {
    const query = input.value.trim();
    clearTimeout(STATE.searchTimers[inputId]);
    if (query.length < 2) {
      dropdown.classList.remove('open');
      dropdown.innerHTML = '';
      if (!isQuickModal && query.length === 0) runExploreSearch(1);
      return;
    }
    STATE.searchTimers[inputId] = setTimeout(async () => {
      const suggestions = await fetchSearchSuggestions(query);
      if (!suggestions.length) {
        dropdown.innerHTML = `<div class="bv-sugg-empty">No instant matches for "${escapeHtml(query)}"</div>`;
      } else {
        dropdown.innerHTML = suggestions
          .map(
            (b) => `<button type="button" class="bv-sugg-item" onclick="pickSearchSuggestion(${Number(b.book_id)}, '${isQuickModal ? 'quick' : 'explore'}')">
              <img class="bv-sugg-thumb" src="${escapeHtml(safeCover(b))}" alt="" onerror="handleCoverError(this, '${escapeHtml(b.title)}', '${escapeHtml(b.authors)}')">
              <div class="bv-sugg-meta">
                <div class="bv-sugg-title">${escapeHtml(b.title)}</div>
                <div class="bv-sugg-author">${escapeHtml(b.authors)} · ★ ${Number(b.average_rating || 0).toFixed(2)}</div>
              </div>
            </button>`
          )
          .join('');
      }
      dropdown.classList.add('open');
    }, 240);
  });
}

async function fetchSearchSuggestions(query) {
  if (STATE.mode === 'api') {
    try {
      const r = await authFetch(`/api/books/search?q=${encodeURIComponent(query)}&suggest=true&limit=6`);
      if (r.ok) {
        const d = await r.json();
        return d.suggestions || [];
      }
    } catch {
      // fallback
    }
  }
  const ql = query.toLowerCase();
  return STATE.staticData.catalog
    .filter((b) => String(b.title || '').toLowerCase().includes(ql) || String(b.authors || '').toLowerCase().includes(ql))
    .slice(0, 6);
}

function pickSearchSuggestion(bookId, source) {
  document.querySelectorAll('.bv-search-suggestions').forEach((s) => s.classList.remove('open'));
  if (source === 'quick') closeQuickSearch();
  logInteraction(bookId, 'click', `search_suggest_${source}`);
  openBookDetails(bookId);
}

function selectExploreCategory(btn) {
  document.querySelectorAll('#exploreCategoryPills .bv-pill').forEach((b) => b.classList.remove('active'));
  btn.classList.add('active');
  STATE.exploreCategory = btn.dataset.cat || 'All Books';
  runExploreSearch(1);
}

async function runExploreSearch(page = 1) {
  STATE.explorePage = page;
  const q = (document.getElementById('exploreSearchInput')?.value || '').trim();
  const sortBy = document.getElementById('exploreSortSelect')?.value || 'default';
  const genre = STATE.exploreCategory || 'All Books';
  const limit = STATE.explorePageSize;

  document.getElementById('exploreSearchSuggestions')?.classList.remove('open');
  renderSkeletons('exploreBooksGrid', 8);

  if (q && page === 1) {
    recordStaticSearch(q);
  }

  let total = 0;
  let books = [];

  if (STATE.mode === 'api') {
    try {
      const endpoint = q ? '/api/books/search' : '/api/books';
      const params = new URLSearchParams({
        page: String(page),
        limit: String(limit),
        sort_by: sortBy,
      });
      if (q) params.set('q', q);
      if (genre && genre !== 'All Books') params.set('genre', genre);
      const r = await authFetch(`${endpoint}?${params.toString()}`);
      if (r.ok) {
        const d = await r.json();
        total = Number(d.total || 0);
        books = d.books || [];
      }
    } catch {
      books = [];
    }
  }

  if (STATE.mode === 'static') {
    let pool = [...STATE.staticData.catalog];
    if (q) {
      const ql = q.toLowerCase();
      pool = pool.filter(
        (b) =>
          String(b.title || '').toLowerCase().includes(ql) ||
          String(b.authors || '').toLowerCase().includes(ql) ||
          String(b.top_tags || '').toLowerCase().includes(ql)
      );
    }
    if (genre && genre !== 'All Books' && GENRE_PATTERNS[genre]) {
      pool = pool.filter((b) => GENRE_PATTERNS[genre].test(String(b.top_tags || '')));
    }
    if (sortBy === 'rating') {
      pool.sort((a, b) => Number(b.average_rating || 0) - Number(a.average_rating || 0));
    } else if (sortBy === 'popularity') {
      pool.sort((a, b) => Number(b.ratings_count || 0) - Number(a.ratings_count || 0));
    }
    total = pool.length;
    const start = (page - 1) * limit;
    books = pool.slice(start, start + limit);
  }

  const countLabel = document.getElementById('exploreCountLabel');
  if (countLabel) {
    const startIdx = total ? (page - 1) * limit + 1 : 0;
    const endIdx = Math.min(total, page * limit);
    countLabel.textContent = total
      ? `Showing ${startIdx}–${endIdx} of ${total.toLocaleString()} books${q ? ` matching "${q}"` : ''}`
      : `No books matched your filter${q ? ` "${q}"` : ''}.`;
  }

  renderBooksInto(
    'exploreBooksGrid',
    books,
    `No books found${q ? ` matching "${q}"` : ''}. Try another title, author, or category.`
  );
  renderPagination(total, page, limit);
}

function renderPagination(total, page, limit) {
  const container = document.getElementById('explorePagination');
  if (!container) return;
  const totalPages = Math.max(1, Math.ceil(total / limit));
  if (total <= limit) {
    container.innerHTML = '';
    return;
  }
  const btns = [];
  btns.push(
    `<button type="button" class="bv-pill" ${page <= 1 ? 'disabled' : ''} onclick="runExploreSearch(${page - 1})">← Prev</button>`
  );
  const startP = Math.max(1, page - 2);
  const endP = Math.min(totalPages, startP + 4);
  for (let p = startP; p <= endP; p++) {
    btns.push(
      `<button type="button" class="bv-pill ${p === page ? 'active' : ''}" onclick="runExploreSearch(${p})">${p}</button>`
    );
  }
  btns.push(
    `<button type="button" class="bv-pill" ${page >= totalPages ? 'disabled' : ''} onclick="runExploreSearch(${page + 1})">Next →</button>`
  );
  container.innerHTML = btns.join('');
}

/* ==================== INTERACTIONS & WISHLIST ==================== */
function handleBookClick(bookId) {
  logInteraction(bookId, 'click', `from_${STATE.currentView}`);
  openBookDetails(bookId);
}

async function logInteraction(bookId, eventType, metadataText = '') {
  if (STATE.mode === 'api') {
    try {
      await authFetch('/api/interactions', {
        method: 'POST',
        body: JSON.stringify({
          user_id: STATE.user?.user_id || null,
          book_id: Number(bookId || 0),
          event_type: eventType,
          metadata_text: metadataText || null,
        }),
      });
    } catch {
      // silent telemetry
    }
  }
  if (STATE.user) {
    const store = getStaticStore();
    const uid = String(STATE.user.user_id);
    store.activity = store.activity || {};
    store.activity[uid] = store.activity[uid] || [];
    const b = STATE.bookCache.get(Number(bookId)) || STATE.staticData.catalogMap.get(Number(bookId));
    store.activity[uid].unshift({
      book_id: Number(bookId),
      title: b?.title || (eventType === 'search' ? metadataText : `Book #${bookId}`),
      event_type: eventType,
      metadata_text: metadataText,
      timestamp: Date.now() / 1000,
    });
    store.activity[uid] = store.activity[uid].slice(0, 60);
    saveStaticStore(store);
  }
}

function recordStaticSearch(q) {
  if (!STATE.user || !q) return;
  const store = getStaticStore();
  const uid = String(STATE.user.user_id);
  store.searches = store.searches || {};
  store.searches[uid] = store.searches[uid] || [];
  store.searches[uid] = [q, ...store.searches[uid].filter((s) => s !== q)].slice(0, 12);
  saveStaticStore(store);
}

async function toggleWishlist(bookId, btnEl) {
  if (!STATE.user) {
    showToast('Sign in to save books to your reading wishlist.');
    openAuthModal('login');
    return;
  }
  const bid = Number(bookId);
  const exists = STATE.wishlistIds.has(bid);

  if (STATE.mode === 'api' && STATE.token) {
    try {
      const r = exists
        ? await authFetch(`/api/wishlist/${bid}`, { method: 'DELETE' })
        : await authFetch('/api/wishlist', { method: 'POST', body: JSON.stringify({ book_id: bid }) });
      if (!r.ok) {
        showToast('Unable to update wishlist.');
        return;
      }
    } catch {
      showToast('Network error updating wishlist.');
      return;
    }
  } else {
    const store = getStaticStore();
    const uid = String(STATE.user.user_id);
    store.wishlists = store.wishlists || {};
    const curr = new Set((store.wishlists[uid] || []).map(Number));
    if (exists) curr.delete(bid);
    else curr.add(bid);
    store.wishlists[uid] = [...curr];
    saveStaticStore(store);
  }

  if (exists) {
    STATE.wishlistIds.delete(bid);
    showToast('Removed from your wishlist.');
  } else {
    STATE.wishlistIds.add(bid);
    showToast('Added to your wishlist.');
  }

  if (btnEl) {
    btnEl.classList.toggle('active', !exists);
    if (btnEl.classList.contains('bv-fav-btn')) {
      btnEl.textContent = !exists ? '♥' : '♡';
    }
  }
  if (STATE.currentView === 'dashboard') loadUserDashboard();
  if (STATE.currentView === 'book-details' && STATE.detailsBookId === bid) openBookDetails(bid);
}

/* ==================== BOOK DETAILS PAGE ==================== */
function goBackFromDetails() {
  navigate(STATE.prevView && STATE.prevView !== 'book-details' ? STATE.prevView : 'explore');
}

async function openBookDetails(bookId) {
  const bid = Number(bookId);
  STATE.detailsBookId = bid;
  navigate('book-details');

  const container = document.getElementById('bookDetailsContainer');
  if (!container) return;
  container.innerHTML = `<div class="bv-dash-panel"><p>Loading book details and similar recommendations...</p></div>`;

  logInteraction(bid, 'view', 'book_details');

  let payload = null;
  if (STATE.mode === 'api') {
    try {
      const r = await authFetch(`/api/books/${bid}`);
      if (r.ok) payload = await r.json();
    } catch {
      payload = null;
    }
  }
  if (!payload) {
    const book = STATE.staticData.catalogMap.get(bid) || STATE.bookCache.get(bid);
    if (!book) {
      container.innerHTML = `<div class="bv-empty-state">Book #${bid} could not be loaded.</div>`;
      return;
    }
    const twins = STATE.staticData.twins[String(bid)] || {};
    const toList = (pairs) =>
      (pairs || [])
        .map(([id, sim]) => {
          const item = STATE.staticData.catalogMap.get(Number(id));
          return item ? { ...item, similarity: sim } : null;
        })
        .filter(Boolean);
    const authorBooks = STATE.staticData.catalog
      .filter((b) => b.authors === book.authors && Number(b.book_id) !== bid)
      .slice(0, 6);
    const store = getStaticStore();
    payload = {
      book,
      rating_histogram: [
        { stars: 5, count: Math.round(Number(book.ratings_count || 100) * 0.48) },
        { stars: 4, count: Math.round(Number(book.ratings_count || 100) * 0.31) },
        { stars: 3, count: Math.round(Number(book.ratings_count || 100) * 0.14) },
        { stars: 2, count: Math.round(Number(book.ratings_count || 100) * 0.05) },
        { stars: 1, count: Math.round(Number(book.ratings_count || 100) * 0.02) },
      ],
      reviews: store.reviews?.[String(bid)] || [],
      author_books: authorBooks,
      collaborative_similar_books: toList(twins.cf),
      content_similar_books: toList(twins.cbf),
    };
  }

  renderBookDetailsPayload(payload);
}

function renderBookDetailsPayload(data) {
  const container = document.getElementById('bookDetailsContainer');
  if (!container) return;
  const book = data.book;
  const bid = Number(book.book_id);
  STATE.bookCache.set(bid, book);

  const inWishlist = STATE.wishlistIds.has(bid);
  const genre = inferGenre(book);
  const title = escapeHtml(book.title);
  const authors = escapeHtml(book.authors);
  const year = book.original_publication_year ? Math.round(Number(book.original_publication_year)) : 'Classic Edition';
  const rawHist = data.rating_histogram;
  const histRows = Array.isArray(rawHist)
    ? rawHist
    : rawHist && typeof rawHist === 'object'
      ? [5, 4, 3, 2, 1].map((s) => ({ stars: s, count: Number(rawHist[String(s)] || 0) }))
      : [];
  const totalHist = Math.max(1, histRows.reduce((s, r) => s + Number(r.count || 0), 0));
  const defaultReviewer = escapeHtml(STATE.user?.display_name || STATE.user?.username || 'Reader');
  const description =
    book.description && String(book.description).trim()
      ? String(book.description)
      : `${book.title} by ${book.authors} is a featured ${genre} selection in the BookVerse library (${year}), highlighted for readers exploring themes such as ${String(book.top_tags || genre).split(/\s+/).slice(0, 6).join(', ')}.`;

  const histHtml = histRows
    .map((row) => {
      const pct = Math.round((Number(row.count || 0) / totalHist) * 100);
      return `<div class="bv-hist-row">
        <span>${row.stars} ★</span>
        <div class="bv-hist-track"><div class="bv-hist-fill" style="width:${pct}%"></div></div>
        <span>${pct}%</span>
      </div>`;
    })
    .join('');

  const reviews = data.reviews || [];
  const reviewsHtml = reviews.length
    ? reviews
        .map(
          (rev) => `<div class="bv-review-card">
            <div class="bv-review-head">
              <span>${escapeHtml(rev.author_name || 'BookVerse Reader')}</span>
              <span>${'★'.repeat(Math.max(1, Math.min(5, Number(rev.rating || 5))))} (${rev.rating}/5)</span>
            </div>
            <p>${escapeHtml(rev.comment)}</p>
          </div>`
        )
        .join('')
    : `<div class="bv-empty-state">No community reviews yet. Share your thoughts below!</div>`;

  container.innerHTML = `
    <div class="bv-details-hero">
      <div class="bv-details-cover">
        <img src="${escapeHtml(safeCover(book))}" alt="${title}" onerror="handleCoverError(this, '${title}', '${authors}')">
      </div>
      <div>
        <span class="bv-genre-badge">${escapeHtml(genre)}</span>
        <h1 class="bv-details-title">${title}</h1>
        <p class="bv-details-author">by ${authors}</p>
        <div class="bv-details-stats">
          <span>★ ${Number(book.average_rating || 0).toFixed(2)} Avg Rating</span>
          <span>👥 ${Number(book.ratings_count || 0).toLocaleString()} Ratings</span>
          <span>📅 ${escapeHtml(String(year))}</span>
        </div>
        <div class="bv-book-desc-box">${escapeHtml(description)}</div>

        <div class="bv-details-actions" style="margin-top:20px;">
          <button type="button" class="bv-btn-primary" onclick="toggleWishlist(${bid}, this)">
            ${inWishlist ? '♥ Saved in Wishlist (Remove)' : '♡ Add to Wishlist'}
          </button>
          <div class="bv-star-row" aria-label="Rate this book">
            <span style="font-size:0.84rem;font-weight:700;color:var(--text-muted);">Rate:</span>
            ${[1, 2, 3, 4, 5]
              .map(
                (s) => `<button type="button" class="bv-star-btn ${STATE.pendingRating === s ? 'active' : ''}" onclick="submitBookRating(${bid}, ${s})">${s} ★</button>`
              )
              .join('')}
          </div>
        </div>

        <div class="bv-hist-bars">${histHtml}</div>
      </div>
    </div>

    <div class="bv-dash-two-col bv-dash-section">
      <div class="bv-dash-panel">
        <h3>Write a Review</h3>
        <form class="bv-review-form" onsubmit="submitBookReview(event, ${bid})">
          <div class="bv-field">
            <label for="revRatingSelect">Your Rating</label>
            <select id="revRatingSelect" class="bv-sort-select" style="width:100%;">
              <option value="5" selected>5 ★ — Loved it</option>
              <option value="4">4 ★ — Great read</option>
              <option value="3">3 ★ — Enjoyable</option>
              <option value="2">2 ★ — Not for me</option>
              <option value="1">1 ★ — Disappointed</option>
            </select>
          </div>
          <div class="bv-field">
            <label for="revCommentInput">Your Review (as ${defaultReviewer})</label>
            <textarea id="revCommentInput" required placeholder="What stood out about the plot, writing style, or pacing?"></textarea>
          </div>
          <button type="submit" class="bv-btn-primary">Post Review</button>
        </form>
      </div>
      <div class="bv-dash-panel">
        <h3>Reader Reviews (${reviews.length})</h3>
        <div class="bv-mini-list">${reviewsHtml}</div>
      </div>
    </div>

    <div class="bv-rec-block">
      <h2 class="bv-sub-heading">More Books by ${authors}</h2>
      <div class="bv-books-grid" id="detAuthorBooksGrid"></div>
    </div>

    <div class="bv-rec-block">
      <h2 class="bv-sub-heading">Similar Books (Content Themes)</h2>
      <div class="bv-books-grid" id="detContentBooksGrid"></div>
    </div>

    <div class="bv-rec-block">
      <h2 class="bv-sub-heading">Readers Who Liked This Also Liked</h2>
      <div class="bv-books-grid" id="detCollabBooksGrid"></div>
    </div>
  `;

  renderBooksInto('detAuthorBooksGrid', (data.author_books || []).slice(0, 4), `No additional titles by ${book.authors} in this edition.`);
  renderBooksInto('detContentBooksGrid', (data.content_similar_books || []).slice(0, 4), 'No similar content books available.');
  renderBooksInto('detCollabBooksGrid', (data.collaborative_similar_books || []).slice(0, 4), 'No collaborative peer matches available yet.');
}

async function submitBookRating(bookId, rating) {
  if (!STATE.user) {
    showToast('Sign in to rate books and personalize your recommendations.');
    openAuthModal('login');
    return;
  }
  STATE.pendingRating = rating;
  if (STATE.mode === 'api' && STATE.token) {
    const r = await authFetch('/api/ratings', {
      method: 'POST',
      body: JSON.stringify({ book_id: Number(bookId), rating: Number(rating) }),
    });
    if (!r.ok) {
      const err = await r.json().catch(() => ({}));
      showToast(err.detail || 'Could not save rating.');
      return;
    }
  } else {
    const store = getStaticStore();
    const uid = String(STATE.user.user_id);
    store.ratings = store.ratings || {};
    store.ratings[uid] = store.ratings[uid] || {};
    store.ratings[uid][String(bookId)] = Number(rating);
    saveStaticStore(store);
    logInteraction(bookId, Number(rating) >= 4 ? 'high_rating' : 'rating', `${rating} stars`);
  }
  showToast(`Saved ${rating}★ rating — your hybrid profile updated!`);
  openBookDetails(bookId);
}

async function submitBookReview(event, bookId) {
  event.preventDefault();
  if (!STATE.user) {
    showToast('Please log in to publish a review.');
    openAuthModal('login');
    return;
  }
  const comment = (document.getElementById('revCommentInput')?.value || '').trim();
  const rating = Number(document.getElementById('revRatingSelect')?.value || 5);
  if (comment.length < 3) {
    showToast('Please write a brief review first.');
    return;
  }

  if (STATE.mode === 'api' && STATE.token) {
    const r = await authFetch('/api/reviews', {
      method: 'POST',
      body: JSON.stringify({
        book_id: Number(bookId),
        author_name: STATE.user.display_name || STATE.user.username,
        rating,
        comment,
      }),
    });
    if (!r.ok) {
      const err = await r.json().catch(() => ({}));
      showToast(err.detail || 'Failed to save review.');
      return;
    }
  } else {
    const store = getStaticStore();
    store.reviews = store.reviews || {};
    store.reviews[String(bookId)] = store.reviews[String(bookId)] || [];
    store.reviews[String(bookId)].unshift({
      author_name: STATE.user.display_name || STATE.user.username,
      rating,
      comment,
    });
    saveStaticStore(store);
    logInteraction(bookId, 'review', `${rating} stars`);
  }

  showToast('Review posted and stored!');
  openBookDetails(bookId);
}

/* ==================== AUTHENTICATION & PROFILE MODALS ==================== */
function openAuthModal(tab = 'login') {
  const modal = document.getElementById('authModal');
  if (!modal) return;
  modal.classList.add('open');
  switchAuthMode(tab);
}

function closeAuthModal() {
  document.getElementById('authModal')?.classList.remove('open');
}

function switchAuthMode(tab) {
  const heading = document.getElementById('authModalHeading');
  const tLogin = document.getElementById('authTabLogin');
  const tReg = document.getElementById('authTabRegister');
  const tDemo = document.getElementById('authTabDemo');
  const fLogin = document.getElementById('loginForm');
  const fReg = document.getElementById('registerForm');
  const fDemo = document.getElementById('demoForm');

  [tLogin, tReg, tDemo].forEach((b) => b?.classList.remove('active'));
  if (fLogin) fLogin.style.display = tab === 'login' ? 'block' : 'none';
  if (fReg) fReg.style.display = tab === 'register' ? 'block' : 'none';
  if (fDemo) fDemo.style.display = tab === 'demo' ? 'block' : 'none';

  const errL = document.getElementById('loginErrorMsg');
  const errR = document.getElementById('regErrorMsg');
  if (errL) errL.textContent = '';
  if (errR) errR.textContent = '';

  if (tab === 'login') {
    tLogin?.classList.add('active');
    if (heading) heading.textContent = 'Welcome Back to BookVerse';
  } else if (tab === 'register') {
    tReg?.classList.add('active');
    if (heading) heading.textContent = 'Create Your BookVerse Account';
  } else {
    tDemo?.classList.add('active');
    if (heading) heading.textContent = 'Try Sample Reader Personas';
  }
}

async function submitRegister(event) {
  event.preventDefault();
  const errEl = document.getElementById('regErrorMsg');
  const displayName = (document.getElementById('regDisplayName')?.value || '').trim();
  const email = (document.getElementById('regEmail')?.value || '').trim();
  const password = document.getElementById('regPassword')?.value || '';

  if (displayName.length < 2) {
    if (errEl) errEl.textContent = 'Please enter your full name (at least 2 characters).';
    return;
  }
  if (!/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(email)) {
    if (errEl) errEl.textContent = 'Please provide a valid email address.';
    return;
  }
  if (password.length < 6) {
    if (errEl) errEl.textContent = 'Password must be at least 6 characters.';
    return;
  }

  if (STATE.mode === 'api') {
    try {
      const r = await fetch(`${API_BASE}/api/auth/register`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ display_name: displayName, email, password }),
      });
      const data = await r.json().catch(() => ({}));
      if (!r.ok) {
        if (errEl) errEl.textContent = data.detail || 'Registration failed.';
        return;
      }
      saveSessionState(data.access_token, data.user);
      STATE.wishlistIds = new Set();
      closeAuthModal();
      showToast(`Welcome to BookVerse, ${displayName}! Let's customize your reading taste.`);
      navigate('onboarding');
      return;
    } catch {
      if (errEl) errEl.textContent = 'Network error while registering account.';
      return;
    }
  }

  // Static Edge registration fallback
  const store = getStaticStore();
  store.localUsers = store.localUsers || [];
  if (store.localUsers.some((u) => u.email.toLowerCase() === email.toLowerCase())) {
    if (errEl) errEl.textContent = 'An account with this email is already registered.';
    return;
  }
  const newUser = {
    user_id: 200000 + store.localUsers.length + 1,
    username: email.split('@')[0],
    display_name: displayName,
    email,
    password,
    role: 'user',
    preferences: { favourite_genres: [], favourite_authors: [], preferred_categories: [], reading_interests: [], onboarding_completed: false },
  };
  store.localUsers.push(newUser);
  saveStaticStore(store);
  saveSessionState(`static-${newUser.user_id}`, newUser);
  closeAuthModal();
  navigate('onboarding');
}

async function submitLogin(event) {
  event.preventDefault();
  const errEl = document.getElementById('loginErrorMsg');
  const identifier = (document.getElementById('loginIdentifier')?.value || '').trim();
  const password = document.getElementById('loginPassword')?.value || '';

  if (!identifier || !password) {
    if (errEl) errEl.textContent = 'Please enter both email/username and password.';
    return;
  }

  if (STATE.mode === 'api') {
    try {
      const r = await fetch(`${API_BASE}/api/auth/login`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ identifier, password }),
      });
      const data = await r.json().catch(() => ({}));
      if (!r.ok) {
        if (errEl) errEl.textContent = data.detail || 'Invalid credentials.';
        return;
      }
      saveSessionState(data.access_token, data.user);
      await refreshAuthenticatedUser();
      closeAuthModal();
      showToast(`Welcome back, ${data.user.display_name || data.user.username}!`);
      const doneOnboard = Boolean(data.user?.preferences?.onboarding_completed);
      navigate(doneOnboard ? 'dashboard' : 'onboarding');
      return;
    } catch {
      if (errEl) errEl.textContent = 'Unable to reach BookVerse server.';
      return;
    }
  }

  // Static Edge login
  const store = getStaticStore();
  const match = (store.localUsers || []).find(
    (u) => (u.email.toLowerCase() === identifier.toLowerCase() || u.username === identifier) && u.password === password
  );
  if (!match) {
    if (errEl) errEl.textContent = 'Invalid email or password (in Static Edge mode, register a new profile or pick a Demo Reader).';
    return;
  }
  saveSessionState(`static-${match.user_id}`, match);
  syncLocalWishlistFromStore();
  closeAuthModal();
  navigate(match.preferences?.onboarding_completed ? 'dashboard' : 'onboarding');
}

async function loginAsSampleReader(readerId) {
  if (STATE.mode === 'api') {
    try {
      const r = await fetch(`${API_BASE}/api/auth/login`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ reader_id: Number(readerId) }),
      });
      const data = await r.json();
      if (r.ok) {
        saveSessionState(data.access_token, data.user);
        await refreshAuthenticatedUser();
        closeAuthModal();
        showToast(`Signed in as ${data.user.display_name}!`);
        navigate('dashboard');
        return;
      }
    } catch {
      // fallback
    }
  }
  const u = STATE.staticData.users.find((x) => Number(x.user_id) === Number(readerId)) || {
    user_id: Number(readerId),
    display_name: `Reader #${readerId}`,
    role: 'user',
    preferences: { favourite_genres: ['Fantasy', 'Fiction'], onboarding_completed: true },
  };
  saveSessionState(`static-${readerId}`, u);
  syncLocalWishlistFromStore();
  closeAuthModal();
  navigate('dashboard');
}

function signOut() {
  clearSessionState();
  showToast('Signed out securely.');
  navigate('home');
}

function openProfileSettingsModal() {
  if (!STATE.user) {
    openAuthModal('login');
    return;
  }
  const nameIn = document.getElementById('profNameInput');
  const mailIn = document.getElementById('profEmailInput');
  const curPwd = document.getElementById('curPwdInput');
  const newPwd = document.getElementById('newPwdInput');
  if (nameIn) nameIn.value = STATE.user.display_name || '';
  if (mailIn) mailIn.value = STATE.user.email || '';
  if (curPwd) curPwd.value = '';
  if (newPwd) newPwd.value = '';
  document.getElementById('profileModal')?.classList.add('open');
}

function closeProfileSettingsModal() {
  document.getElementById('profileModal')?.classList.remove('open');
}

async function submitProfileUpdate(event) {
  event.preventDefault();
  const displayName = (document.getElementById('profNameInput')?.value || '').trim();
  const email = (document.getElementById('profEmailInput')?.value || '').trim();
  if (!displayName) return showToast('Display name cannot be empty.');

  if (STATE.mode === 'api' && STATE.token) {
    const r = await authFetch('/api/auth/profile', {
      method: 'PUT',
      body: JSON.stringify({ display_name: displayName, email }),
    });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) return showToast(d.detail || 'Could not update profile.');
    saveSessionState(STATE.token, d.user);
  } else if (STATE.user) {
    STATE.user.display_name = displayName;
    STATE.user.email = email;
    saveSessionState(STATE.token, STATE.user);
  }
  closeProfileSettingsModal();
  showToast('Profile settings saved.');
  if (STATE.currentView === 'dashboard') loadUserDashboard();
}

async function submitPasswordChange(event) {
  event.preventDefault();
  const currentPassword = document.getElementById('curPwdInput')?.value || '';
  const newPassword = document.getElementById('newPwdInput')?.value || '';
  if (newPassword.length < 6) {
    showToast('New password must be at least 6 characters.');
    return;
  }
  if (STATE.mode === 'api' && STATE.token) {
    const r = await authFetch('/api/auth/password', {
      method: 'PUT',
      body: JSON.stringify({ current_password: currentPassword, new_password: newPassword }),
    });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) return showToast(d.detail || 'Failed to update password.');
  }
  showToast('Password updated successfully!');
  document.getElementById('curPwdInput').value = '';
  document.getElementById('newPwdInput').value = '';
}

/* ==================== ONBOARDING PREFERENCES ==================== */
async function initOnboardingView() {
  const prefs = STATE.user?.preferences || {};
  const setFrom = (arr) => new Set((arr || []).map((x) => String(x).toLowerCase()));
  const gSet = setFrom(prefs.favourite_genres);
  const aSet = setFrom(prefs.favourite_authors);
  const iSet = setFrom([...(prefs.reading_interests || []), ...(prefs.preferred_categories || [])]);

  const bindChipGroup = (containerId, activeSet) => {
    const el = document.getElementById(containerId);
    if (!el) return;
    el.querySelectorAll('.bv-pill').forEach((btn) => {
      const val = (btn.dataset.val || btn.textContent || '').trim();
      btn.classList.toggle('active', activeSet.has(val.toLowerCase()));
      btn.onclick = () => btn.classList.toggle('active');
    });
  };

  bindChipGroup('onboardGenres', gSet);
  bindChipGroup('onboardAuthorsChips', aSet);
  bindChipGroup('onboardInterests', iSet);

  const customInput = document.getElementById('onboardCustomAuthors');
  if (customInput) {
    const presetAuthors = new Set(
      [...document.querySelectorAll('#onboardAuthorsChips .bv-pill')].map((b) => (b.dataset.val || '').toLowerCase())
    );
    const extras = (prefs.favourite_authors || []).filter((a) => !presetAuthors.has(String(a).toLowerCase()));
    customInput.value = extras.join(', ');
  }

  // Load 8-10 popular starter books
  let books = [];
  if (STATE.mode === 'api') {
    try {
      const r = await fetch(`${API_BASE}/api/books/gateway`);
      if (r.ok) books = ((await r.json()).books || []).slice(0, 10);
    } catch {
      books = [];
    }
  } else {
    books = (STATE.staticData.gateway?.books || []).slice(0, 10);
    if (!books.length) {
      books = STARTER_BOOK_IDS.map((id) => STATE.staticData.catalogMap.get(id)).filter(Boolean).slice(0, 10);
    }
  }

  const deck = document.getElementById('onboardStarterDeck');
  if (deck) {
    deck.innerHTML = books
      .map((b) => {
        const bid = Number(b.book_id);
        const sel = STATE.selectedStarterIds.has(bid);
        return `<div class="bv-starter-card ${sel ? 'selected' : ''}" onclick="toggleStarterCard(${bid}, this)">
          <span class="bv-starter-check">✓</span>
          <img src="${escapeHtml(safeCover(b))}" alt="${escapeHtml(b.title)}" onerror="handleCoverError(this, '${escapeHtml(b.title)}', '${escapeHtml(b.authors)}')">
          <span>${escapeHtml(b.title)}</span>
        </div>`;
      })
      .join('');
  }
}

function toggleStarterCard(bookId, cardEl) {
  const bid = Number(bookId);
  if (STATE.selectedStarterIds.has(bid)) {
    STATE.selectedStarterIds.delete(bid);
    cardEl.classList.remove('selected');
  } else {
    STATE.selectedStarterIds.add(bid);
    cardEl.classList.add('selected');
  }
}

async function saveOnboardingPreferences(event) {
  event.preventDefault();
  const readActiveVals = (id) =>
    [...document.querySelectorAll(`#${id} .bv-pill.active`)].map((b) => (b.dataset.val || b.textContent).trim());

  const favourite_genres = readActiveVals('onboardGenres');
  const chipAuthors = readActiveVals('onboardAuthorsChips');
  const customAuthors = (document.getElementById('onboardCustomAuthors')?.value || '')
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean);
  const favourite_authors = [...new Set([...chipAuthors, ...customAuthors])];
  const reading_interests = readActiveVals('onboardInterests');
  const preferred_categories = [...new Set([...favourite_genres, ...reading_interests])];
  const onboarding_books = [...STATE.selectedStarterIds];

  const payload = {
    favourite_genres,
    favourite_authors,
    preferred_categories,
    reading_interests,
    onboarding_completed: true,
    onboarding_books,
  };

  if (STATE.mode === 'api' && STATE.token) {
    const r = await authFetch('/api/auth/profile', {
      method: 'PUT',
      body: JSON.stringify(payload),
    });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) {
      showToast(d.detail || 'Could not save preferences.');
      return;
    }
    saveSessionState(STATE.token, d.user);
  } else if (STATE.user) {
    STATE.user.preferences = payload;
    saveSessionState(STATE.token, STATE.user);
  }

  showToast('Reading preferences saved! Building your tailored recommendations...');
  navigate('recommendations');
}

/* ==================== HYBRID RECOMMENDATIONS PAGE ==================== */
async function fetchRecommendationsByMode(mode = 'hybrid', k = 8, customWeights = null) {
  const uid = STATE.user?.user_id || 1;
  const a = customWeights?.alpha ?? 0.4;
  const b = customWeights?.beta ?? 0.4;
  const g = customWeights?.gamma ?? 0.2;

  if (STATE.mode === 'api') {
    const route =
      mode === 'collaborative'
        ? '/api/recommendations/collaborative'
        : mode === 'content-based'
          ? '/api/recommendations/content-based'
          : mode === 'behaviour'
            ? '/api/recommendations/behaviour'
            : '/api/recommendations/hybrid';
    const params = new URLSearchParams({ user_id: String(uid), k: String(k) });
    if (route.endsWith('/hybrid')) {
      params.set('alpha', String(a));
      params.set('beta', String(b));
      params.set('gamma', String(g));
    }
    try {
      const r = await authFetch(`${route}?${params.toString()}`);
      if (r.ok) {
        const data = await r.json();
        return data.recommendations || [];
      }
    } catch {
      // static fallback
    }
  }

  // Static Edge recommendation calculation using exported user candidates / gateway CBF
  const uObj = STATE.staticData.users.find((u) => Number(u.user_id) === Number(uid)) || STATE.staticData.users[0];
  if (uObj?.candidates?.length) {
    const scored = uObj.candidates.map((c) => {
      const score =
        mode === 'collaborative'
          ? c.cf
          : mode === 'content-based'
            ? c.cbf
            : mode === 'behaviour'
              ? c.beh
              : a * c.cf + b * c.cbf + g * c.beh;
      return {
        ...c,
        final: score,
        reason:
          mode === 'collaborative'
            ? 'Loved by readers with similar taste'
            : mode === 'content-based'
              ? 'Matches your favourite themes'
              : 'Balanced Hybrid Pick',
      };
    });
    scored.sort((x, y) => y.final - x.final);
    return scored.slice(0, k);
  }
  return STATE.staticData.trending.slice(0, k);
}

function selectRecPageFilter(mode, btn) {
  document.querySelectorAll('#view-recommendations .bv-rec-filter-bar .bv-pill').forEach((b) => b.classList.remove('active'));
  btn.classList.add('active');
  STATE.recPageMode = mode;
  loadRecPrimaryShelf(mode);
}

async function loadRecPrimaryShelf(mode = 'hybrid') {
  renderSkeletons('recPagePrimaryGrid', 4);
  const heading = document.getElementById('recPrimaryHeading');
  if (heading) {
    heading.textContent =
      mode === 'collaborative'
        ? 'Readers Like You Enjoyed'
        : mode === 'content-based'
          ? 'Based on Themes & Authors You Love'
          : 'Recommended for You';
  }
  const recs = await fetchRecommendationsByMode(mode, 8);
  renderBooksInto('recPagePrimaryGrid', recs, 'Rate a few books or save preferences in Onboarding to generate picks.', {
    showMatch: true,
  });
}

async function loadRecommendationsPage() {
  const favGenres = STATE.user?.preferences?.favourite_genres || [];
  const topGenre = favGenres[0] || 'Fiction';
  const genreLabelEl = document.getElementById('recFavGenreLabel');
  if (genreLabelEl) genreLabelEl.textContent = topGenre;

  renderSkeletons('recPageContentGrid', 4);
  renderSkeletons('recPageCollabGrid', 4);
  renderSkeletons('recPageGenreGrid', 4);
  renderSkeletons('recPageTrendingGrid', 4);

  const loadGenreBooks = async () => {
    if (STATE.mode === 'api') {
      const r = await fetch(`${API_BASE}/api/books?genre=${encodeURIComponent(topGenre)}&sort_by=rating&limit=4`);
      if (r.ok) return (await r.json()).books || [];
    }
    const regex = GENRE_PATTERNS[topGenre];
    return STATE.staticData.catalog
      .filter((b) => !regex || regex.test(String(b.top_tags || '')))
      .sort((a, b) => Number(b.average_rating || 0) - Number(a.average_rating || 0))
      .slice(0, 4);
  };

  const loadTrending = async () => {
    if (STATE.mode === 'api') {
      const r = await fetch(`${API_BASE}/api/books/trending?k=4`);
      if (r.ok) return (await r.json()).trending_books || [];
    }
    return STATE.staticData.trending.slice(0, 4);
  };

  const [, contentBooks, collabBooks, genreBooks, trendingBooks] = await Promise.all([
    loadRecPrimaryShelf(STATE.recPageMode),
    fetchRecommendationsByMode('content-based', 4),
    fetchRecommendationsByMode('collaborative', 4),
    loadGenreBooks(),
    loadTrending(),
  ]);

  renderBooksInto('recPageContentGrid', contentBooks, 'Add favourite books or interests to refine content matching.', {
    showMatch: true,
  });
  renderBooksInto('recPageCollabGrid', collabBooks, 'Rate more books to discover community reader twins.', {
    showMatch: true,
  });
  renderBooksInto('recPageGenreGrid', genreBooks, `No ${topGenre} highlights available.`);
  renderBooksInto('recPageTrendingGrid', trendingBooks, 'Trending feed will populate as activity grows.');
}

/* ==================== USER DASHBOARD & SVG ANALYTICS CHARTS ==================== */
async function loadUserDashboard() {
  if (!STATE.user) {
    openAuthModal('login');
    return;
  }

  let dash = null;
  let genreData = null;
  let actData = null;

  if (STATE.mode === 'api' && STATE.token) {
    try {
      const [dRes, gRes, aRes] = await Promise.all([
        authFetch('/api/analytics/dashboard'),
        authFetch('/api/analytics/genres'),
        authFetch('/api/analytics/activity'),
      ]);
      if (dRes.ok) dash = await dRes.json();
      if (gRes.ok) genreData = await gRes.json();
      if (aRes.ok) actData = await aRes.json();
    } catch {
      dash = null;
    }
  }

  if (!dash) {
    dash = buildStaticDashboardFallback();
    genreData = { genres: (dash.favourite_genres || []).map((g) => ({ genre: g.genre, score: g.count, events: g.count })) };
    actData = { breakdown: dash.interaction_breakdown || {}, timeline: [] };
  }

  const name = dash.user?.display_name || STATE.user.display_name || 'Reader';
  const welcomeH = document.getElementById('dashWelcomeHeading');
  const welcomeSub = document.getElementById('dashWelcomeSub');
  if (welcomeH) welcomeH.textContent = `Welcome back, ${name}`;
  if (welcomeSub) {
    const authors = (STATE.user.preferences?.favourite_authors || []).slice(0, 3).join(', ');
    welcomeSub.textContent = authors
      ? `Following favourite authors: ${authors}`
      : 'Track your saved shelf, ratings, and personalized analytics in real time.';
  }

  const summary = dash.summary || {};
  const setKpi = (id, val) => {
    const el = document.getElementById(id);
    if (el) el.textContent = Number(val || 0).toLocaleString();
  };
  setKpi('dashExploredCount', summary.total_books_explored);
  setKpi('dashFavCount', summary.total_favourites);
  setKpi('dashRatedCount', summary.total_ratings);
  setKpi('dashInteractionsCount', summary.total_interactions);

  // Sync wishlist set from backend truth
  if (Array.isArray(dash.wishlist_books)) {
    STATE.wishlistIds = new Set(dash.wishlist_books.map((b) => Number(b.book_id)));
  }

  // Personalized picks strip
  renderSkeletons('dashRecommendedGrid', 4);
  fetchRecommendationsByMode('hybrid', 4).then((recs) =>
    renderBooksInto('dashRecommendedGrid', recs, 'Complete onboarding or rate a book to unlock tailored picks.', {
      showMatch: true,
    })
  );

  // Interactive SVG Charts
  renderGenreAnalyticsChart('chartGenresBox', genreData?.genres || dash.favourite_genres || []);
  renderActivityAnalyticsChart(
    'chartActivityBox',
    actData || {
      interaction_breakdown: dash.interaction_breakdown || [],
      rating_distribution: dash.rating_distribution || [],
      most_searched_authors: dash.most_searched_authors || [],
    }
  );

  // Wishlist panel
  renderDashboardMiniBooks('dashFavouritesList', dash.wishlist_books || [], 'Your wishlist is empty. Click ♥ on any book to save it here.', true);

  // Recently viewed panel
  renderDashboardMiniBooks('dashRecentList', dash.recently_viewed || [], 'Explore any book cover to build your reading history.', false);

  // Activity stream panel
  const actListEl = document.getElementById('dashActivityList');
  if (actListEl) {
    const events = dash.recent_activity || [];
    if (!events.length) {
      actListEl.innerHTML = `<div class="bv-empty-state">No recorded reading interactions yet.</div>`;
    } else {
      actListEl.innerHTML = events
        .slice(0, 12)
        .map((ev) => {
          const timeStr = ev.timestamp ? new Date(Number(ev.timestamp) * 1000).toLocaleDateString() : 'Recent';
          const label = String(ev.event_type || 'view').replace('_', ' ').toUpperCase();
          return `<div class="bv-mini-row" ${ev.book_id ? `onclick="openBookDetails(${Number(ev.book_id)})"` : ''}>
            <div style="flex:1;min-width:0;">
              <div class="bv-list-title">${escapeHtml(label)} · ${escapeHtml(ev.title || ev.metadata_text || 'Activity')}</div>
              <div class="bv-list-sub">${escapeHtml(timeStr)}</div>
            </div>
          </div>`;
        })
        .join('');
    }
  }

  // Preferred Genres & Searches
  const pgEl = document.getElementById('dashPreferredGenres');
  if (pgEl) {
    const genreList = STATE.user.preferences?.favourite_genres || (dash.favourite_genres || []).map((g) => g.genre);
    const pills = genreList.map((g) => `<span class="bv-pill active">${escapeHtml(g)}</span>`).join('');
    pgEl.innerHTML = `${pills} <button type="button" class="bv-pill" onclick="navigate('onboarding')">✎ Edit Preferences</button>`;
  }

  const shEl = document.getElementById('dashSearchHistory');
  if (shEl) {
    const searches = dash.search_history || [];
    if (!searches.length) {
      shEl.innerHTML = `<div class="bv-empty-state">Your recent searches will appear here.</div>`;
    } else {
      shEl.innerHTML = searches
        .map(
          (term) => `<div class="bv-search-chip-row" onclick="replaySearchTerm('${escapeHtml(term)}')">
            <span>🔍 ${escapeHtml(term)}</span>
            <span style="color:var(--accent);font-weight:700;">Search →</span>
          </div>`
        )
        .join('');
    }
  }
}

function replaySearchTerm(term) {
  const input = document.getElementById('exploreSearchInput');
  if (input) input.value = term;
  navigate('explore');
}

function renderDashboardMiniBooks(containerId, books, emptyMsg, allowRemove) {
  const el = document.getElementById(containerId);
  if (!el) return;
  if (!books || !books.length) {
    el.innerHTML = `<div class="bv-empty-state">${escapeHtml(emptyMsg)}</div>`;
    return;
  }
  el.innerHTML = books
    .slice(0, 10)
    .map(
      (b) => `<div class="bv-mini-row" onclick="openBookDetails(${Number(b.book_id)})">
        <img src="${escapeHtml(safeCover(b))}" alt="${escapeHtml(b.title)}" onerror="handleCoverError(this, '${escapeHtml(b.title)}', '${escapeHtml(b.authors)}')">
        <div class="bv-list-info">
          <div class="bv-list-title">${escapeHtml(b.title)}</div>
          <div class="bv-list-sub">${escapeHtml(b.authors)} · ★ ${Number(b.average_rating || 0).toFixed(2)}</div>
        </div>
        ${allowRemove ? `<button type="button" class="bv-btn-xs" onclick="event.stopPropagation(); toggleWishlist(${Number(b.book_id)})">Remove</button>` : ''}
      </div>`
    )
    .join('');
}

function renderGenreAnalyticsChart(containerId, genreRows) {
  const el = document.getElementById(containerId);
  if (!el) return;
  if (!genreRows || !genreRows.length) {
    el.innerHTML = `<div class="bv-empty-state">Explore books or set onboarding genres to view your taste breakdown.</div>`;
    return;
  }
  const items = genreRows.slice(0, 6);
  const maxVal = Math.max(1, ...items.map((r) => Number(r.score ?? r.count ?? 1)));
  const colors = ['#5B4AE6', '#7C3AED', '#2563EB', '#0F766E', '#D97706', '#E11D48'];

  const barsHtml = items
    .map((item, idx) => {
      const val = Number(item.score ?? item.count ?? 1);
      const pct = Math.max(8, Math.round((val / maxVal) * 100));
      const color = colors[idx % colors.length];
      return `<div class="bv-svg-bar-row" title="${escapeHtml(item.genre)}: ${val.toFixed(1)} affinity score">
        <span class="bv-svg-bar-label">${escapeHtml(item.genre)}</span>
        <div class="bv-svg-bar-track">
          <div class="bv-svg-bar-fill" style="width:${pct}%;background:${color};"></div>
        </div>
        <span class="bv-svg-bar-val">${Number.isInteger(val) ? val : val.toFixed(1)}</span>
      </div>`;
    })
    .join('');

  el.innerHTML = `<div class="bv-svg-bar-list">${barsHtml}</div>
    <div class="bv-chart-legend">
      <span class="bv-chart-legend-item"><span class="bv-chart-dot" style="background:#5B4AE6;"></span>Weighted genre affinity (views, ratings, wishlist &amp; preferences)</span>
    </div>`;
}

function renderActivityAnalyticsChart(containerId, actData) {
  const el = document.getElementById(containerId);
  if (!el) return;
  const rawBreakdown = actData?.interaction_breakdown ?? actData?.breakdown ?? {};
  const entries = Array.isArray(rawBreakdown)
    ? rawBreakdown.map((item) => [String(item.type || 'activity'), Number(item.count || 0)]).filter(([, c]) => c > 0)
    : Object.entries(rawBreakdown).filter(([, count]) => Number(count) > 0);

  if (!entries.length) {
    el.innerHTML = `<div class="bv-empty-state">Your reading actions (views, searches, ratings, wishlists) will chart here as you interact.</div>`;
    return;
  }

  // Interactive SVG bar chart of interaction signals
  const maxC = Math.max(1, ...entries.map(([, v]) => Number(v)));
  const barW = Math.min(54, Math.floor(280 / Math.max(1, entries.length)));
  const chartW = Math.max(300, entries.length * (barW + 20) + 24);
  const svgBars = entries
    .map(([key, count], idx) => {
      const h = Math.max(10, Math.round((Number(count) / maxC) * 105));
      const x = 18 + idx * (barW + 20);
      const y = 122 - h;
      const pretty = key.replace(/_/g, ' ');
      return `<g class="bv-chart-col">
        <title>${escapeHtml(pretty)}: ${count}</title>
        <rect x="${x}" y="${y}" width="${barW}" height="${h}" rx="6" fill="url(#bvActGrad)" opacity="0.92"></rect>
        <text x="${x + barW / 2}" y="${y - 6}" text-anchor="middle" font-size="11" font-weight="700" fill="currentColor">${count}</text>
        <text x="${x + barW / 2}" y="140" text-anchor="middle" font-size="10" fill="var(--text-muted)">${escapeHtml(pretty.slice(0, 10))}</text>
      </g>`;
    })
    .join('');

  const topSearch = (actData?.most_searched_authors || [])[0];
  el.innerHTML = `<svg viewBox="0 0 ${chartW} 152" width="100%" height="175" role="img" aria-label="Reading Activity Chart" style="color:var(--primary);overflow:visible;">
    <defs>
      <linearGradient id="bvActGrad" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="#5B4AE6"/><stop offset="100%" stop-color="#8B7EFF"/>
      </linearGradient>
    </defs>
    <line x1="10" y1="122" x2="${chartW - 10}" y2="122" stroke="var(--border)" stroke-width="1"/>
    ${svgBars}
  </svg>
  <div class="bv-chart-legend">
    <span>Total Events: <strong>${entries.reduce((s, [, c]) => s + Number(c), 0)}</strong></span>
    ${topSearch ? `<span>· Top Search/Author: <strong>${escapeHtml(topSearch.term)}</strong></span>` : ''}
  </div>`;
}

function buildStaticDashboardFallback() {
  const store = getStaticStore();
  const uid = String(STATE.user?.user_id || 0);
  const wlIds = store.wishlists?.[uid] || [];
  const wishBooks = wlIds.map((id) => STATE.staticData.catalogMap.get(Number(id))).filter(Boolean);
  const userRatings = store.ratings?.[uid] || {};
  const recentEvs = store.activity?.[uid] || [];
  const breakdown = {};
  recentEvs.forEach((ev) => {
    breakdown[ev.event_type] = (breakdown[ev.event_type] || 0) + 1;
  });
  const viewedIds = [...new Set(recentEvs.filter((e) => e.book_id).map((e) => Number(e.book_id)))];
  const recentBooks = viewedIds.map((id) => STATE.staticData.catalogMap.get(id)).filter(Boolean);

  return {
    user: STATE.user,
    summary: {
      total_books_explored: viewedIds.length,
      total_favourites: wishBooks.length,
      total_ratings: Object.keys(userRatings).length,
      total_interactions: recentEvs.length,
    },
    favourite_genres: (STATE.user?.preferences?.favourite_genres || ['Fiction']).map((g) => ({ genre: g, count: 5 })),
    interaction_breakdown: breakdown,
    wishlist_books: wishBooks,
    recently_viewed: recentBooks,
    recent_activity: recentEvs,
    search_history: store.searches?.[uid] || [],
  };
}

/* ==================== ADMIN PORTAL ==================== */
async function loadAdminDashboard() {
  if (STATE.user?.role !== 'admin') {
    showToast('Administrator privileges required.');
    navigate('home');
    return;
  }
  await Promise.all([fetchAdminOverview(), loadAdminCatalogTable()]);
}

async function fetchAdminOverview() {
  if (STATE.mode !== 'api' || !STATE.token) return;
  try {
    const r = await authFetch('/api/admin/dashboard');
    if (!r.ok) {
      showToast('Admin authorization check failed.');
      return;
    }
    const d = await r.json();
    const s = d.stats || {};
    const setAdm = (id, v) => {
      const el = document.getElementById(id);
      if (el) el.textContent = Number(v || 0).toLocaleString();
    };
    setAdm('admUsers', s.total_registered_users);
    setAdm('admBooks', s.total_books);
    setAdm('admRatings', s.total_ratings);
    setAdm('admReviews', s.total_reviews);

    const monEl = document.getElementById('adminMonitorList');
    if (monEl) {
      const acts = d.recent_activity || [];
      const revs = d.recent_reviews || [];
      const rows = [
        ...revs.map((rv) => `<div class="bv-mini-row"><strong>Review ★${rv.rating}</strong> · Book #${rv.book_id} by ${escapeHtml(rv.author_name)}: "${escapeHtml(rv.comment)}"</div>`),
        ...acts.slice(0, 8).map((ac) => `<div class="bv-mini-row"><strong>${escapeHtml(ac.event_type)}</strong> · User #${ac.user_id} → Book #${ac.book_id}</div>`),
      ];
      monEl.innerHTML = rows.length ? rows.join('') : `<div class="bv-empty-state">No recent user activity or reviews recorded.</div>`;
    }
  } catch {
    showToast('Unable to load admin metrics.');
  }
}

async function loadAdminCatalogTable() {
  const filter = (document.getElementById('adminBookFilterInput')?.value || '').trim();
  const tbody = document.querySelector('#adminBooksTable tbody');
  if (!tbody) return;
  let books = [];
  if (STATE.mode === 'api') {
    const params = new URLSearchParams({ limit: '20', sort_by: 'popularity' });
    if (filter) params.set('q', filter);
    const r = await authFetch(`/api/books?${params.toString()}`);
    if (r.ok) books = (await r.json()).books || [];
  }
  if (!books.length) {
    tbody.innerHTML = `<tr><td colspan="5">No catalog books matched your query.</td></tr>`;
    return;
  }
  tbody.innerHTML = books
    .map((b) => {
      const bid = Number(b.book_id);
      STATE.bookCache.set(bid, b);
      return `<tr>
        <td>#${bid}</td>
        <td>${escapeHtml(b.title)}</td>
        <td>${escapeHtml(b.authors)}</td>
        <td>★ ${Number(b.average_rating || 0).toFixed(2)}</td>
        <td>
          <div class="bv-table-actions">
            <button type="button" class="bv-btn-xs" onclick="editAdminBook(${bid})">Edit</button>
            <button type="button" class="bv-btn-danger-soft" onclick="deleteAdminBook(${bid})">Delete</button>
          </div>
        </td>
      </tr>`;
    })
    .join('');
}

function editAdminBook(bookId) {
  const b = STATE.bookCache.get(Number(bookId));
  if (!b) return;
  document.getElementById('admEditBookId').value = String(b.book_id);
  document.getElementById('admTitle').value = b.title || '';
  document.getElementById('admAuthors').value = b.authors || '';
  document.getElementById('admGenres').value = b.genres || b.top_tags || '';
  document.getElementById('admYear').value = b.original_publication_year ? Math.round(Number(b.original_publication_year)) : '';
  document.getElementById('admImageUrl').value = b.image_url || '';
  document.getElementById('admDescription').value = b.description || '';
  document.getElementById('adminBookFormTitle').textContent = `Edit Book #${b.book_id}`;
  document.getElementById('admSubmitBtn').textContent = 'Save Book Changes';
}

function resetAdminForm() {
  document.getElementById('adminBookForm')?.reset();
  const editId = document.getElementById('admEditBookId');
  if (editId) editId.value = '';
  const head = document.getElementById('adminBookFormTitle');
  if (head) head.textContent = 'Add New Book to Catalog';
  const btn = document.getElementById('admSubmitBtn');
  if (btn) btn.textContent = 'Save Book';
}

async function submitAdminBook(event) {
  event.preventDefault();
  const editId = (document.getElementById('admEditBookId')?.value || '').trim();
  const yearVal = (document.getElementById('admYear')?.value || '').trim();
  const payload = {
    title: (document.getElementById('admTitle')?.value || '').trim(),
    authors: (document.getElementById('admAuthors')?.value || '').trim(),
    genres: (document.getElementById('admGenres')?.value || '').trim() || 'Fiction',
    publication_year: yearVal ? Number(yearVal) : null,
    image_url: (document.getElementById('admImageUrl')?.value || '').trim() || null,
    description: (document.getElementById('admDescription')?.value || '').trim() || null,
  };
  if (!payload.title || !payload.authors) return showToast('Title and Authors are required.');

  const url = editId ? `/api/admin/books/${editId}` : '/api/admin/books';
  const method = editId ? 'PUT' : 'POST';
  const r = await authFetch(url, { method, body: JSON.stringify(payload) });
  const d = await r.json().catch(() => ({}));
  if (!r.ok) {
    showToast(d.detail || 'Admin catalog action failed.');
    return;
  }
  showToast(editId ? `Updated book #${editId}!` : `Added book "${payload.title}" to catalog!`);
  resetAdminForm();
  await Promise.all([fetchAdminOverview(), loadAdminCatalogTable(), loadPlatformStats()]);
}

async function deleteAdminBook(bookId) {
  if (!window.confirm(`Delete book #${bookId} from catalog?`)) return;
  const r = await authFetch(`/api/admin/books/${bookId}`, { method: 'DELETE' });
  if (!r.ok) {
    const d = await r.json().catch(() => ({}));
    showToast(d.detail || 'Delete failed.');
    return;
  }
  showToast(`Deleted book #${bookId}.`);
  await Promise.all([fetchAdminOverview(), loadAdminCatalogTable(), loadPlatformStats()]);
}

/* ==================== TECHNICAL MODEL INSIGHTS ==================== */
async function loadInsightsView() {
  const tbody = document.querySelector('#insightsMetricsTable tbody');
  let rows = STATE.staticData.metrics || [];
  if (STATE.mode === 'api') {
    try {
      const r = await fetch(`${API_BASE}/api/metrics`);
      if (r.ok) rows = (await r.json()).results || [];
    } catch {
      // use static
    }
  }
  if (tbody && rows.length) {
    tbody.innerHTML = rows
      .map((row) => {
        const isHybrid = String(row.model || '').toLowerCase().includes('hybrid');
        const fmt = (v) => (typeof v === 'number' ? v.toFixed(4) : escapeHtml(v ?? '—'));
        return `<tr class="${isHybrid ? 'is-hybrid' : ''}">
          <td>${escapeHtml(row.model)}</td>
          <td>${fmt(row['P@10'] ?? row.p10)}</td>
          <td>${fmt(row['R@10'] ?? row.r10)}</td>
          <td>${fmt(row['NDCG@10'] ?? row.ndcg10)}</td>
          <td>${fmt(row['MAP@10'] ?? row.map10)}</td>
          <td>${fmt(row['NDCG@20'] ?? row.ndcg20)}</td>
        </tr>`;
      })
      .join('');
  }
  syncInsightWeights();
}

async function syncInsightWeights() {
  const a = Number(document.getElementById('insAlpha')?.value ?? 0.4);
  const b = Number(document.getElementById('insBeta')?.value ?? 0.4);
  const g = Number(document.getElementById('insGamma')?.value ?? 0.2);

  const setV = (id, v) => {
    const el = document.getElementById(id);
    if (el) el.textContent = v.toFixed(2);
  };
  setV('insAlphaVal', a);
  setV('insBetaVal', b);
  setV('insGammaVal', g);

  const statusEl = document.getElementById('insEngineStatus');
  if (!statusEl) return;
  statusEl.innerHTML = `<div>Active Weights → <strong>CF: ${a.toFixed(2)}</strong> · <strong>CBF: ${b.toFixed(2)}</strong> · <strong>BEH: ${g.toFixed(2)}</strong></div>`;

  const preview = await fetchRecommendationsByMode('hybrid', 3, { alpha: a, beta: b, gamma: g });
  if (preview.length) {
    statusEl.innerHTML += `<div>Top Preview: ${preview.map((p) => `<strong>${escapeHtml(p.title)}</strong>`).join(' · ')}</div>`;
  }
}

/* ==================== BOOTSTRAP ==================== */
document.addEventListener('DOMContentLoaded', bootApp);
