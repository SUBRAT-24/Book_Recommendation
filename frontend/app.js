// =========================================================================
// BookVerse Frontend Application
// Connects cleanly to FastAPI Python Backend (`/api/...`) OR runs identically
// in Static Edge Mode (GitHub Pages) using exported Goodbooks-10k artifacts
// and real browser TF-IDF / Item-KNN / Exponential Time-Decay / Bayesian engines.
// =========================================================================

const STATE = {
  mode: 'detecting', // 'api' | 'static'
  currentView: 'home',
  previousView: 'home',
  currentUser: null, // { user_id, username, display_name, account_type }
  weights: { alpha: 0.70, beta: 0.20, gamma: 0.10 },
  homeCategory: 'All Books',
  homeRecMode: 'best',
  recPageMode: 'best',
  exploreCategory: 'All Books',
  explorePage: 1,
  starterSelectedIds: new Set([1, 2, 24]),
  currentDetailBookId: null
};

const CACHE = {
  catalog: null,
  catalogMap: null,
  users: null,
  trending: null,
  gateway: null,
  twins: null,
  metrics: null
};

// =========================================================================
// 1. SAFE HELPERS & TYPOGRAPHIC BOOK COVER FALLBACK (NO RANDOM STOCK PHOTOS)
// =========================================================================
function escapeHtml(str) {
  return String(str || '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function extractPrimaryGenre(topTagsStr) {
  const tags = String(topTagsStr || '').toLowerCase();
  const map = [
    ['science fiction', 'Science Fiction'],
    ['sci fi', 'Science Fiction'],
    ['fantasy', 'Fantasy'],
    ['mystery', 'Mystery'],
    ['romance', 'Romance'],
    ['self help', 'Self-Development'],
    ['personal development', 'Self-Development'],
    ['psychology', 'Self-Development'],
    ['technology', 'Technology'],
    ['computer', 'Technology'],
    ['historical fiction', 'Historical Fiction'],
    ['classics', 'Classics'],
    ['nonfiction', 'Non-Fiction'],
    ['non fiction', 'Non-Fiction'],
    ['young adult', 'Young Adult'],
    ['fiction', 'Fiction']
  ];
  for (const [needle, label] of map) {
    if (tags.includes(needle)) return label;
  }
  return 'General Fiction';
}

function makeTypographicCover(book) {
  const palettes = [
    ['#132238', '#274060', '#F0ECFA'],
    ['#2D1E40', '#4C3375', '#FAF7F2'],
    ['#1E3A34', '#2F5D50', '#F2EFE9'],
    ['#3D1E2E', '#6B324E', '#FDF8F5'],
    ['#1B2A4A', '#3B429F', '#EEF2FF']
  ];
  const pal = palettes[Math.abs(Number(book.book_id || 1)) % palettes.length];
  const rawTitle = String(book.title || 'BookVerse Edition').split('(')[0].trim();
  const titleWords = rawTitle.split(/\s+/);
  const lines = [];
  let current = '';
  for (const w of titleWords) {
    if ((current + ' ' + w).trim().length > 17 && current) {
      lines.push(current);
      current = w;
      if (lines.length >= 3) break;
    } else {
      current = (current + ' ' + w).trim();
    }
  }
  if (current && lines.length < 4) lines.push(current);

  const author = String(book.authors || 'Unknown Author').split(',')[0].trim().slice(0, 26);
  const genre = extractPrimaryGenre(book.top_tags).toUpperCase();

  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="300" height="450" viewBox="0 0 300 450">
    <defs>
      <linearGradient id="g" x1="0" y1="0" x2="1" y2="1">
        <stop offset="0%" stop-color="${pal[0]}"/>
        <stop offset="100%" stop-color="${pal[1]}"/>
      </linearGradient>
    </defs>
    <rect width="300" height="450" fill="url(#g)"/>
    <rect x="18" y="18" width="264" height="414" rx="10" fill="none" stroke="${pal[2]}" stroke-opacity="0.28" stroke-width="1.5"/>
    <text x="150" y="64" text-anchor="middle" fill="${pal[2]}" fill-opacity="0.78" font-family="sans-serif" font-size="11" font-weight="700" letter-spacing="2">${escapeHtml(genre)}</text>
    <line x1="95" y1="84" x2="205" y2="84" stroke="${pal[2]}" stroke-opacity="0.3" stroke-width="1"/>
    ${lines.map((ln, idx) => `<text x="150" y="${175 + idx * 32}" text-anchor="middle" fill="#FFFFFF" font-family="Georgia, serif" font-size="22" font-weight="700">${escapeHtml(ln)}</text>`).join('')}
    <line x1="115" y1="335" x2="185" y2="335" stroke="${pal[2]}" stroke-opacity="0.35" stroke-width="1"/>
    <text x="150" y="370" text-anchor="middle" fill="${pal[2]}" fill-opacity="0.92" font-family="sans-serif" font-size="13" font-weight="600">${escapeHtml(author)}</text>
    <text x="150" y="410" text-anchor="middle" fill="${pal[2]}" fill-opacity="0.55" font-family="sans-serif" font-size="10">BOOKVERSE EDITION</text>
  </svg>`;
  return `data:image/svg+xml;charset=UTF-8,${encodeURIComponent(svg)}`;
}

function getBookCoverUrl(book) {
  const url = String(book.image_url || '').trim();
  if (!url || url.includes('nophoto')) {
    return makeTypographicCover(book);
  }
  return url;
}

// =========================================================================
// 2. LIVE CLIENT-SIDE ML ENGINE (STATIC EDGE FALLBACK FOR GITHUB PAGES)
// =========================================================================
const ML_ENGINE = {
  built: false,
  idf: new Map(),
  bookVectors: [],
  bookVecMap: new Map(),

  tokenize(book) {
    const raw = `${book.title || ''} ${book.authors || ''} ${(book.top_tags || '').replace(/,/g, ' ')}`.toLowerCase();
    return raw.replace(/[^a-z0-9\s]/g, ' ').split(/\s+/).filter(t => t.length >= 2);
  },

  buildIndex(catalog) {
    if (this.built || !catalog || !catalog.length) return;
    const df = new Map();
    const tokenized = catalog.map(b => {
      const toks = this.tokenize(b);
      new Set(toks).forEach(t => df.set(t, (df.get(t) || 0) + 1));
      return { book: b, toks };
    });

    const N = catalog.length;
    df.forEach((count, term) => {
      if (count >= 2 && count < N * 0.8) {
        this.idf.set(term, Math.log((N + 1) / (count + 1)) + 1.0);
      }
    });

    const C = 4.00, m = 40000;
    this.bookVectors = tokenized.map(({ book, toks }) => {
      const tf = new Map();
      toks.forEach(t => { if (this.idf.has(t)) tf.set(t, (tf.get(t) || 0) + 1); });
      const vec = new Map();
      let normSq = 0;
      tf.forEach((cnt, t) => {
        const w = (1 + Math.log(cnt)) * this.idf.get(t);
        vec.set(t, w);
        normSq += w * w;
      });
      const norm = Math.sqrt(normSq) || 1;
      vec.forEach((w, t) => vec.set(t, w / norm));

      const v = Number(book.ratings_count || 1000);
      const R = Number(book.average_rating || 4.0);
      const bayesianPop = ((v / (v + m)) * R) + ((m / (v + m)) * C);
      const tagSet = new Set((book.top_tags || '').split(',').map(x => x.trim().toLowerCase()).filter(Boolean));
      const entry = { book, vec, tagSet, bayesianPop };
      this.bookVecMap.set(book.book_id, entry);
      return entry;
    });
    this.built = true;
  },

  scoreCustomUser(ratedMap, eventsList, trendingMap, alpha, beta, gamma, k = 10) {
    const ratedIds = new Set(Object.keys(ratedMap).map(Number));
    const centroid = new Map();
    const likedTags = new Map();

    Object.entries(ratedMap).forEach(([bidStr, rating]) => {
      if (Number(rating) < 3.5) return;
      const entry = this.bookVecMap.get(Number(bidStr));
      if (!entry) return;
      entry.vec.forEach((val, term) => centroid.set(term, (centroid.get(term) || 0) + val * Number(rating)));
      entry.tagSet.forEach(t => likedTags.set(t, (likedTags.get(t) || 0) + Number(rating)));
    });

    let normSq = 0;
    centroid.forEach(v => { normSq += v * v; });
    const norm = Math.sqrt(normSq) || 1;
    centroid.forEach((v, k2) => centroid.set(k2, v / norm));
    const hasProfile = centroid.size > 0;

    const lam = Math.log(2) / 30.0;
    const personalBeh = new Map();
    const nowMs = Date.now();
    eventsList.forEach(ev => {
      const daysAgo = Math.max(0, (nowMs - new Date(ev.timestamp).getTime()) / 86400000);
      personalBeh.set(ev.book_id, (personalBeh.get(ev.book_id) || 0) + (ev.weight || 1) * Math.exp(-lam * daysAgo));
    });

    const scored = [];
    let maxCf = 1e-6, maxCbf = 1e-6, maxBeh = 1e-6;
    for (const entry of this.bookVectors) {
      const bid = entry.book.book_id;
      if (ratedIds.has(bid)) continue;

      let cbfRaw = 0;
      if (hasProfile) {
        entry.vec.forEach((w, term) => { const uw = centroid.get(term); if (uw) cbfRaw += w * uw; });
      } else {
        cbfRaw = entry.bayesianPop / 5.0;
      }

      let cfRaw = 0;
      if (likedTags.size > 0) {
        entry.tagSet.forEach(t => { cfRaw += (likedTags.get(t) || 0); });
      } else {
        cfRaw = entry.bayesianPop;
      }

      const behRaw = (personalBeh.get(bid) || 0) + 0.05 * (trendingMap.get(bid) || 0) + (entry.bayesianPop * 0.2);
      if (cfRaw > maxCf) maxCf = cfRaw;
      if (cbfRaw > maxCbf) maxCbf = cbfRaw;
      if (behRaw > maxBeh) maxBeh = behRaw;
      scored.push({ book: entry.book, cfRaw, cbfRaw, behRaw });
    }

    const sumW = alpha + beta + gamma || 1;
    const wCf = alpha / sumW, wCbf = beta / sumW, wBeh = gamma / sumW;

    const ranked = scored.map(item => {
      const cf = item.cfRaw / maxCf;
      const cbf = item.cbfRaw / maxCbf;
      const beh = item.behRaw / maxBeh;
      const final = (wCf * cf) + (wCbf * cbf) + (wBeh * beh);
      return { ...item.book, cf, cbf, beh, final };
    }).sort((a, b) => b.final - a.final);

    return ranked.slice(0, k);
  }
};

// =========================================================================
// 3. LOCAL PERSISTENCE (AUTH, FAVOURITES, RATINGS, REVIEWS, SEARCH HISTORY)
// =========================================================================
function activeUid() {
  return STATE.currentUser ? Number(STATE.currentUser.user_id) : 1;
}

function lsGet(key, fallback) {
  try { return JSON.parse(localStorage.getItem(key) || JSON.stringify(fallback)); } catch { return fallback; }
}
function lsSet(key, val) {
  localStorage.setItem(key, JSON.stringify(val));
}

function getFavouriteIds() {
  return new Set(lsGet(`bv_favs_${activeUid()}`, []));
}
function toggleLocalFav(bookId) {
  const uid = activeUid();
  const list = lsGet(`bv_favs_${uid}`, []);
  const idx = list.indexOf(Number(bookId));
  let added = false;
  if (idx >= 0) list.splice(idx, 1);
  else { list.unshift(Number(bookId)); added = true; }
  lsSet(`bv_favs_${uid}`, list);
  return added;
}

function getUserRatingsLocal() {
  return lsGet(`bv_ratings_${activeUid()}`, {});
}
function saveUserRatingLocal(bookId, rating) {
  const map = getUserRatingsLocal();
  map[String(bookId)] = Number(rating);
  lsSet(`bv_ratings_${activeUid()}`, map);
  return map;
}

function recordRecentlyViewedLocal(bookId) {
  const uid = activeUid();
  const arr = lsGet(`bv_recent_${uid}`, []).filter(id => id !== Number(bookId));
  arr.unshift(Number(bookId));
  lsSet(`bv_recent_${uid}`, arr.slice(0, 12));
}

function recordSearchHistory(query) {
  const q = String(query || '').trim();
  if (!q) return;
  const uid = activeUid();
  const hist = lsGet(`bv_searches_${uid}`, []).filter(x => x.toLowerCase() !== q.toLowerCase());
  hist.unshift(q);
  lsSet(`bv_searches_${uid}`, hist.slice(0, 10));
}

function getLocalEvents() {
  return lsGet('bv_events', []);
}
function saveLocalEvent(uid, bid, type) {
  const weights = { view: 1.0, click: 2.0, wishlist: 4.0, high_rating: 5.0 };
  const evs = getLocalEvents();
  evs.unshift({
    event_id: 900000 + evs.length + 1,
    user_id: Number(uid),
    book_id: Number(bid),
    event_type: type,
    weight: weights[type] || 1.0,
    timestamp: new Date().toISOString(),
    days_ago: 0.0,
    is_simulated: 0
  });
  lsSet('bv_events', evs.slice(0, 150));
}

async function loadStaticJson(name) {
  if (!CACHE[name]) {
    const res = await fetch(`static_data/${name}.json`);
    CACHE[name] = await res.json();
    if (name === 'catalog') {
      CACHE.catalogMap = new Map(CACHE.catalog.map(b => [b.book_id, b]));
      ML_ENGINE.buildIndex(CACHE.catalog);
    }
  }
  return CACHE[name];
}

// =========================================================================
// 4. UNIFIED BACKEND / STATIC EDGE DATA CLIENT
// =========================================================================
const API = {
  async init() {
    try {
      const ctrl = new AbortController();
      const t = setTimeout(() => ctrl.abort(), 1400);
      const res = await fetch('api/health', { signal: ctrl.signal });
      clearTimeout(t);
      if (res.ok) {
        const data = await res.json();
        if (data.status === 'healthy') {
          STATE.mode = 'api';
          return;
        }
      }
    } catch { /* fallback cleanly to static edge */ }
    STATE.mode = 'static';
    await Promise.all([loadStaticJson('catalog'), loadStaticJson('trending'), loadStaticJson('users')]);
  },

  async searchBooks(q = '', category = 'All Books', page = 1, limit = 8) {
    const genreParam = category === 'All Books' ? '' : category;
    if (STATE.mode === 'api') {
      const res = await fetch(`api/books?q=${encodeURIComponent(q)}&genre=${encodeURIComponent(genreParam)}&page=${page}&limit=${limit}`);
      return await res.json();
    }
    const catalog = await loadStaticJson('catalog');
    const qNorm = q.trim().toLowerCase();
    const gNorm = genreParam.trim().toLowerCase();
    const patterns = {
      'science fiction': /(science fiction|sci fi|dystopian)/,
      'self-development': /(self help|personal development|psychology|motivational)/,
      'technology': /(\btechnology\b|\btech\b|computer|programming|software|engineering)/
    };
    const gRegex = gNorm ? (patterns[gNorm] || new RegExp(gNorm)) : null;

    const filtered = catalog.filter(b => {
      const matchQ = !qNorm || b.title.toLowerCase().includes(qNorm) || b.authors.toLowerCase().includes(qNorm);
      const matchG = !gRegex || gRegex.test((b.top_tags || '').toLowerCase());
      return matchQ && matchG;
    });
    const start = (page - 1) * limit;
    return { total: filtered.length, page, limit, books: filtered.slice(start, start + limit) };
  },

  async getRecommendations(userId, mode = 'best', k = 8) {
    const weightsByMode = {
      best: STATE.weights,
      similar: { alpha: 0.15, beta: 0.75, gamma: 0.10 },
      popular: { alpha: 0.80, beta: 0.05, gamma: 0.15 }
    };
    const w = weightsByMode[mode] || STATE.weights;

    if (STATE.mode === 'api') {
      const res = await fetch(`api/recommendations/user/${userId}?k=${k}&alpha=${w.alpha}&beta=${w.beta}&gamma=${w.gamma}`);
      return await res.json();
    }
    await loadStaticJson('catalog');
    const [usersData, trendData] = await Promise.all([loadStaticJson('users'), loadStaticJson('trending')]);
    const u = usersData.users.find(x => x.user_id === Number(userId));
    const localRatings = getUserRatingsLocal();
    const localEvs = getLocalEvents().filter(e => e.user_id === Number(userId));

    if (!u || Object.keys(localRatings).length > 0) {
      const merged = { ...localRatings };
      if (u) u.ratings.forEach(r => { merged[String(r.book_id)] = r.rating; });
      const trendMap = new Map(trendData.trending_books.map(b => [b.book_id, b.trending_score]));
      const recs = ML_ENGINE.scoreCustomUser(merged, localEvs, trendMap, w.alpha, w.beta, w.gamma, k);
      return { user_id: userId, recommendations: recs };
    }

    const sum = w.alpha + w.beta + w.gamma || 1;
    const wCf = w.alpha / sum, wCbf = w.beta / sum, wBeh = w.gamma / sum;
    const scored = u.candidates.map(c => ({
      ...c,
      final: (wCf * c.cf) + (wCbf * c.cbf) + (wBeh * c.beh)
    })).sort((a, b) => b.final - a.final);
    return { user_id: userId, recommendations: scored.slice(0, k) };
  },

  async getColdStart(bookIds, k = 8) {
    if (STATE.mode === 'api') {
      const res = await fetch('api/recommendations/cold-start', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ book_ids: bookIds, k, beta: 0.65, gamma: 0.35 })
      });
      return await res.json();
    }
    await loadStaticJson('catalog');
    const trendData = await loadStaticJson('trending');
    const ratedMap = {};
    bookIds.forEach(id => { ratedMap[String(id)] = 5.0; });
    const trendMap = new Map(trendData.trending_books.map(b => [b.book_id, b.trending_score]));
    return { recommendations: ML_ENGINE.scoreCustomUser(ratedMap, [], trendMap, 0.0, 0.65, 0.35, k) };
  },

  async getBookDetails(bookId) {
    if (STATE.mode === 'api') {
      const res = await fetch(`api/books/${bookId}`);
      return await res.json();
    }
    await Promise.all([loadStaticJson('catalog'), loadStaticJson('twins')]);
    const book = CACHE.catalogMap.get(Number(bookId));
    const entry = CACHE.twins[String(bookId)];
    const mapPairs = (pairs) => (pairs || []).map(([bid, sim]) => {
      const item = CACHE.catalogMap.get(bid);
      return item ? { ...item, similarity: sim } : null;
    }).filter(Boolean);

    let cfList = [], cbfList = [];
    if (entry) {
      cfList = mapPairs(entry.cf);
      cbfList = mapPairs(entry.cbf);
    } else {
      const targetEntry = ML_ENGINE.bookVecMap.get(Number(bookId));
      const scored = [];
      if (targetEntry) {
        for (const cand of ML_ENGINE.bookVectors) {
          if (cand.book.book_id === book.book_id) continue;
          let sim = 0;
          targetEntry.vec.forEach((val, t) => { const cv = cand.vec.get(t); if (cv) sim += val * cv; });
          if (sim > 0.08) scored.push({ ...cand.book, similarity: Number(sim.toFixed(3)) });
        }
        scored.sort((a, b) => b.similarity - a.similarity);
      }
      cfList = scored.slice(0, 4);
      cbfList = scored.slice(0, 4);
    }

    const reviews = lsGet(`bv_reviews_${bookId}`, []);
    return { book, rating_histogram: null, reviews, collaborative_similar_books: cfList, content_similar_books: cbfList };
  },

  async getUserHistory(userId) {
    if (STATE.mode === 'api') {
      const res = await fetch(`api/users/${userId}/history`);
      return await res.json();
    }
    await loadStaticJson('catalog');
    const usersData = await loadStaticJson('users');
    const u = usersData.users.find(x => x.user_id === Number(userId));
    const localRated = getUserRatingsLocal();
    const localRatingRows = Object.entries(localRated).map(([bidStr, rating]) => {
      const b = CACHE.catalogMap.get(Number(bidStr));
      return b ? { ...b, rating } : null;
    }).filter(Boolean).reverse();
    const favBooks = Array.from(getFavouriteIds()).map(bid => CACHE.catalogMap.get(bid)).filter(Boolean);
    const recentBooks = lsGet(`bv_recent_${userId}`, []).map(bid => CACHE.catalogMap.get(bid)).filter(Boolean);
    return {
      user_id: userId,
      ratings: [...localRatingRows, ...(u ? u.ratings : [])],
      favorites: favBooks,
      recently_viewed: recentBooks,
      recent_events: getLocalEvents().filter(e => e.user_id === Number(userId))
    };
  },

  async logEvent(userId, bookId, eventType) {
    saveLocalEvent(userId, bookId, eventType);
    if (STATE.mode === 'api') {
      await fetch('api/events', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ user_id: userId, book_id: bookId, event_type: eventType })
      });
    }
  },

  async submitRating(userId, bookId, rating) {
    saveUserRatingLocal(bookId, rating);
    if (STATE.mode === 'api') {
      await fetch('api/ratings', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ user_id: userId, book_id: bookId, rating })
      });
    } else {
      saveLocalEvent(userId, bookId, rating >= 4 ? 'high_rating' : 'click');
    }
  },

  async submitReview(userId, bookId, authorName, rating, comment) {
    saveUserRatingLocal(bookId, rating);
    if (STATE.mode === 'api') {
      const res = await fetch('api/reviews', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ user_id: userId, book_id: bookId, author_name: authorName, rating, comment })
      });
      return await res.json();
    }
    const rev = {
      review_id: Date.now(), user_id: userId, book_id: bookId,
      author_name: authorName, rating, comment,
      created_at: new Date().toLocaleDateString()
    };
    const list = lsGet(`bv_reviews_${bookId}`, []);
    list.unshift(rev);
    lsSet(`bv_reviews_${bookId}`, list);
    return { status: 'published', review: rev };
  },

  async register(payload) {
    if (STATE.mode === 'api') {
      const res = await fetch('api/auth/register', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload)
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Could not create account.');
      return data.user;
    }
    const accounts = lsGet('bv_accounts', {});
    const uname = payload.username.trim().toLowerCase();
    if (accounts[uname]) throw new Error('Username already exists.');
    const uid = 100001 + Object.keys(accounts).length;
    const acc = {
      user_id: uid, username: uname, display_name: payload.display_name.trim(),
      email: payload.email.trim().toLowerCase(), password: payload.password, account_type: 'registered'
    };
    accounts[uname] = acc;
    lsSet('bv_accounts', accounts);
    const favList = lsGet(`bv_favs_${uid}`, []);
    payload.onboarding_books.forEach(bid => {
      if (!favList.includes(bid)) favList.push(bid);
      const rMap = lsGet(`bv_ratings_${uid}`, {});
      rMap[String(bid)] = 5;
      lsSet(`bv_ratings_${uid}`, rMap);
    });
    lsSet(`bv_favs_${uid}`, favList);
    return acc;
  },

  async login(payload) {
    if (STATE.mode === 'api') {
      const res = await fetch('api/auth/login', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload)
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Invalid login credentials.');
      return data.user;
    }
    if (payload.reader_id) {
      return {
        user_id: Number(payload.reader_id),
        username: `reader_${payload.reader_id}`,
        display_name: `Reader #${payload.reader_id}`,
        account_type: 'dataset_reader'
      };
    }
    const accounts = lsGet('bv_accounts', {});
    const ident = (payload.identifier || '').trim().toLowerCase();
    const found = Object.values(accounts).find(a => a.username === ident || a.email === ident);
    if (!found || found.password !== payload.password) throw new Error('Invalid username/email or password.');
    return found;
  },

  async getMetrics() {
    if (STATE.mode === 'api') {
      const res = await fetch('api/metrics');
      return await res.json();
    }
    return await loadStaticJson('metrics');
  },

  async getGatewayBooks() {
    if (STATE.mode === 'api') {
      const res = await fetch('api/books/gateway');
      return await res.json();
    }
    return await loadStaticJson('gateway');
  }
};

// =========================================================================
// 5. FRIENDLY EXPLANATIONS & BOOK CARD RENDERING
// =========================================================================
function computeFriendlyReason(book, mode = 'best') {
  if (book.reason && mode === 'best') return book.reason;
  const genre = extractPrimaryGenre(book.top_tags).toLowerCase();
  if (mode === 'similar') return `Because you enjoy ${genre}.`;
  if (mode === 'popular') return `Popular with readers who love ${genre}.`;
  const cf = Number(book.cf || 0), cbf = Number(book.cbf || 0), beh = Number(book.beh || 0);
  if (cbf >= cf && cbf >= beh && cbf > 0.15) return `Because you enjoy ${genre}.`;
  if (beh > cf && beh > cbf) return 'Based on your recent reading activity.';
  return 'Readers with similar interests enjoyed this book.';
}

function renderSkeletons(container, count = 8) {
  container.innerHTML = Array.from({ length: count }, () => `
    <div class="bv-skeleton-card">
      <div class="bv-skel-box"></div>
      <div class="bv-skel-line" style="width: 85%"></div>
      <div class="bv-skel-line" style="width: 55%"></div>
    </div>
  `).join('');
}

function buildBookCard(book, options = {}) {
  const favSet = getFavouriteIds();
  const isFav = favSet.has(Number(book.book_id));
  const genre = extractPrimaryGenre(book.top_tags);
  const coverUrl = getBookCoverUrl(book);
  const fallbackUri = makeTypographicCover(book);

  const card = document.createElement('article');
  card.className = 'bv-book-card';
  card.innerHTML = `
    <div>
      <div class="bv-cover-box" onclick="openBookDetails(${book.book_id})">
        <img src="${coverUrl}" alt="${escapeHtml(book.title)}" loading="lazy"
             onerror="this.onerror=null; this.src='${fallbackUri}';" />
        <button class="bv-fav-btn ${isFav ? 'active' : ''}" type="button"
                aria-label="Toggle favourite" title="${isFav ? 'Remove from favourites' : 'Add to favourites'}">
          ${isFav ? '♥' : '♡'}
        </button>
      </div>
      <div class="bv-card-meta-top">
        <span class="bv-genre-badge">${escapeHtml(genre)}</span>
        <span class="bv-rating-chip">★ ${Number(book.average_rating || 0).toFixed(2)}</span>
      </div>
      <h3 class="bv-book-title" onclick="openBookDetails(${book.book_id})">${escapeHtml(book.title)}</h3>
      <p class="bv-book-author">${escapeHtml(book.authors || 'Unknown Author')}</p>
      ${options.showReason ? `<div class="bv-reason-note">${escapeHtml(computeFriendlyReason(book, options.recMode))}</div>` : ''}
    </div>
    <div class="bv-card-footer">
      <button type="button" class="bv-details-btn" onclick="openBookDetails(${book.book_id})">View Details</button>
    </div>
  `;

  card.querySelector('.bv-fav-btn').addEventListener('click', (e) => {
    e.stopPropagation();
    handleToggleFavourite(book, e.currentTarget);
  });

  return card;
}

async function handleToggleFavourite(book, btnEl) {
  const added = toggleLocalFav(book.book_id);
  if (btnEl) {
    btnEl.classList.toggle('active', added);
    btnEl.textContent = added ? '♥' : '♡';
  }
  await API.logEvent(activeUid(), book.book_id, 'wishlist');
  showToast(added ? `Added "${book.title.slice(0, 26)}..." to favourites.` : 'Removed from favourites.');
  if (STATE.currentView === 'dashboard') loadDashboard();
}

// =========================================================================
// 6. NAVIGATION, THEME & MODALS
// =========================================================================
function navigate(view) {
  if (view === 'dashboard' && !STATE.currentUser) {
    openAuthModal('login');
    showToast('Please login to view your personal dashboard.');
    return;
  }
  STATE.previousView = STATE.currentView;
  STATE.currentView = view;

  document.querySelectorAll('.bv-view').forEach(v => v.classList.remove('active'));
  const target = document.getElementById(`view-${view}`);
  if (target) target.classList.add('active');

  document.querySelectorAll('.bv-nav-link').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.nav === view);
  });

  window.scrollTo({ top: 0, behavior: 'smooth' });

  if (view === 'explore') runExploreSearch(1);
  if (view === 'recommendations') { loadStarterDeck(); loadRecPage(); }
  if (view === 'dashboard') loadDashboard();
  if (view === 'insights') loadInsightsPage();
}

function scrollToSection(sectionId) {
  if (STATE.currentView !== 'home') {
    navigate('home');
    setTimeout(() => {
      document.getElementById(sectionId)?.scrollIntoView({ behavior: 'smooth' });
    }, 80);
  } else {
    document.getElementById(sectionId)?.scrollIntoView({ behavior: 'smooth' });
  }
}

function goBackFromDetails() {
  const backTarget = ['home', 'explore', 'recommendations', 'dashboard'].includes(STATE.previousView)
    ? STATE.previousView : 'explore';
  navigate(backTarget);
}

function toggleMobileMenu() {
  document.getElementById('mobileMenu').classList.toggle('open');
}

function toggleTheme() {
  const html = document.documentElement;
  const next = html.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
  html.setAttribute('data-theme', next);
  document.getElementById('themeIcon').textContent = next === 'dark' ? '☀️' : '🌙';
  localStorage.setItem('bv_theme', next);
}

function openQuickSearch() {
  document.getElementById('quickSearchOverlay').classList.add('open');
  setTimeout(() => document.getElementById('quickSearchInput').focus(), 50);
}
function closeQuickSearch() {
  document.getElementById('quickSearchOverlay').classList.remove('open');
}
function submitQuickSearch() {
  const q = document.getElementById('quickSearchInput').value.trim();
  closeQuickSearch();
  if (q) {
    recordSearchHistory(q);
    document.getElementById('exploreSearchInput').value = q;
  }
  navigate('explore');
}
document.getElementById('quickSearchInput').addEventListener('keydown', (e) => {
  if (e.key === 'Enter') submitQuickSearch();
});

// =========================================================================
// 7. HOME, EXPLORE, RECOMMENDATIONS & STARTER CALIBRATOR
// =========================================================================
async function loadHomeFeatured() {
  const grid = document.getElementById('homeFeaturedGrid');
  renderSkeletons(grid, 8);
  const res = await API.searchBooks('', STATE.homeCategory, 1, 8);
  grid.innerHTML = '';
  res.books.forEach(b => grid.appendChild(buildBookCard(b, { showReason: false })));
}

function selectHomeCategory(btn) {
  document.querySelectorAll('#homeCategoryPills .bv-pill').forEach(p => p.classList.remove('active'));
  btn.classList.add('active');
  STATE.homeCategory = btn.dataset.cat;
  loadHomeFeatured();
}

async function loadHomeRecommendations() {
  const grid = document.getElementById('homeRecGrid');
  renderSkeletons(grid, 4);
  const data = await API.getRecommendations(activeUid(), STATE.homeRecMode, 4);
  grid.innerHTML = '';
  data.recommendations.forEach(b => grid.appendChild(buildBookCard(b, { showReason: true, recMode: STATE.homeRecMode })));
}

function selectHomeRecFilter(mode, btn) {
  document.querySelectorAll('#section-recommendations .bv-rec-filter-bar .bv-pill').forEach(p => p.classList.remove('active'));
  btn.classList.add('active');
  STATE.homeRecMode = mode;
  loadHomeRecommendations();
}

async function runExploreSearch(page = 1) {
  STATE.explorePage = page;
  const q = document.getElementById('exploreSearchInput').value.trim();
  if (q) recordSearchHistory(q);

  const grid = document.getElementById('exploreBooksGrid');
  renderSkeletons(grid, 8);
  const data = await API.searchBooks(q, STATE.exploreCategory, page, 12);

  document.getElementById('exploreCountLabel').textContent =
    `Showing ${data.books.length} of ${data.total.toLocaleString()} books${STATE.exploreCategory !== 'All Books' ? ` in ${STATE.exploreCategory}` : ''}`;

  grid.innerHTML = '';
  if (!data.books.length) {
    grid.innerHTML = `<p class="bv-section-sub">No matching books found. Try another search or category.</p>`;
  } else {
    data.books.forEach(b => grid.appendChild(buildBookCard(b, { showReason: false })));
  }

  const totalPages = Math.ceil(data.total / 12);
  const pag = document.getElementById('explorePagination');
  pag.innerHTML = '';
  if (totalPages > 1) {
    if (page > 1) {
      const prev = document.createElement('button');
      prev.className = 'bv-pill'; prev.textContent = '← Previous';
      prev.onclick = () => runExploreSearch(page - 1);
      pag.appendChild(prev);
    }
    const cur = document.createElement('span');
    cur.className = 'bv-pill active'; cur.textContent = `Page ${page} of ${totalPages}`;
    pag.appendChild(cur);
    if (page < totalPages) {
      const nxt = document.createElement('button');
      nxt.className = 'bv-pill'; nxt.textContent = 'Next →';
      nxt.onclick = () => runExploreSearch(page + 1);
      pag.appendChild(nxt);
    }
  }
}

document.getElementById('exploreSearchInput').addEventListener('keydown', (e) => {
  if (e.key === 'Enter') runExploreSearch(1);
});

function selectExploreCategory(btn) {
  document.querySelectorAll('#exploreCategoryPills .bv-pill').forEach(p => p.classList.remove('active'));
  btn.classList.add('active');
  STATE.exploreCategory = btn.dataset.cat;
  runExploreSearch(1);
}

async function loadStarterDeck() {
  const deck = document.getElementById('starterDeckGrid');
  if (deck.children.length > 0) return;
  const gw = await API.getGatewayBooks();
  deck.innerHTML = '';
  gw.books.slice(0, 8).forEach(book => {
    const el = document.createElement('div');
    const selected = STATE.starterSelectedIds.has(book.book_id);
    el.className = `bv-starter-card ${selected ? 'selected' : ''}`;
    el.innerHTML = `
      <div class="bv-starter-check">✓</div>
      <img src="${getBookCoverUrl(book)}" alt="${escapeHtml(book.title)}" />
      <span>${escapeHtml(book.title.split('(')[0].trim())}</span>
    `;
    el.onclick = () => {
      if (STATE.starterSelectedIds.has(book.book_id)) {
        if (STATE.starterSelectedIds.size > 1) STATE.starterSelectedIds.delete(book.book_id);
      } else {
        if (STATE.starterSelectedIds.size < 3) STATE.starterSelectedIds.add(book.book_id);
        else showToast('You can choose up to 3 starter favourites.');
      }
      el.classList.toggle('selected', STATE.starterSelectedIds.has(book.book_id));
    };
    deck.appendChild(el);
  });
}

async function applyTasteCalibration() {
  const grid = document.getElementById('recPageGrid');
  renderSkeletons(grid, 8);
  const res = await API.getColdStart(Array.from(STATE.starterSelectedIds), 8);
  grid.innerHTML = '';
  res.recommendations.forEach(b => grid.appendChild(buildBookCard(b, { showReason: true, recMode: 'similar' })));
  showToast('Updated recommendations to match your selected books.');
}

async function loadRecPage() {
  const grid = document.getElementById('recPageGrid');
  renderSkeletons(grid, 8);
  const res = await API.getRecommendations(activeUid(), STATE.recPageMode, 8);
  grid.innerHTML = '';
  res.recommendations.forEach(b => grid.appendChild(buildBookCard(b, { showReason: true, recMode: STATE.recPageMode })));
}

function selectRecPageFilter(mode, btn) {
  document.querySelectorAll('#view-recommendations .bv-rec-filter-bar .bv-pill').forEach(p => p.classList.remove('active'));
  btn.classList.add('active');
  STATE.recPageMode = mode;
  loadRecPage();
}

// =========================================================================
// 8. DEDICATED BOOK DETAILS PAGE
// =========================================================================
async function openBookDetails(bookId) {
  STATE.currentDetailBookId = Number(bookId);
  recordRecentlyViewedLocal(bookId);
  API.logEvent(activeUid(), bookId, 'view');
  navigate('book-details');

  const container = document.getElementById('bookDetailsContainer');
  container.innerHTML = '<p class="bv-section-sub">Loading book details...</p>';

  const data = await API.getBookDetails(bookId);
  const b = data.book;
  const genre = extractPrimaryGenre(b.top_tags);
  const coverUrl = getBookCoverUrl(b);
  const fallbackUri = makeTypographicCover(b);
  const isFav = getFavouriteIds().has(b.book_id);
  const myRating = getUserRatingsLocal()[String(b.book_id)] || 0;

  const tagsList = String(b.top_tags || '').split(/\s+/).filter(Boolean).slice(0, 6);
  const pubYear = b.original_publication_year ? Math.round(b.original_publication_year) : 'Classic Edition';
  const overview = `Published originally in ${pubYear} by ${b.authors}, "${b.title}" explores themes centered around ${genre.toLowerCase()} (${tagsList.slice(0, 4).join(', ')}). Across ${Number(b.ratings_count || 0).toLocaleString()} reader ratings in the Goodbooks community, it holds an average rating of ${Number(b.average_rating || 0).toFixed(2)} out of 5 stars.`;

  let histHtml = '';
  if (data.rating_histogram) {
    const h = data.rating_histogram;
    const totalH = Object.values(h).reduce((a, c) => a + c, 0) || 1;
    histHtml = `<div class="bv-hist-bars">` + [5, 4, 3, 2, 1].map(star => {
      const pct = Math.round(((h[String(star)] || 0) / totalH) * 100);
      return `<div class="bv-hist-row"><span>${star} ★</span><div class="bv-hist-track"><div class="bv-hist-fill" style="width:${pct}%"></div></div><span>${pct}%</span></div>`;
    }).join('') + `</div>`;
  }

  const similarBooks = [...(data.content_similar_books || []), ...(data.collaborative_similar_books || [])]
    .filter((v, idx, arr) => arr.findIndex(x => x.book_id === v.book_id) === idx)
    .slice(0, 4);

  container.innerHTML = `
    <div class="bv-details-hero">
      <div class="bv-details-cover">
        <img src="${coverUrl}" alt="${escapeHtml(b.title)}" onerror="this.onerror=null; this.src='${fallbackUri}';" />
      </div>
      <div>
        <span class="bv-genre-badge" style="margin-bottom:10px; display:inline-block;">${escapeHtml(genre)}</span>
        <h1 class="bv-details-title">${escapeHtml(b.title)}</h1>
        <div class="bv-details-author">by ${escapeHtml(b.authors)}</div>

        <div class="bv-details-stats">
          <span class="bv-rating-chip">★ ${Number(b.average_rating || 0).toFixed(2)} Average Rating</span>
          <span>• ${Number(b.ratings_count || 0).toLocaleString()} Community Ratings</span>
          <span>• Published ${escapeHtml(pubYear)}</span>
        </div>

        <p class="bv-details-synopsis">${escapeHtml(overview)}</p>

        <div class="bv-details-actions">
          <button type="button" class="bv-btn-primary" id="detailsFavBtn">
            ${isFav ? '♥ Saved in Favourites' : '♡ Add to Favourites'}
          </button>
          <div class="bv-star-row">
            <span style="font-size:0.86rem; font-weight:700; margin-right:4px;">Rate this book:</span>
            ${[1, 2, 3, 4, 5].map(st => `
              <button type="button" class="bv-star-btn ${myRating === st ? 'active' : ''}"
                      onclick="rateFromDetails(${b.book_id}, ${st}, this)">${st} ★</button>
            `).join('')}
          </div>
        </div>

        ${histHtml}
      </div>
    </div>

    <div class="bv-dash-two-col" style="margin-bottom:44px;">
      <div class="bv-dash-panel">
        <h3>Write a Reader Review</h3>
        <form class="bv-review-form" onsubmit="submitDetailReview(event, ${b.book_id})">
          <div class="bv-star-row">
            <span style="font-size:0.84rem;">Rating:</span>
            <select id="reviewRatingSelect" class="bv-pill" style="padding:6px 12px;">
              <option value="5">5 ★ — Loved it</option>
              <option value="4">4 ★ — Really liked it</option>
              <option value="3">3 ★ — Liked it</option>
              <option value="2">2 ★ — It was okay</option>
              <option value="1">1 ★ — Not for me</option>
            </select>
          </div>
          <textarea id="reviewCommentInput" required placeholder="Share what you liked about this story..."></textarea>
          <button type="submit" class="bv-btn-primary sm" style="align-self:flex-start;">Publish Review</button>
        </form>
      </div>

      <div class="bv-dash-panel">
        <h3>Reader Reviews</h3>
        <div id="detailsReviewsList">
          ${renderReviewsList(data.reviews)}
        </div>
      </div>
    </div>

    <div class="bv-section-head">
      <div>
        <h2 class="bv-section-title">Similar Books You Might Enjoy</h2>
        <p class="bv-section-sub">Selected based on shared themes, genres, and reader ratings.</p>
      </div>
    </div>
    <div class="bv-books-grid" id="detailsSimilarGrid"></div>
  `;

  document.getElementById('detailsFavBtn').onclick = async (e) => {
    const added = toggleLocalFav(b.book_id);
    e.currentTarget.textContent = added ? '♥ Saved in Favourites' : '♡ Add to Favourites';
    await API.logEvent(activeUid(), b.book_id, 'wishlist');
    showToast(added ? 'Saved to your favourites.' : 'Removed from favourites.');
  };

  const simGrid = document.getElementById('detailsSimilarGrid');
  similarBooks.forEach(item => simGrid.appendChild(buildBookCard(item, { showReason: false })));
}

function renderReviewsList(reviews) {
  if (!reviews || !reviews.length) {
    return '<p class="bv-section-sub">Be the first reader to write a review for this book.</p>';
  }
  return reviews.map(r => `
    <div class="bv-review-card">
      <div class="bv-review-head">
        <span>${escapeHtml(r.author_name)}</span>
        <span class="bv-rating-chip">★ ${Number(r.rating).toFixed(1)}</span>
      </div>
      <p style="font-size:0.88rem; color:var(--text-muted);">${escapeHtml(r.comment)}</p>
    </div>
  `).join('');
}

async function rateFromDetails(bookId, stars, btn) {
  document.querySelectorAll('.bv-details-actions .bv-star-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  await API.submitRating(activeUid(), bookId, stars);
  showToast(`Saved ${stars}★ rating and updated your recommendations.`);
}

async function submitDetailReview(e, bookId) {
  e.preventDefault();
  const rating = Number(document.getElementById('reviewRatingSelect').value);
  const comment = document.getElementById('reviewCommentInput').value.trim();
  if (!comment) return;
  const authorName = STATE.currentUser ? STATE.currentUser.display_name : 'BookVerse Reader';
  await API.submitReview(activeUid(), bookId, authorName, rating, comment);
  showToast('Review published! Your reading recommendations have been updated.');
  openBookDetails(bookId);
}

// =========================================================================
// 9. AUTHENTICATED USER DASHBOARD & ACCOUNT FLOWS
// =========================================================================
async function loadDashboard() {
  if (!STATE.currentUser) return;
  const u = STATE.currentUser;
  document.getElementById('dashWelcomeHeading').textContent = `Welcome back, ${u.display_name}!`;

  const [hist, recData] = await Promise.all([
    API.getUserHistory(u.user_id),
    API.getRecommendations(u.user_id, 'best', 4)
  ]);

  // Preferred genres extracted cleanly from rated + favourited books
  const genreCounts = {};
  [...(hist.ratings || []), ...(hist.favorites || [])].forEach(b => {
    const g = extractPrimaryGenre(b.top_tags);
    genreCounts[g] = (genreCounts[g] || 0) + 1;
  });
  const topGenres = Object.entries(genreCounts).sort((a, b) => b[1] - a[1]).slice(0, 4).map(x => x[0]);
  document.getElementById('dashPreferredGenres').innerHTML = (topGenres.length ? topGenres : ['Fiction', 'Fantasy'])
    .map(g => `<span class="bv-pill active">${escapeHtml(g)}</span>`).join('');

  const recGrid = document.getElementById('dashRecommendedGrid');
  recGrid.innerHTML = '';
  recData.recommendations.forEach(b => recGrid.appendChild(buildBookCard(b, { showReason: true, recMode: 'best' })));

  // Favourite books
  const favBox = document.getElementById('dashFavouritesList');
  await loadStaticJson('catalog');
  const localFavs = Array.from(getFavouriteIds()).map(id => CACHE.catalogMap?.get(id)).filter(Boolean);
  const combinedFavs = [...localFavs, ...(hist.favorites || [])]
    .filter((v, idx, arr) => v && arr.findIndex(x => x.book_id === v.book_id) === idx);
  favBox.innerHTML = combinedFavs.length ? combinedFavs.slice(0, 6).map(b => `
    <div class="bv-mini-row" onclick="openBookDetails(${b.book_id})">
      <img src="${getBookCoverUrl(b)}" alt="${escapeHtml(b.title)}" />
      <div style="flex:1;"><strong style="font-size:0.88rem;">${escapeHtml(b.title)}</strong><div style="font-size:0.78rem; color:var(--text-muted);">${escapeHtml(b.authors || '')}</div></div>
      <span class="bv-rating-chip">♥</span>
    </div>
  `).join('') : '<p class="bv-section-sub">Click the heart icon on any book to save it here.</p>';

  // Recently Viewed
  const recBox = document.getElementById('dashRecentList');
  const localRecent = lsGet(`bv_recent_${u.user_id}`, []).map(id => CACHE.catalogMap?.get(id)).filter(Boolean);
  const combinedRecent = [...localRecent, ...(hist.recently_viewed || [])]
    .filter((v, idx, arr) => v && arr.findIndex(x => x.book_id === v.book_id) === idx);
  recBox.innerHTML = combinedRecent.length ? combinedRecent.slice(0, 6).map(b => `
    <div class="bv-mini-row" onclick="openBookDetails(${b.book_id})">
      <img src="${getBookCoverUrl(b)}" alt="${escapeHtml(b.title)}" />
      <div style="flex:1;"><strong style="font-size:0.88rem;">${escapeHtml(b.title)}</strong><div style="font-size:0.78rem; color:var(--text-muted);">${escapeHtml(b.authors || '')}</div></div>
      <span class="bv-genre-badge">${escapeHtml(extractPrimaryGenre(b.top_tags))}</span>
    </div>
  `).join('') : '<p class="bv-section-sub">Books you inspect will appear here.</p>';

  // Reading Activity
  const actBox = document.getElementById('dashActivityList');
  actBox.innerHTML = (hist.ratings || []).length ? hist.ratings.slice(0, 6).map(r => `
    <div class="bv-mini-row" onclick="openBookDetails(${r.book_id})">
      <img src="${getBookCoverUrl(r)}" alt="${escapeHtml(r.title)}" />
      <div style="flex:1;"><strong style="font-size:0.88rem;">${escapeHtml(r.title)}</strong><div style="font-size:0.78rem; color:var(--text-muted);">Rated by you</div></div>
      <span class="bv-rating-chip">★ ${r.rating}</span>
    </div>
  `).join('') : '<p class="bv-section-sub">Rate books to record your reading journey.</p>';

  // Search History
  const shBox = document.getElementById('dashSearchHistory');
  const searches = lsGet(`bv_searches_${u.user_id}`, []);
  shBox.innerHTML = searches.length ? searches.map(q => `
    <div class="bv-search-chip-row" onclick="replaySearch('${escapeHtml(q)}')">
      <span>🔍 ${escapeHtml(q)}</span>
      <span style="color:var(--accent); font-weight:700; font-size:0.8rem;">Search →</span>
    </div>
  `).join('') : '<p class="bv-section-sub">Your recent book searches will appear here.</p>';
}

function replaySearch(q) {
  document.getElementById('exploreSearchInput').value = q;
  navigate('explore');
}

// Auth Modal Handlers
function updateAuthHeader() {
  const loggedIn = Boolean(STATE.currentUser);
  document.getElementById('guestNavBtns').style.display = loggedIn ? 'none' : 'flex';
  document.getElementById('userNavBtns').style.display = loggedIn ? 'flex' : 'none';
  document.getElementById('navDashboardBtn').style.display = loggedIn ? 'inline-block' : 'none';
  document.getElementById('mobileDashboardLink').style.display = loggedIn ? 'block' : 'none';

  const mobileAuthRow = document.getElementById('mobileAuthRow');
  if (loggedIn) {
    const label = STATE.currentUser.display_name || STATE.currentUser.username;
    document.getElementById('navUserName').textContent = label.split(' ')[0];
    document.getElementById('navUserInitial').textContent = label.charAt(0).toUpperCase();
    document.getElementById('homeStripAuthBtn').style.display = 'none';
    mobileAuthRow.innerHTML = `<button class="bv-btn-primary full" onclick="navigate('dashboard'); toggleMobileMenu()">My Dashboard</button><button class="bv-btn-ghost full" onclick="signOut(); toggleMobileMenu()">Logout</button>`;
  } else {
    document.getElementById('homeStripAuthBtn').style.display = 'inline-block';
    mobileAuthRow.innerHTML = `<button class="bv-btn-ghost full" onclick="openAuthModal('login'); toggleMobileMenu()">Login</button><button class="bv-btn-primary full" onclick="openAuthModal('register'); toggleMobileMenu()">Get Started</button>`;
  }
}

function openAuthModal(tab = 'login') {
  switchAuthMode(tab);
  document.getElementById('authModal').classList.add('open');
}
function closeAuthModal() {
  document.getElementById('authModal').classList.remove('open');
}
function switchAuthMode(tab) {
  ['login', 'register', 'demo'].forEach(t => {
    document.getElementById(`${t}Form`).style.display = t === tab ? 'block' : 'none';
    document.getElementById(`authTab${t.charAt(0).toUpperCase() + t.slice(1)}`).classList.toggle('active', t === tab);
  });
}

document.querySelectorAll('#modalStarterChips .bv-pill').forEach(btn => {
  btn.addEventListener('click', () => btn.classList.toggle('active'));
});

async function submitLogin(e) {
  e.preventDefault();
  try {
    const user = await API.login({
      identifier: document.getElementById('loginIdentifier').value,
      password: document.getElementById('loginPassword').value
    });
    STATE.currentUser = user;
    lsSet('bv_session', user);
    updateAuthHeader();
    closeAuthModal();
    showToast(`Welcome back, ${user.display_name}!`);
    navigate('dashboard');
  } catch (err) {
    showToast(err.message);
  }
}

async function submitRegister(e) {
  e.preventDefault();
  const starters = Array.from(document.querySelectorAll('#modalStarterChips .bv-pill.active')).map(b => Number(b.dataset.bid));
  try {
    const user = await API.register({
      display_name: document.getElementById('regDisplayName').value,
      username: document.getElementById('regUsername').value,
      email: document.getElementById('regEmail').value,
      password: document.getElementById('regPassword').value,
      onboarding_books: starters
    });
    STATE.currentUser = user;
    lsSet('bv_session', user);
    updateAuthHeader();
    closeAuthModal();
    showToast(`Account created! Welcome to BookVerse, ${user.display_name}.`);
    navigate('dashboard');
  } catch (err) {
    showToast(err.message);
  }
}

async function loginAsSampleReader(readerId) {
  const user = await API.login({ reader_id: readerId });
  STATE.currentUser = user;
  lsSet('bv_session', user);
  updateAuthHeader();
  closeAuthModal();
  showToast(`Loaded ${user.display_name}'s reading profile.`);
  navigate('dashboard');
}

function signOut() {
  STATE.currentUser = null;
  localStorage.removeItem('bv_session');
  updateAuthHeader();
  showToast('You have signed out.');
  if (STATE.currentView === 'dashboard') navigate('home');
  else loadHomeRecommendations();
}

// =========================================================================
// 10. TECHNICAL MODEL INSIGHTS (SEPARATE SECTION)
// =========================================================================
function syncInsightWeights() {
  STATE.weights.alpha = parseFloat(document.getElementById('insAlpha').value);
  STATE.weights.beta = parseFloat(document.getElementById('insBeta').value);
  STATE.weights.gamma = parseFloat(document.getElementById('insGamma').value);
  document.getElementById('insAlphaVal').textContent = STATE.weights.alpha.toFixed(2);
  document.getElementById('insBetaVal').textContent = STATE.weights.beta.toFixed(2);
  document.getElementById('insGammaVal').textContent = STATE.weights.gamma.toFixed(2);
  loadHomeRecommendations();
}

async function loadInsightsPage() {
  document.getElementById('insEngineStatus').innerHTML =
    `<p class="bv-section-sub" style="margin-top:12px;">Active Runtime: <strong>${STATE.mode === 'api' ? 'FastAPI Python ML Backend (SQLite + SVD + TF-IDF)' : 'Static Edge ML Engine (In-Browser TF-IDF + Precomputed SVD)'}</strong></p>`;
  const data = await API.getMetrics();
  const tbody = document.querySelector('#insightsMetricsTable tbody');
  const fmt = v => (v === null || v === undefined) ? '—' : Number(v).toFixed(4);
  tbody.innerHTML = data.results.map(r => `
    <tr class="${r.Model.includes('Hybrid') ? 'is-hybrid' : ''}">
      <td>${escapeHtml(r.Model)}</td>
      <td>${fmt(r['P@10'])}</td>
      <td>${fmt(r['R@10'])}</td>
      <td>${fmt(r['NDCG@10'])}</td>
      <td>${fmt(r['MAP@10'])}</td>
      <td>${fmt(r['NDCG@20'])}</td>
    </tr>
  `).join('');
}

// =========================================================================
// 11. SCROLL REVEAL & BOOTSTRAP
// =========================================================================
function initScrollReveal() {
  const observer = new IntersectionObserver((entries) => {
    entries.forEach(entry => {
      if (entry.isIntersecting) {
        entry.target.classList.add('in-view');
        observer.unobserve(entry.target);
      }
    });
  }, { threshold: 0.08 });
  document.querySelectorAll('.reveal').forEach(el => observer.observe(el));
}

function showToast(msg) {
  const stack = document.getElementById('toastStack');
  const t = document.createElement('div');
  t.className = 'bv-toast';
  t.textContent = msg;
  stack.appendChild(t);
  setTimeout(() => t.remove(), 3400);
}

window.addEventListener('DOMContentLoaded', async () => {
  const savedTheme = localStorage.getItem('bv_theme') || 'light';
  document.documentElement.setAttribute('data-theme', savedTheme);
  document.getElementById('themeIcon').textContent = savedTheme === 'dark' ? '☀️' : '🌙';

  const savedSession = lsGet('bv_session', null);
  if (savedSession && savedSession.user_id) STATE.currentUser = savedSession;
  updateAuthHeader();
  initScrollReveal();

  await API.init();
  await Promise.all([loadHomeFeatured(), loadHomeRecommendations()]);
});
