const $ = s => document.querySelector(s);
const state = { genre: "", q: "", seed: null, method: "metadata", k: 10, trail: [], methods: [] };

const NOTES = {
  metadata: "Compares track text — genre, artist, album and title — using TF-IDF vectors and cosine similarity.",
  embedding: "Uses embeddings for genre, artist and album learned by the neural model that predicts popularity, plus duration and explicit flag.",
  blend: "Averages the metadata and neural-embedding similarity scores for a more balanced result.",
  popular: "Baseline: the most popular tracks in the catalogue, regardless of the seed.",
};

async function api(path) {
  const r = await fetch(path);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error || r.statusText);
  return r.json();
}
const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const mmss = s => `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
const debounce = (f, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => f(...a), ms); }; };

function hash(str) { let h = 2166136261; for (const c of str) { h ^= c.charCodeAt(0); h = Math.imul(h, 16777619); } return h >>> 0; }
function artStyle(t) {
  const h = hash(t.genre), h2 = hash(t.album + t.artists);
  const a = h % 360, b = (a + 40 + (h2 % 90)) % 360, ang = h2 % 360;
  return `background:linear-gradient(${ang}deg,hsl(${a} 72% 52%),hsl(${b} 70% 38%))`;
}
const art = (t, label = true) => `<div class="art" style="${artStyle(t)}">${label ? `<b>${esc(t.genre)}</b>` : ""}</div>`;

/* ---------- discover ---------- */
function card(t) {
  return `<button class="card" data-id="${t.id}">${art(t)}<h3>${esc(t.name)}</h3><p>${esc(t.artists)}</p></button>`;
}
async function loadGrid(random = false) {
  const grid = $("#grid");
  let data;
  if (random) data = await api("/api/random?n=24");
  else data = await api(`/api/search?q=${encodeURIComponent(state.q)}&genre=${encodeURIComponent(state.genre)}&limit=24`);
  grid.innerHTML = data.results.map(card).join("");
  $("#empty").hidden = data.results.length > 0;
  $("#shelfTitle").textContent = random ? "Shuffled picks"
    : state.q ? `${data.total} result${data.total === 1 ? "" : "s"} for “${state.q}”`
    : state.genre ? `Top in ${state.genre}` : "Popular right now";
}

function renderChips(genres) {
  const el = $("#chips");
  el.innerHTML = `<button class="chip" aria-pressed="true" data-g="">All</button>` +
    genres.map(g => `<button class="chip" aria-pressed="false" data-g="${esc(g.name)}">${esc(g.name)}</button>`).join("");
  el.onclick = e => {
    const b = e.target.closest(".chip"); if (!b) return;
    state.genre = b.dataset.g;
    el.querySelectorAll(".chip").forEach(c => c.setAttribute("aria-pressed", c === b));
    showDiscover(); loadGrid();
  };
}

/* ---------- detail ---------- */
function showDiscover() { $("#detail").hidden = true; $("#discover").hidden = false; state.seed = null; state.trail = []; }
function showDetail() { $("#discover").hidden = true; $("#detail").hidden = false; window.scrollTo({ top: 0 }); }

function renderTrail() {
  $("#trail").innerHTML = `<button class="home" data-i="-1">← Discover</button>` +
    state.trail.map((t, i) => `<span>/</span><button data-i="${i}" title="${esc(t.name)}">${esc(t.name)}</button>`).join("");
}
$("#trail").onclick = e => {
  const b = e.target.closest("button"); if (!b) return;
  const i = +b.dataset.i;
  if (i < 0) { showDiscover(); return; }
  const t = state.trail[i]; state.trail = state.trail.slice(0, i); pick(t.id);
};

async function pick(id) {
  showDetail();
  $("#recs").innerHTML = Array(state.k > 6 ? 6 : state.k).fill('<li class="skeleton"></li>').join("");
  try {
    const data = await api(`/api/recommend?id=${id}&method=${state.method}&k=${state.k}`);
    if (!state.seed || state.seed.id !== data.seed.id) state.trail.push(data.seed);
    state.seed = data.seed;
    renderSeed(data.seed); renderTrail(); renderRecs(data);
  } catch (err) { $("#recs").innerHTML = `<li class="empty">${esc(err.message)}</li>`; }
}

function renderSeed(t) {
  $("#seed").innerHTML = `${art(t, false)}<div>
    <div class="label">Because you picked</div><h2>${esc(t.name)}</h2>
    <div class="sub">${esc(t.artists)} · ${esc(t.album)}</div>
    <div class="meta"><span class="tag">${esc(t.genre)}</span><span class="tag">${mmss(t.duration)}</span>
    <span class="tag">Popularity ${t.popularity}/100</span>${t.explicit ? '<span class="tag ex">E</span>' : ""}</div></div>`;
}

function renderRecs(data) {
  $("#note").textContent = NOTES[data.method];
  $("#recs").innerHTML = data.results.map((t, i) => {
    const pct = Math.max(0, Math.min(1, t.score)) * 100;
    const label = data.method === "popular" ? "Popularity" : "Match";
    const why = (t.why || []).map(w => `<i>${w}</i>`).join("");
    return `<li><button class="rec" data-id="${t.id}">
      <span class="n">${i + 1}</span>${art(t, false)}
      <div class="t"><strong>${esc(t.name)}</strong><span>${esc(t.artists)} · ${esc(t.genre)}</span>${why ? `<div class="why">${why}</div>` : ""}</div>
      <div class="score">${label} <b>${pct.toFixed(0)}%</b><div class="bar"><span style="width:${pct}%"></span></div></div>
    </button></li>`;
  }).join("");
}

function renderMethods() {
  const el = $("#methods");
  el.innerHTML = state.methods.map(m => `<button role="tab" data-m="${m.id}" aria-selected="${m.id === state.method}">${esc(m.label)}</button>`).join("");
  el.onclick = e => {
    const b = e.target.closest("button"); if (!b) return;
    state.method = b.dataset.m; renderMethods(); if (state.seed) pick(state.seed.id);
  };
}

/* ---------- wiring ---------- */
document.addEventListener("click", e => {
  const b = e.target.closest(".card, .rec"); if (b) pick(b.dataset.id);
});
$("#k").oninput = e => { state.k = +e.target.value; $("#kv").textContent = state.k; };
$("#k").onchange = () => state.seed && pick(state.seed.id);
$("#shuffle").onclick = () => loadGrid(true);
$("#q").oninput = debounce(e => { state.q = e.target.value.trim(); showDiscover(); loadGrid(); }, 200);

(async function init() {
  try {
    const m = await api("/api/meta");
    state.methods = m.methods;
    $("#stats").textContent = `${m.tracks.toLocaleString()} tracks · ${m.artists.toLocaleString()} artists · ${m.genres.length} genres`;
    renderChips(m.genres); renderMethods(); await loadGrid();
  } catch (err) {
    $("#grid").innerHTML = `<p class="empty">Could not reach the API: ${esc(err.message)}</p>`;
  }
})();
