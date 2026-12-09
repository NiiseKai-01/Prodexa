const API_BASE = new URLSearchParams(location.search).get('api')
  || localStorage.getItem('prodexaApiBase')
  || 'http://localhost:8000';
const API = `${API_BASE.replace(/\/$/, '')}/api/v1`;

const state = {
  items: [],
  demo: {},
  demoProducts: [],
  categoryNames: {},
  categoryFilter: 'all',
  bag: 0,
};

const $ = (id) => document.getElementById(id);
document.getElementById('api-base-label').textContent = API_BASE;

function escapeHtml(value) {
  return String(value ?? '').replace(/[&<>"']/g, (ch) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
  })[ch]);
}

function humanize(value) {
  return String(value ?? '')
    .replace(/[_-]+/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

function toast(message, kind = 'info') {
  const el = document.createElement('div');
  el.className = `toast ${kind}`;
  el.textContent = message;
  $('toast-region').appendChild(el);
  setTimeout(() => el.remove(), 4000);
}

async function apiRequest(path, options = {}) {
  let response;
  try {
    response = await fetch(`${API}${path}`, options);
  } catch (err) {
    throw new Error(`Cannot reach the Prodexa API at ${API_BASE}. Is the backend running?`);
  }
  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try {
      const body = await response.json();
      message = body.detail || body.error || message;
      if (typeof message !== 'string') message = JSON.stringify(message);
    } catch (_) { /* keep generic */ }
    throw new Error(message);
  }
  if (response.status === 204) return null;
  return response.json();
}

function imageUrl(path) {
  if (!path) return '';
  if (/^https?:\/\//.test(path)) return path;
  const base = API_BASE.replace(/\/$/, '');
  if (path.startsWith('/')) return `${base}${path}`;
  return `${base}/images/${path}`;
}

const mediaFallback = `<svg viewBox="0 0 24 24" fill="none"><rect x="3" y="4" width="18" height="16" rx="2" stroke="currentColor" stroke-width="1.5"/><path d="m3 16 5-5 4 4 3-3 6 6" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>`;

document.addEventListener('error', (event) => {
  if (event.target instanceof HTMLImageElement && event.target.dataset.fallback) {
    event.target.outerHTML = `<div class="media-fallback">${mediaFallback}</div>`;
  }
}, true);

function primaryImage(product) {
  const images = product.images || [];
  return images.find((img) => img.is_primary) || images[0] || null;
}

function demoMetaFor(product) {
  return state.demo[product.sku] || {};
}

function categoryLabel(slug) {
  return state.categoryNames[slug] || humanize(slug);
}

function mediaHtml(product) {
  const image = primaryImage(product);
  const url = image ? imageUrl(image.image_path) : '';
  return url
    ? `<img src="${escapeHtml(url)}" alt="${escapeHtml(product.name)}" loading="lazy" data-fallback="true" />`
    : `<div class="media-fallback">${mediaFallback}</div>`;
}

function priceHtml(product) {
  const demo = demoMetaFor(product);
  if (demo.price == null) return '';
  return `<span class="price">₹${Number(demo.price).toLocaleString('en-IN')} <small>/ piece</small></span>`;
}

function tagsHtml(product) {
  const tags = [];
  tags.push(`<span class="tag">${escapeHtml(categoryLabel(product.category))}</span>`);
  if (product.subcategory) tags.push(`<span class="tag">${escapeHtml(humanize(product.subcategory))}</span>`);
  if (product.brand) tags.push(`<span class="tag">${escapeHtml(product.brand)}</span>`);
  Object.entries(product.attributes || {}).forEach(([key, value]) => {
    if (value === null || value === undefined || value === '') return;
    const display = Array.isArray(value) ? value.join(', ') : String(value);
    tags.push(`<span class="tag" title="${escapeHtml(humanize(key))}">${escapeHtml(display)}</span>`);
  });
  return tags.join('');
}

function productHtml(product, match) {
  const score = match != null ? Math.max(0, Math.min(100, match * 100)) : null;
  const sku = escapeHtml(product.sku);
  return `
    <article class="product">
      <div class="product-media">${mediaHtml(product)}</div>
      <div class="product-body">
        <span class="product-sku">${sku}</span>
        <span class="product-name">${escapeHtml(product.name)}</span>
        <div class="tags">${tagsHtml(product)}</div>
        <div class="product-bottom">${priceHtml(product)}</div>
      </div>
      ${score !== null ? `
        <div class="match-strip">
          <span class="match-label">Match</span>
          <span class="match-value">${score.toFixed(1)}%</span>
        </div>
        <div class="score-track"><div class="score-fill" style="width:${score.toFixed(1)}%"></div></div>
      ` : ''}
      <div class="product-actions">
        <button class="btn ghost small" type="button" onclick="findSimilar('${sku}')">Find similar</button>
        <button class="btn primary small" type="button" onclick="addToBag('${escapeHtml(product.name).replace(/'/g, "\\'")}')">Demo bag</button>
      </div>
    </article>
  `;
}

async function checkHealth() {
  const chip = $('health-chip');
  try {
    const h = await apiRequest('/health');
    const ok = h.status === 'ok' && h.database_connected;
    chip.className = `health-chip ${ok ? 'ok' : 'bad'}`;
    $('health-text').textContent = ok ? 'API online' : `API ${h.status}`;
  } catch (err) {
    chip.className = 'health-chip bad';
    $('health-text').textContent = 'API offline';
    chip.title = err.message;
  }
}

async function loadManifest() {
  try {
    const data = await fetch('products.json').then((r) => r.json());
    const products = Array.isArray(data) ? data : (data.products || []);
    state.demoProducts = products;
    state.demo = Object.fromEntries(products.map((p) => [p.sku, p]));

    const crops = products.flatMap((p) => (p.crops || []).map((crop) => ({
      filename: crop.split('/').pop(),
      label: `${p.name} — ${crop.split('_').pop().replace('.jpg', '')}`,
      productName: p.name,
    })));
    $('sample-select').innerHTML = crops.map((crop) =>
      `<option value="${escapeHtml(crop.filename)}">${escapeHtml(crop.label)}</option>`
    ).join('');

    $('sample-thumbs').innerHTML = products.slice(0, 10).map((p) => {
      const cropPath = (p.crops && (p.crops[1] || p.crops[0])) || '';
      const crop = cropPath.split('/').pop();
      if (!crop) return '';
      return `<img src="samples/${escapeHtml(crop)}" alt="Sample crop for ${escapeHtml(p.name)}" title="${escapeHtml(p.name)}" data-crop="${escapeHtml(crop)}" />`;
    }).join('');
  } catch (err) {
    toast('Could not load the demo sample manifest.', 'error');
  }
}

async function loadCategories() {
  try {
    const data = await apiRequest('/categories');
    const items = data.items || [];
    state.categoryNames = Object.fromEntries(items.map((c) => [c.slug, c.name]));
    const options = ['<option value="">All categories</option>'].concat(
      items.filter((c) => c.is_active).map((c) =>
        `<option value="${escapeHtml(c.slug)}">${escapeHtml(c.name)}</option>`
      )
    );
    $('search-category').innerHTML = options.join('');
  } catch (err) {
    // Category metadata is optional; the catalogue still works without it.
    const slugs = [...new Set(state.items.map((item) => item.category))];
    $('search-category').innerHTML = ['<option value="">All categories</option>']
      .concat(slugs.map((slug) => `<option value="${escapeHtml(slug)}">${escapeHtml(humanize(slug))}</option>`))
      .join('');
  }
}

function renderCategoryFilters() {
  const categories = [...new Set(state.items.map((item) => item.category))];
  const options = [['all', 'All categories']].concat(
    categories.map((slug) => [slug, categoryLabel(slug)])
  );
  $('category-filters').innerHTML = options.map(([value, label]) =>
    `<button class="chip ${value === state.categoryFilter ? 'active' : ''}" type="button" data-category="${escapeHtml(value)}" onclick="setCategory('${escapeHtml(value).replace(/'/g, "\\'")}')">${escapeHtml(label)}</button>`
  ).join('');
}

async function loadCatalogue() {
  const grid = $('product-grid');
  grid.innerHTML = '<p class="muted">Loading catalogue...</p>';
  try {
    const data = await apiRequest('/products?page=1&page_size=100');
    state.items = data.items || [];
    renderCategoryFilters();
    renderShop();
  } catch (err) {
    grid.innerHTML = '';
    $('shop-empty').hidden = false;
    toast(err.message, 'error');
  }
}

function renderShop() {
  const grid = $('product-grid');
  const items = state.categoryFilter === 'all'
    ? state.items
    : state.items.filter((item) => item.category === state.categoryFilter);
  $('product-count').textContent = items.length;
  $('shop-subtitle').textContent = `${state.items.length} product(s) in the catalogue`;
  if (!items.length) {
    grid.innerHTML = '';
    $('shop-empty').hidden = false;
    return;
  }
  $('shop-empty').hidden = true;
  grid.innerHTML = items.map((item) => productHtml(item)).join('');
}

function setCategory(category) {
  state.categoryFilter = category;
  renderCategoryFilters();
  renderShop();
}

function addToBag(name) {
  state.bag += 1;
  $('bag-count').textContent = state.bag;
  toast(`Added "${name}" to the demo bag. This demo has no checkout backend.`, 'success');
}
window.addToBag = addToBag;
window.setCategory = setCategory;

function switchView(name) {
  document.querySelectorAll('.tab').forEach((tab) => {
    const active = tab.dataset.view === name;
    tab.classList.toggle('active', active);
    tab.setAttribute('aria-selected', String(active));
  });
  document.querySelectorAll('.view').forEach((view) => {
    const active = view.id === `view-${name}`;
    view.classList.toggle('active', active);
    view.hidden = !active;
  });
}
$('hero-upload').addEventListener('click', () => switchView('find'));
document.querySelectorAll('.tab').forEach((tab) => tab.addEventListener('click', () => switchView(tab.dataset.view)));
$('bag-btn').addEventListener('click', () => toast(
  state.bag ? `${state.bag} item(s) in the demo bag. No checkout backend is connected.` : 'Your demo bag is empty.',
));
$('refresh-btn').addEventListener('click', () => { loadCatalogue(); checkHealth(); });

let queryFile = null;
function setQueryFile(file) {
  if (!file) return;
  queryFile = file;
  const preview = $('query-preview');
  const reader = new FileReader();
  reader.onload = () => {
    preview.src = reader.result;
    preview.hidden = false;
    $('query-drop').classList.add('has-image');
  };
  reader.readAsDataURL(file);
  $('query-hint').textContent = `Ready: ${file.name}`;
}

const drop = $('query-drop');
const input = $('query-image');
input.addEventListener('change', () => setQueryFile(input.files[0]));
['dragenter', 'dragover'].forEach((evt) => drop.addEventListener(evt, (e) => { e.preventDefault(); drop.classList.add('dragover'); }));
['dragleave', 'drop'].forEach((evt) => drop.addEventListener(evt, (e) => { e.preventDefault(); drop.classList.remove('dragover'); }));
drop.addEventListener('drop', (e) => {
  const file = e.dataTransfer?.files?.[0];
  if (file) { input.files = e.dataTransfer.files; setQueryFile(file); }
});

async function trySample(filename, autoSearch = true) {
  try {
    const response = await fetch(`samples/${filename}`);
    if (!response.ok) throw new Error('Sample crop not found.');
    const blob = await response.blob();
    setQueryFile(new File([blob], filename, { type: blob.type || 'image/jpeg' }));
    if (autoSearch) await runSearch();
  } catch (err) {
    toast(err.message, 'error');
  }
}

$('use-sample').addEventListener('click', () => trySample($('sample-select').value));
$('sample-thumbs').addEventListener('click', (event) => {
  const crop = event.target.dataset.crop;
  if (crop) trySample(crop);
});

$('top-k').addEventListener('input', (e) => { $('top-k-value').textContent = e.target.value; });
$('threshold').addEventListener('input', (e) => { $('threshold-value').textContent = Number(e.target.value).toFixed(2); });

async function runSearch() {
  if (!queryFile) { toast('Please choose an image or a sample crop first.', 'error'); return; }
  const button = $('search-btn');
  button.disabled = true;
  button.textContent = 'Finding matches...';
  $('match-empty').hidden = true;
  $('match-grid').innerHTML = '<p class="muted">Searching the catalogue...</p>';
  try {
    const params = new URLSearchParams({
      top_k: $('top-k').value,
      similarity_threshold: $('threshold').value,
    });
    const category = $('search-category').value;
    if (category) params.append('category', category);
    const body = new FormData();
    body.append('image', queryFile);
    const result = await apiRequest(`/recognition/search?${params}`, { method: 'POST', body });
    renderMatches(result);
  } catch (err) {
    $('match-grid').innerHTML = '';
    $('match-empty').hidden = false;
    toast(err.message, 'error');
  } finally {
    button.disabled = false;
    button.textContent = 'Recommend products';
  }
}
$('search-btn').addEventListener('click', runSearch);

function renderMatches(result) {
  const grid = $('match-grid');
  const empty = $('match-empty');
  const matches = result.matches || [];
  $('match-count').textContent = matches.length;
  $('match-subtitle').textContent = matches.length
    ? `${result.total_matches_found} product(s) above ${Number(result.similarity_threshold).toFixed(2)} similarity`
    : `No products above ${Number(result.similarity_threshold).toFixed(2)} similarity`;
  if (!matches.length) {
    grid.innerHTML = '';
    empty.hidden = false;
    empty.querySelector('h3').textContent = 'No close matches found';
    empty.querySelector('p').textContent = 'Try lowering the minimum match or use a clearer crop of the product.';
    return;
  }
  empty.hidden = true;
  grid.innerHTML = matches.map((m) => productHtml(m.product, m.similarity_score)).join('');
}

async function findSimilar(sku) {
  const product = state.items.find((item) => item.sku === sku);
  if (!product) return;
  const image = primaryImage(product);
  if (!image) { toast('This product has no image to use as a query.', 'error'); return; }
  switchView('find');
  try {
    const response = await fetch(imageUrl(image.image_path));
    const blob = await response.blob();
    setQueryFile(new File([blob], `${sku}.jpg`, { type: blob.type || 'image/jpeg' }));
    await runSearch();
  } catch (err) {
    toast(err.message, 'error');
  }
}
window.findSimilar = findSimilar;

loadManifest();
loadCatalogue().then(loadCategories);
checkHealth();
setInterval(checkHealth, 20000);
