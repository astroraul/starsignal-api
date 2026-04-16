/* StarSignal — frontend JS */

// ── Stars background ─────────────────────────────────────────────────────────
(function generateStars() {
  const container = document.getElementById('stars');
  if (!container) return;
  for (let i = 0; i < 200; i++) {
    const s = document.createElement('span');
    s.style.cssText = `
      position:absolute;
      width:${Math.random() * 2 + 0.5}px;
      height:${Math.random() * 2 + 0.5}px;
      background:#fff;
      border-radius:50%;
      top:${Math.random() * 100}%;
      left:${Math.random() * 100}%;
      opacity:${Math.random() * 0.7 + 0.1};
      animation: twinkle ${Math.random() * 3 + 2}s ease-in-out infinite alternate;
    `;
    container.appendChild(s);
  }
  const style = document.createElement('style');
  style.textContent = '@keyframes twinkle { from{opacity:0.1} to{opacity:0.8} }';
  document.head.appendChild(style);
})();


// ── Modal helpers ─────────────────────────────────────────────────────────────
function openRegister() {
  document.getElementById('modal').classList.add('open');
  setTimeout(() => document.getElementById('email-input')?.focus(), 100);
}

function closeModal(e) {
  if (!e || e.target.id === 'modal' || e.target.classList.contains('modal-close')) {
    document.getElementById('modal').classList.remove('open');
  }
}

document.addEventListener('keydown', e => {
  if (e.key === 'Escape') closeModal({target: {id: 'modal'}});
});


// ── Registration ──────────────────────────────────────────────────────────────
async function register(e) {
  e.preventDefault();
  const email = document.getElementById('email-input').value.trim();
  const btn = document.getElementById('register-btn');
  const result = document.getElementById('api-key-result');

  btn.textContent = 'Creating key…';
  btn.disabled = true;

  try {
    const res = await fetch('/account/register', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email }),
    });
    const data = await res.json();

    if (!res.ok) {
      alert(data.detail || 'Registration failed');
      btn.textContent = 'Get API Key';
      btn.disabled = false;
      return;
    }

    // Store key locally so dashboard can read it
    localStorage.setItem('ss_api_key', data.api_key);
    localStorage.setItem('ss_email', email);

    document.getElementById('register-form').style.display = 'none';
    result.style.display = 'block';
    result.innerHTML = `
      <p style="color:#34d399;font-weight:600;margin-bottom:.5rem">&#10003; Your API key is ready!</p>
      <p style="color:#64748b;font-size:.85rem;margin-bottom:.5rem">Save this — it is shown only once:</p>
      <code>${data.api_key}</code>
      <button onclick="copyKey('${data.api_key}')" class="copy-btn" style="margin-top:.75rem;width:100%">Copy key</button>
      <a href="/dashboard" class="btn btn-primary btn-full" style="margin-top:.5rem;display:block;text-align:center">Go to Dashboard</a>
    `;
  } catch (err) {
    alert('Network error. Try again.');
    btn.textContent = 'Get API Key';
    btn.disabled = false;
  }
}

function copyKey(key) {
  navigator.clipboard.writeText(key).then(() => {
    const btns = document.querySelectorAll('.copy-btn');
    btns.forEach(b => b.textContent = '✓ Copied!');
    setTimeout(() => btns.forEach(b => b.textContent = 'Copy key'), 2000);
  });
}


// ── Stripe Checkout ───────────────────────────────────────────────────────────
const PRICE_IDS = {
  // Replace these with your actual Stripe price IDs after setup
  explorer:    window.STRIPE_PRICE_EXPLORER    || '',
  researcher:  window.STRIPE_PRICE_RESEARCHER  || '',
  observatory: window.STRIPE_PRICE_OBSERVATORY || '',
};

async function checkout(tier) {
  const apiKey = localStorage.getItem('ss_api_key');
  if (!apiKey) {
    openRegister();
    return;
  }

  const priceId = PRICE_IDS[tier];
  if (!priceId) {
    alert('Stripe not configured yet. Deploy the server and set STRIPE_PRICE_* env vars.');
    return;
  }

  try {
    const res = await fetch('/billing/checkout', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-API-Key': apiKey },
      body: JSON.stringify({ price_id: priceId }),
    });
    const data = await res.json();
    if (data.checkout_url) {
      window.location.href = data.checkout_url;
    } else {
      alert(data.detail || 'Checkout failed');
    }
  } catch (err) {
    alert('Network error during checkout.');
  }
}


// ── Dashboard logic ───────────────────────────────────────────────────────────
if (window.location.pathname === '/dashboard') {
  initDashboard();
}

async function initDashboard() {
  const apiKey = localStorage.getItem('ss_api_key');
  if (!apiKey) return;

  // Show API key
  const keyEl = document.getElementById('dash-api-key');
  if (keyEl) keyEl.textContent = apiKey;

  // Load usage
  try {
    const res = await fetch('/account/me', { headers: { 'X-API-Key': apiKey } });
    if (!res.ok) return;
    const d = await res.json();

    setEl('dash-email', d.email);
    setEl('dash-tier', d.tier);
    setEl('dash-used', d.usage_today);
    setEl('dash-limit', `/ ${d.limit_per_day}`);

    const pct = Math.min((d.usage_today / d.limit_per_day) * 100, 100);
    const bar = document.getElementById('dash-progress');
    if (bar) bar.style.width = pct + '%';

    // Tier badge
    const badge = document.getElementById('dash-tier-badge');
    if (badge) {
      badge.textContent = d.tier.charAt(0).toUpperCase() + d.tier.slice(1);
      badge.className = 'tier-badge tier-' + d.tier;
    }
  } catch (_) {}

  // Check for upgrade success in URL
  const params = new URLSearchParams(window.location.search);
  if (params.get('upgrade') === 'success') {
    showToast('Subscription active! Your tier will update shortly.');
  }
}

function setEl(id, val) {
  const el = document.getElementById(id);
  if (el) el.textContent = val;
}

function copyApiKey() {
  const key = localStorage.getItem('ss_api_key') || '';
  navigator.clipboard.writeText(key).then(() => showToast('API key copied!'));
}

function showToast(msg) {
  const t = document.createElement('div');
  t.textContent = msg;
  t.style.cssText = `
    position:fixed;bottom:2rem;right:2rem;z-index:999;
    background:#34d399;color:#000;padding:.75rem 1.25rem;
    border-radius:8px;font-weight:600;font-size:.9rem;
    animation:fadeIn .3s ease;
  `;
  document.body.appendChild(t);
  setTimeout(() => t.remove(), 3000);
}
