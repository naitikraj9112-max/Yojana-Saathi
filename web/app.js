const state = {
  schemes: [],
  activeCategory: "all",
  searchQuery: "",
};

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text ?? "";
  return div.innerHTML;
}

async function initPage() {
  await Promise.all([loadHealthAndBot(), loadSchemes()]);
  wireEvents();
}

async function fetchJsonIfOk(url) {
  try {
    const res = await fetch(url);
    if (!res.ok) return null;
    const ctype = res.headers.get("content-type") || "";
    if (!ctype.includes("application/json")) return null;
    return await res.json();
  } catch {
    return null;
  }
}

async function loadHealthAndBot() {
  const pill = document.getElementById("server-status-pill");
  const [health, bot] = await Promise.all([
    fetchJsonIfOk("health"),
    fetchJsonIfOk("api/bot-info"),
  ]);

  if (health) {
    const botLive = health.telegram_bot_running ? " · Bot Polling Live" : "";
    pill.textContent = `${health.schemes_count} Schemes · ${
      health.sarvam_enabled ? "Sarvam AI Live" : "Rule Engine Ready"
    }${botLive}`;
  } else {
    pill.textContent = "20 Schemes · Telegram Bot Live";
  }

  if (bot) {
    applyBotInfo(bot);
  }
}

function applyBotInfo(bot) {
  const url = bot.url || "https://t.me/Yojana_Saathi_Helper_bot";
  const username = bot.username || "@Yojana_Saathi_Helper_bot";
  const name = bot.name || "Yojana Saathi";

  for (const id of [
    "nav-tg-link",
    "hero-tg-link",
    "tg-section-link",
    "tg-direct-anchor",
    "footer-tg-link",
  ]) {
    const el = document.getElementById(id);
    if (el) el.href = url;
  }

  const directAnchor = document.getElementById("tg-direct-anchor");
  if (directAnchor) directAnchor.textContent = url;

  const heroBtn = document.getElementById("hero-tg-link");
  if (heroBtn) heroBtn.textContent = `Try on Telegram (${username})`;

  const sectionBtn = document.getElementById("tg-section-link");
  if (sectionBtn) sectionBtn.textContent = `Open ${username} on Telegram ↗`;

  const footerLink = document.getElementById("footer-tg-link");
  if (footerLink) footerLink.textContent = `Telegram: ${username}`;

  const previewName = document.getElementById("preview-bot-name");
  if (previewName) previewName.textContent = name;
  const previewHandle = document.getElementById("preview-bot-handle");
  if (previewHandle) previewHandle.textContent = `${username} · Voice + Text`;

  const cardTitle = document.getElementById("tg-card-title");
  if (cardTitle) cardTitle.textContent = name;
  const tgHandle = document.getElementById("tg-handle");
  if (tgHandle) tgHandle.textContent = username;

  const shortDesc = document.getElementById("tg-short-desc");
  if (shortDesc && bot.short_description) shortDesc.textContent = bot.short_description;

  const cmdList = document.getElementById("bot-commands-list");
  if (cmdList && Array.isArray(bot.commands) && bot.commands.length) {
    cmdList.innerHTML = bot.commands
      .map((c) => `<li><code>${escapeHtml(c.command)}</code> — ${escapeHtml(c.description)}</li>`)
      .join("");
  }
}

async function loadSchemes() {
  const apiJson = await fetchJsonIfOk("api/schemes");
  if (apiJson && Array.isArray(apiJson.schemes)) {
    state.schemes = apiJson.schemes;
  } else {
    const staticJson = await fetchJsonIfOk("data/schemes.json");
    state.schemes = Array.isArray(staticJson) ? staticJson : [];
  }
  renderSchemes();
}

function renderSchemes() {
  const grid = document.getElementById("schemes-grid");
  const q = state.searchQuery.trim().toLowerCase();
  const filtered = state.schemes.filter((s) => {
    const catOk = state.activeCategory === "all" || s.category === state.activeCategory;
    if (!catOk) return false;
    if (!q) return true;
    const hay = [
      s.name,
      s.short_name,
      s.ministry,
      s.benefit_summary,
      s.eligibility_summary,
      ...(s.keywords || []),
    ]
      .join(" ")
      .toLowerCase();
    return hay.includes(q);
  });

  if (!filtered.length) {
    grid.innerHTML = '<p class="empty-note">No matching schemes found for that filter.</p>';
    return;
  }

  grid.innerHTML = filtered
    .map((s) => {
      const docs = (s.required_documents || [])
        .map((d) => `<li>${escapeHtml(d)}</li>`)
        .join("");
      const steps = (s.apply_steps || [])
        .map((st) => `<li>${escapeHtml(st)}</li>`)
        .join("");
      const stateTag =
        s.level === "state" && s.states?.length ? ` · ${escapeHtml(s.states[0])}` : "";
      return `
        <article class="scheme-card">
          <div class="scheme-top">
            <div>
              <h3>${escapeHtml(s.name)}</h3>
              <div class="scheme-ministry">${escapeHtml(s.ministry)}${stateTag}</div>
            </div>
            <span class="scheme-badge">${escapeHtml(s.category)}</span>
          </div>
          <p class="scheme-benefit">${escapeHtml(s.benefit_summary)}</p>
          <details class="scheme-details">
            <summary>Eligibility, Documents &amp; Apply Steps</summary>
            <div class="scheme-details-body">
              <p><strong>Eligibility:</strong> ${escapeHtml(s.eligibility_summary)}</p>
              <strong>Documents Required:</strong>
              <ul>${docs}</ul>
              <strong>How to Apply:</strong>
              <ol>${steps}</ol>
              <a href="${escapeHtml(s.official_url)}" target="_blank" rel="noopener noreferrer" class="btn btn-primary btn-sm">
                Official Portal ↗
              </a>
            </div>
          </details>
        </article>
      `;
    })
    .join("");
}

function wireEvents() {
  document.querySelectorAll("#category-filters .filter-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      document
        .querySelectorAll("#category-filters .filter-pill")
        .forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      state.activeCategory = btn.dataset.category || "all";
      renderSchemes();
    });
  });

  document.getElementById("scheme-search").addEventListener("input", (e) => {
    state.searchQuery = e.target.value || "";
    renderSchemes();
  });

  const copyBtn = document.getElementById("copy-handle-btn");
  copyBtn?.addEventListener("click", async () => {
    const handle = document.getElementById("tg-handle")?.textContent || "@Yojana_Saathi_Helper_bot";
    await navigator.clipboard.writeText(handle).catch(() => null);
    copyBtn.textContent = "Copied!";
    setTimeout(() => {
      copyBtn.textContent = "Copy";
    }, 1500);
  });
}

document.addEventListener("DOMContentLoaded", initPage);
