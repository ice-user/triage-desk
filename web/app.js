// Triage Desk frontend. Plain JS, no dependencies. All model work happens on the server (/api/*).
// User and ticket text is always inserted with textContent (via the el() helper), never innerHTML.
"use strict";
(() => {
  // ---------------------------------------------------------------- helpers
  const $ = (id) => document.getElementById(id);

  /** Build a DOM element. Children may be strings (inserted as text), nodes, arrays, or null. */
  function el(tag, attrs, ...kids) {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v == null || v === false) continue;
      if (k === "class") n.className = v;
      else if (k === "text") n.textContent = v;
      else if (k === "style") n.setAttribute("style", v);
      else if (k.startsWith("on") && typeof v === "function") n.addEventListener(k.slice(2), v);
      else if (k in n && typeof v !== "string") n[k] = v;
      else n.setAttribute(k, v === true ? "" : v);
    }
    append(n, kids);
    return n;
  }
  function append(n, kids) {
    for (const k of kids.flat(Infinity)) {
      if (k == null || k === false) continue;
      n.append(k instanceof Node ? k : document.createTextNode(String(k)));
    }
    return n;
  }
  const svg = (markup) => {
    // Static, trusted icon markup only (never user data).
    const t = document.createElement("template");
    t.innerHTML = markup.trim();
    return t.content.firstChild;
  };
  const ICON = {
    back: '<svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><path d="M15 18l-6-6 6-6" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    spark: '<svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><path d="M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8z" fill="currentColor"/><path d="M19 15l.7 2 2 .7-2 .7-.7 2-.7-2-2-.7 2-.7z" fill="currentColor"/></svg>',
    check: '<svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><path d="M5 12.5l4.5 4.5L19 7.5" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    copy: '<svg viewBox="0 0 24 24" width="15" height="15" aria-hidden="true"><rect x="9" y="9" width="11" height="11" rx="2" fill="none" stroke="currentColor" stroke-width="2"/><path d="M5 15V5a1 1 0 0 1 1-1h10" fill="none" stroke="currentColor" stroke-width="2"/></svg>',
    reopen: '<svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><path d="M4 12a8 8 0 1 0 2.34-5.66M4 4v5h5" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    inbox: '<svg viewBox="0 0 32 32" width="30" height="30" aria-hidden="true"><path d="M4 18l4-11h16l4 11v7a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2z" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"/><path d="M4 18h7l2 3h6l2-3h7" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"/></svg>',
    done: '<svg viewBox="0 0 32 32" width="30" height="30" aria-hidden="true"><circle cx="16" cy="16" r="12" fill="none" stroke="currentColor" stroke-width="2"/><path d="M10.5 16.5l4 4 7-8" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    warn: '<svg viewBox="0 0 32 32" width="30" height="30" aria-hidden="true"><path d="M16 5l12 21H4z" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"/><path d="M16 13v6M16 22.5v.5" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"/></svg>',
    search: '<svg viewBox="0 0 32 32" width="30" height="30" aria-hidden="true"><circle cx="14" cy="14" r="8" fill="none" stroke="currentColor" stroke-width="2"/><path d="M20 20l7 7" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>',
  };

  const pct = (x) => Math.round(Number(x || 0) * 100) + "%";
  const clamp01 = (x) => Math.max(0, Math.min(1, Number(x) || 0));
  const fmtInt = (n) => Number(n || 0).toLocaleString();

  function parseTime(s) {
    if (!s) return null;
    // Treat timestamps without an explicit zone as UTC.
    const str = /[zZ]|[+-]\d\d:?\d\d$/.test(s) ? s : s + "Z";
    const d = new Date(str);
    return isNaN(d) ? null : d;
  }
  function relTime(s) {
    const d = parseTime(s);
    if (!d) return "";
    const sec = Math.round((Date.now() - d.getTime()) / 1000);
    if (sec < 45) return "just now";
    const min = Math.round(sec / 60);
    if (min < 60) return `${min} min ago`;
    const hr = Math.round(min / 60);
    if (hr < 24) return `${hr} h ago`;
    const day = Math.round(hr / 24);
    if (day === 1) return "yesterday";
    if (day < 7) return `${day} days ago`;
    return d.toLocaleDateString(undefined, { day: "numeric", month: "short", year: d.getFullYear() === new Date().getFullYear() ? undefined : "numeric" });
  }
  const fullTime = (s) => {
    const d = parseTime(s);
    return d ? d.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" }) : "";
  };

  function subjectOf(t) {
    const s = (t.subject || "").trim();
    if (s) return s;
    const words = String(t.body || "").trim().split(/\s+/).slice(0, 9).join(" ");
    return words ? words + (String(t.body).trim().split(/\s+/).length > 9 ? "…" : "") : "(no subject)";
  }
  const initials = (name) => {
    const parts = String(name || "").replace(/\(.*?\)/g, "").trim().split(/\s+/).filter(Boolean);
    if (!parts.length) return "?";
    return (parts[0][0] + (parts.length > 1 ? parts[parts.length - 1][0] : "")).toUpperCase();
  };

  // Stable per-team colour (matches GET /api/teams sort order once loaded).
  const TEAM_COLORS = ["#2563eb", "#7c3aed", "#0891b2", "#db2777", "#ea580c", "#16a34a", "#ca8a04", "#4f46e5", "#dc2626", "#0d9488"];
  function teamColor(team) {
    let i = S.teams.indexOf(team);
    if (i < 0) { i = 0; for (const c of String(team || "")) i = (i * 31 + c.charCodeAt(0)) >>> 0; }
    return TEAM_COLORS[i % TEAM_COLORS.length];
  }
  const teamBadge = (team) => el("span", { class: "badge", title: team },
    el("span", { class: "swatch", style: `background:${teamColor(team)}` }), el("span", { class: "badge-txt" }, team || "Unassigned"));

  function sourceTag(t) {
    switch (t.team_source) {
      case "seen_before": return { text: "Auto · seen before", cls: "", title: "Matched a near-identical past ticket" };
      case "model": return { text: "Auto · model", cls: "", title: "The model was confident" };
      case "unsure": return t.status === "needs_review"
        ? { text: "Needs review", cls: "warn", title: "The model was unsure; best guess shown" }
        : { text: "Accepted by you", cls: "human", title: "The model was unsure; a person accepted its best guess" };
      case "ai": return t.status === "needs_review"
        ? { text: "AI suggested", cls: "ai", title: "Suggested by the AI assistant, waiting for a person" }
        : { text: "AI · accepted", cls: "ai", title: "Suggested by the AI assistant and accepted" };
      case "human": return { text: "Set by you", cls: "human", title: "Team chosen by a person" };
      default: return { text: t.team_source || "", cls: "", title: "" };
    }
  }
  const STATUS_LABEL = { needs_review: "Needs review", routed: "Routed", resolved: "Resolved" };
  const VIEW_LABEL = { needs_review: "Needs review", routed: "Routed", resolved: "Resolved", all: "All tickets" };
  const TYPES = ["Incident", "Request", "Problem", "Change"];
  const PRIORITIES = ["low", "medium", "high"];
  const cap = (s) => String(s || "").charAt(0).toUpperCase() + String(s || "").slice(1);

  // ---------------------------------------------------------------- API
  class ApiError extends Error {
    constructor(msg, status) { super(msg); this.status = status; }
  }
  async function api(path, { method = "GET", body, auth = false, quiet = false } = {}) {
    let r;
    try {
      r = await fetch(path, {
        method,
        headers: body !== undefined ? { "content-type": "application/json" } : undefined,
        body: body !== undefined ? JSON.stringify(body) : undefined,
      });
    } catch {
      throw new ApiError("Can't reach the server. Check your connection and try again.", 0);
    }
    const data = await r.json().catch(() => ({}));
    if (!r.ok) {
      let msg = `Request failed (${r.status})`;
      if (typeof data.detail === "string") msg = data.detail;
      else if (Array.isArray(data.detail) && data.detail.length) {
        msg = data.detail.map((d) => `${(d.loc || []).filter((x) => x !== "body").join(".") || "input"}: ${d.msg}`).join("; ");
      }
      const err = new ApiError(msg, r.status);
      if (r.status === 401 && !auth) { err.silent = true; onUnauthorized(); }
      else if (r.status === 403 && !quiet) { err.silent = true; toast(msg, "err", 5000); }
      throw err;
    }
    return data;
  }

  // ---------------------------------------------------------------- state
  const S = {
    route: { name: "list", view: "needs_review", id: null },
    view: "needs_review",
    team: sessionStorage.getItem("td.team") || "",
    q: "",
    items: [],
    counts: null,
    listError: null,
    listLoaded: false,
    ticket: null,
    ticketError: null,
    teams: [],
    health: {},
    metrics: null,
    cursor: -1,
    aiBusy: new Set(),
    aiError: {},
    live: {},
    user: null,
    authConfig: null,
  };
  const role = () => (S.user && S.user.role) || "viewer";
  const canWrite = () => role() === "agent" || role() === "admin";
  const isAdmin = () => role() === "admin";
  const aiOffMessage = () => isAdmin()
    ? "AI assistant is off. Set GROQ_API_KEY on the server."
    : "The AI assistant is turned off on this server.";
  let listSeq = 0;

  // ---------------------------------------------------------------- toasts
  function toast(msg, kind = "ok", ms = 3500) {
    const t = el("div", { class: `toast ${kind}` }, msg);
    $("toasts").append(t);
    setTimeout(() => { t.classList.add("out"); setTimeout(() => t.remove(), 300); }, ms);
  }

  // ---------------------------------------------------------------- routing
  function parseHash() {
    const h = location.hash.replace(/^#\/?/, "");
    const [a, b] = h.split("/");
    if (a === "ticket" && /^\d+$/.test(b || "")) return { name: "ticket", id: Number(b) };
    if (a === "about") return { name: "about" };
    if (a === "team") return { name: "team" };
    if (VIEW_LABEL[a]) return { name: "list", view: a };
    return { name: "list", view: "needs_review" };
  }
  const listHash = () => `#/${S.view}`;
  const isWide = () => window.matchMedia("(min-width: 1101px)").matches;

  async function onRoute() {
    if (!S.user) return;
    let r = parseHash();
    if (r.name === "team" && !isAdmin()) { history.replaceState(null, "", "#/needs_review"); r = parseHash(); }
    S.route = r;
    closeNav();
    const app = $("app");
    const about = r.name === "about";
    const team = r.name === "team";
    $("aboutPane").hidden = !about;
    $("teamPane").hidden = !team;
    $("listPane").hidden = about || team;
    $("detailPane").hidden = about || team;
    app.classList.toggle("has-detail", r.name === "ticket");

    if (r.name === "list") {
      const changed = r.view !== S.view;
      S.view = r.view;
      S.ticket = null; S.ticketError = null;
      renderDetail();
      if (changed || !S.listLoaded) { S.cursor = -1; await loadList(); } else renderList();
    } else if (r.name === "ticket") {
      if (!S.listLoaded) loadList();
      else renderList();
      await loadTicket(r.id);
    } else if (about) {
      renderAbout();
    } else if (team) {
      renderTeam();
    }
    renderNav();
  }

  // ---------------------------------------------------------------- data loading
  async function loadList({ quiet = false } = {}) {
    const seq = ++listSeq;
    if (!quiet && !S.listLoaded) renderListSkeleton();
    const p = new URLSearchParams({ limit: "200" });
    if (S.view !== "all") p.set("status", S.view);
    if (S.team) p.set("team", S.team);
    if (S.q) p.set("q", S.q);
    try {
      const data = await api(`/api/tickets?${p}`);
      if (seq !== listSeq) return;
      S.items = Array.isArray(data.items) ? data.items : [];
      S.counts = data.counts || null;
      S.listError = null;
    } catch (e) {
      if (seq !== listSeq) return;
      S.listError = e;
      if (!quiet) S.items = [];
    }
    S.listLoaded = true;
    renderList();
    renderNav();
  }

  async function loadTicket(id) {
    if (!S.ticket || S.ticket.id !== id) { S.ticket = null; S.ticketError = null; renderDetail({ loading: true }); }
    try {
      const t = await api(`/api/tickets/${id}`);
      if (S.route.name !== "ticket" || S.route.id !== id) return;
      S.ticket = t; S.ticketError = null;
    } catch (e) {
      if (S.route.name !== "ticket" || S.route.id !== id) return;
      S.ticket = null; S.ticketError = e;
    }
    renderDetail();
    renderList();
  }

  /** Apply a fresh ticket object from the server everywhere it is shown. */
  function applyTicket(t, { rerender = true } = {}) {
    if (S.ticket && S.ticket.id === t.id) S.ticket = t;
    const i = S.items.findIndex((x) => x.id === t.id);
    if (i >= 0) S.items[i] = t;
    if (rerender) renderDetail();
    renderList();
    loadList({ quiet: true }); // counts + filters may have changed
  }

  async function loadTeams() {
    try { S.teams = await api("/api/teams"); }
    catch { S.teams = []; }
    if (!Array.isArray(S.teams) || !S.teams.length) {
      S.teams = ["Billing and Payments", "Customer Service", "General Inquiry", "Human Resources", "IT Support",
        "Product Support", "Returns and Exchanges", "Sales and Pre-Sales", "Service Outages and Maintenance", "Technical Support"];
    }
    renderTeams();
  }
  async function loadHealth() {
    try { S.health = await api("/api/health"); } catch { S.health = {}; }
    const pill = $("aiPill");
    pill.hidden = false;
    pill.classList.toggle("on", !!S.health.llm_enabled);
    pill.textContent = S.health.llm_enabled ? "AI assistant on" : "AI assistant off";
    pill.title = S.health.llm_enabled ? aiLabel() : "Set GROQ_API_KEY on the server to turn it on.";
  }
  const aiLabel = () => (S.health.llm_model ? `${S.health.llm_model} via Groq` : "Groq");

  // ---------------------------------------------------------------- sidebar
  function renderNav() {
    const active = S.route.name === "about" || S.route.name === "team" ? S.route.name : S.view;
    document.querySelectorAll(".nav-item[data-view]").forEach((a) => {
      const on = a.dataset.view === active;
      a.classList.toggle("active", on);
      if (on) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
    });
    document.querySelectorAll("[data-count]").forEach((c) => {
      const n = S.counts ? S.counts[c.dataset.count] : null;
      c.textContent = n == null ? "" : fmtInt(n);
      c.classList.toggle("has", !!n);
    });
    document.querySelectorAll("#teamList .nav-item").forEach((b) => {
      const on = b.dataset.team === S.team;
      b.classList.toggle("active", on);
      b.setAttribute("aria-pressed", on ? "true" : "false");
    });
  }
  function renderTeams() {
    const ul = $("teamList");
    ul.replaceChildren();
    const mk = (team, label) => el("li", null, el("button", {
      type: "button", class: "nav-item as-btn", "data-team": team, "aria-label": team ? `Filter by team: ${label}` : "Show all teams",
      onclick: () => setTeam(team === S.team ? "" : team),
    }, team ? el("span", { class: "swatch", style: `background:${teamColor(team)}` }) : el("span", { class: "swatch", style: "background:transparent;border:1px solid var(--line-strong)" }),
    el("span", { class: "nav-label", title: label }, label)));
    ul.append(mk("", "All teams"));
    S.teams.forEach((t) => ul.append(mk(t, t)));
    renderNav();
  }
  function setTeam(team) {
    S.team = team;
    sessionStorage.setItem("td.team", team);
    S.cursor = -1;
    renderNav();
    closeNav();
    if (S.route.name === "about" || S.route.name === "team") location.hash = listHash();
    else loadList();
  }
  function openNav() { $("app").classList.add("nav-open"); $("scrim").hidden = false; $("menuBtn").setAttribute("aria-expanded", "true"); }
  function closeNav() { $("app").classList.remove("nav-open"); $("scrim").hidden = true; $("menuBtn").setAttribute("aria-expanded", "false"); }

  // ---------------------------------------------------------------- list
  function renderListSkeleton() {
    const b = $("listBody");
    b.replaceChildren(...Array.from({ length: 6 }, () => el("div", { class: "skeleton", "aria-hidden": "true" }, el("i"), el("i"))));
  }

  function renderList() {
    const filters = [S.team && `Team: ${S.team}`, S.q && `Search: “${S.q}”`].filter(Boolean);
    $("listTitle").textContent = VIEW_LABEL[S.view];
    $("listSub").textContent = S.listError ? "" :
      `${fmtInt(S.items.length)} ticket${S.items.length === 1 ? "" : "s"}${filters.length ? " · " + filters.join(" · ") : ""}`;

    const body = $("listBody");
    if (S.listError && !S.items.length) {
      body.replaceChildren(stateBox("error", ICON.warn, "Couldn't load tickets", S.listError.message,
        el("button", { type: "button", class: "btn", onclick: () => loadList() }, "Try again")));
      return;
    }
    if (S.counts && S.counts.all === 0 && !S.q) { body.replaceChildren(emptyInbox()); return; }
    if (!S.items.length) {
      let box;
      if (S.q || S.team) {
        box = stateBox("", ICON.search, "No matching tickets", "Try a different search or clear the team filter.",
          el("button", { type: "button", class: "btn", onclick: clearFilters }, "Clear filters"));
      } else if (S.view === "needs_review") {
        box = stateBox("", ICON.done, "All caught up", "No tickets need a second look right now.");
      } else if (S.view === "resolved") {
        box = stateBox("", ICON.done, "Nothing resolved yet", "Tickets you mark as resolved will show up here.");
      } else {
        box = stateBox("", ICON.inbox, "No tickets here", "");
      }
      body.replaceChildren(box);
      return;
    }

    const selId = S.route.name === "ticket" ? S.route.id : null;
    const ul = el("ul", { class: "tlist", "aria-label": VIEW_LABEL[S.view] });
    S.items.forEach((t, i) => {
      const src = sourceTag(t);
      const prio = PRIORITIES.includes(t.priority) ? t.priority : "low";
      const a = el("a", {
        href: `#/ticket/${t.id}`,
        class: `trow ${t.status}${t.id === selId ? " selected" : ""}${i === S.cursor ? " cursor" : ""}`,
        "data-id": String(t.id),
        "aria-current": t.id === selId ? "true" : null,
        onclick: () => { S.cursor = i; },
      },
      el("span", { class: `prio ${prio}`, title: `${cap(prio)} priority` }, el("span", { class: "sr-only" }, `${cap(prio)} priority. `)),
      el("span", { class: "trow-main" },
        el("span", { class: "trow-top" },
          el("span", { class: "trow-subject" }, subjectOf(t)),
          el("time", { class: "trow-time", datetime: t.created_at, title: fullTime(t.created_at) }, relTime(t.created_at))),
        el("span", { class: "trow-meta" },
          t.requester ? [el("span", { class: "trow-req" }, t.requester), el("span", { class: "sep", "aria-hidden": "true" }, "·")] : null,
          el("span", { class: "trow-tags" },
            teamBadge(t.team),
            t.status === "resolved" ? el("span", { class: "tag ok" }, "Resolved")
              : el("span", { class: `tag ${src.cls}`, title: src.title }, src.text)))));
      ul.append(el("li", null, a));
    });
    const prevScroll = body.scrollTop;
    body.replaceChildren(ul);
    body.scrollTop = prevScroll;
  }

  function stateBox(cls, icon, title, text, ...actions) {
    return el("div", { class: `list-state ${cls}` },
      el("div", { class: "illus" }, svg(icon)),
      el("h2", null, title),
      text ? el("p", null, text) : null,
      actions.length ? el("div", { class: "actions" }, actions) : null);
  }

  function emptyInbox() {
    const demoBtn = el("button", { type: "button", class: "btn primary" }, "Load sample tickets");
    demoBtn.addEventListener("click", async () => {
      demoBtn.disabled = true;
      demoBtn.replaceChildren(el("span", { class: "spinner" }), "Loading samples…");
      try {
        const r = await api("/api/tickets/demo", { method: "POST" });
        toast(`Loaded ${fmtInt(r.created)} sample tickets`);
        await loadList();
      } catch (e) {
        if (!e.silent) toast(e.message, "err", 5000);
        demoBtn.disabled = false;
        demoBtn.textContent = "Load sample tickets";
      }
    });
    return el("div", { class: "list-state" },
      el("div", { class: "illus" }, svg(ICON.inbox)),
      el("h2", null, "Your inbox is empty"),
      el("p", null, "Triage Desk reads each support ticket, routes it to the right team, sets the priority and drafts a first reply."),
      el("div", { class: "actions" },
        canWrite() ? el("button", { type: "button", class: "btn", onclick: openNew }, "New ticket") : null,
        isAdmin() ? el("button", { type: "button", class: "btn", onclick: openImport }, "Import CSV") : null,
        isAdmin() ? demoBtn : null),
      !isAdmin() ? el("p", { class: "hint" }, canWrite()
        ? "Create a ticket to get started, or ask an admin to load sample tickets."
        : "You have read-only access. An admin can load sample tickets or add tickets for you to review.") : null);
  }

  function clearFilters() {
    S.q = ""; $("q").value = "";
    setTeam("");
  }

  // ---------------------------------------------------------------- detail
  function renderDetail({ loading = false } = {}) {
    const box = $("detail");
    const empty = $("detailEmpty");
    if (S.route.name !== "ticket") { box.hidden = true; empty.hidden = false; box.replaceChildren(); return; }
    empty.hidden = true; box.hidden = false;

    const back = el("button", { type: "button", class: "btn sm back-btn", onclick: () => { location.hash = listHash(); } },
      svg(ICON.back), "Back to list");

    if (loading || (!S.ticket && !S.ticketError)) {
      box.replaceChildren(back, el("div", { class: "card" }, el("div", { class: "skeleton" }, el("i"), el("i")), el("div", { class: "skeleton" }, el("i"), el("i"))));
      return;
    }
    if (S.ticketError) {
      const nf = S.ticketError.status === 404;
      box.replaceChildren(back, stateBox("error", ICON.warn, nf ? "Ticket not found" : "Couldn't load this ticket",
        nf ? "It may have been deleted." : S.ticketError.message,
        el("a", { class: "btn", href: listHash() }, "Back to list")));
      return;
    }

    const t = S.ticket;
    // Keep the reply editor's focus/caret if we are re-rendering the same ticket.
    const prevReply = box.querySelector("#replyBox");
    const keepReply = prevReply && document.activeElement === prevReply && Number(prevReply.dataset.id) === t.id ? prevReply : null;
    const whyWasOpen = box.querySelector("details.why")?.open && Number(box.dataset.id) === t.id;
    box.dataset.id = String(t.id);

    const head = el("div", null,
      el("div", { class: "d-head" },
        el("h2", { class: "d-title" }, subjectOf(t)),
        el("span", { class: `status ${t.status}` }, STATUS_LABEL[t.status] || t.status)),
      el("div", { class: "d-sub" },
        el("span", { class: "d-id" }, `#${t.id}`),
        el("span", { class: "who" }, t.requester || "Unknown requester"),
        el("span", { "aria-hidden": "true" }, "·"),
        el("time", { datetime: t.created_at, title: fullTime(t.created_at) }, relTime(t.created_at))));

    const message = el("div", { class: "card" },
      el("div", { class: "card-head" }, el("h3", null, "Original message")),
      el("div", { class: "card-body" },
        el("div", { class: "msg-from" },
          el("div", { class: "avatar", "aria-hidden": "true" }, initials(t.requester)),
          el("div", null,
            el("div", { class: "name" }, t.requester || "Unknown requester"),
            el("div", { class: "when" }, fullTime(t.created_at)))),
        el("p", { class: "message" }, t.body || "")));

    const reply = renderReply(t, keepReply);
    const why = renderWhy(t, whyWasOpen);
    const activity = renderActivity(t);
    const decision = renderDecision(t);

    const del = isAdmin() ? el("button", { type: "button", class: "btn sm danger-link", onclick: () => deleteTicket(t) }, "Delete ticket") : null;

    box.replaceChildren(
      back, head,
      el("div", { class: "d-grid" },
        el("div", { class: "d-col" }, message, reply, why),
        el("div", { class: "d-col" }, decision, activity, del ? el("div", { class: "d-foot o-6" }, del) : null)));
    message.classList.add("o-1"); decision.classList.add("o-2"); reply.classList.add("o-3"); why.classList.add("o-4");
    if (keepReply) keepReply.focus();
  }

  function confidenceInfo(t) {
    // For the current team, prefer the model's own ranking (stays correct after a person or the AI changes the team).
    const ranked = (t.triage && t.triage.fields && t.triage.fields.queue && t.triage.fields.queue.ranked) || [];
    const hit = ranked.find((r) => r.label === t.team);
    const conf = clamp01(hit ? hit.confidence : t.confidence), sim = t.similarity == null ? null : clamp01(t.similarity);
    switch (t.team_source) {
      case "seen_before": return { value: sim ?? conf, cls: "ok", text: [`Matched a past ticket, `, el("b", null, `${pct(sim ?? conf)} alike`)] };
      case "model": return { value: conf, cls: "", text: ["Model is ", el("b", null, `${pct(conf)} confident`)] };
      case "unsure": return t.status === "needs_review"
        ? { value: conf, cls: "low", text: [el("b", null, `Model is unsure (${pct(conf)}).`), " Best guess shown."] }
        : { value: conf, cls: "", text: ["You accepted the model's best guess (", el("b", null, pct(conf)), ")."] };
      case "ai": return { value: conf, cls: "", text: ["Suggested by the AI assistant. The model gave this team ", el("b", null, pct(conf)), "."] };
      case "human": return { value: conf, cls: "", text: ["You chose this team. The model gave it ", el("b", null, pct(conf)), "."] };
      default: return { value: conf, cls: "", text: [`Confidence ${pct(conf)}`] };
    }
  }

  function renderDecision(t) {
    const busy = S.aiBusy.has(t.id);
    const ro = !canWrite();
    const teamSel = el("select", { id: "fTeam", "aria-label": "Team", disabled: ro },
      (S.teams.includes(t.team) ? S.teams : [t.team, ...S.teams]).map((n) => el("option", { value: n, selected: n === t.team }, n)));
    teamSel.addEventListener("change", () => patch(t.id, { team: teamSel.value }, [teamSel], `Moved to ${teamSel.value}`));

    const typeSel = el("select", { id: "fType", "aria-label": "Type", disabled: ro },
      (TYPES.includes(t.type) ? TYPES : [t.type, ...TYPES]).map((n) => el("option", { value: n, selected: n === t.type }, n)));
    typeSel.addEventListener("change", () => patch(t.id, { type: typeSel.value }, [typeSel]));
    const prioSel = el("select", { id: "fPrio", "aria-label": "Priority", disabled: ro },
      (PRIORITIES.includes(t.priority) ? PRIORITIES : [t.priority, ...PRIORITIES]).map((n) => el("option", { value: n, selected: n === t.priority }, cap(n))));
    prioSel.addEventListener("change", () => patch(t.id, { priority: prioSel.value }, [prioSel]));

    const ci = confidenceInfo(t);
    const src = sourceTag(t);
    const conf = el("div", { class: "conf" },
      el("div", { class: "source-line" }, el("span", { class: `tag ${src.cls}`, title: src.title }, src.text)),
      el("div", { class: `conf-bar ${ci.cls}`, role: "meter", "aria-label": "Confidence", "aria-valuemin": "0", "aria-valuemax": "100", "aria-valuenow": String(Math.round(ci.value * 100)) },
        el("i", { style: `width:${Math.round(ci.value * 100)}%` })),
      el("p", { class: "conf-text" }, ci.text));

    const parts = [
      el("div", { class: "field" }, el("label", { for: "fTeam" }, "Team"), teamSel),
      conf,
      el("div", { class: "row2" },
        el("div", { class: "field" }, el("label", { for: "fType" }, "Type"), typeSel),
        el("div", { class: "field" }, el("label", { for: "fPrio" }, "Priority"), prioSel)),
    ];

    // AI result
    if (t.ai && t.ai.reason) {
      const team = Array.isArray(t.ai.agents) && t.ai.agents.length > 0;
      const verdict = [];
      if (team && t.ai.review) {
        const rv = t.ai.review;
        const revised = Number(t.ai.revisions) > 0 ? " (revised once)" : "";
        verdict.push(rv.approved === false
          ? el("span", { class: "verdict flag" }, `Reviewer flagged: ${String(rv.feedback || "needs a closer look")}${revised}`)
          : el("span", { class: "verdict ok" }, `✓ Reviewed and approved${revised}`));
      }
      parts.push(el("div", { class: "callout ai" }, el("span", { class: "ttl" }, team ? "AI team" : "AI assistant"), String(t.ai.reason), verdict));
    }
    if (busy && S.live[t.id]) parts.push(renderLive(t.id));
    if (S.aiError[t.id]) parts.push(el("div", { class: "callout err", role: "alert" }, S.aiError[t.id]));

    // Actions per status
    const actions = el("div", { class: "actions-row" });
    if (ro) {
      parts.push(el("p", { class: "hint" }, "Read-only access: you can look at this ticket but not change it."));
    } else if (t.status === "needs_review") {
      if (!t.ai || busy) {
        const off = S.health && S.health.llm_enabled === false;
        const ask = el("button", { type: "button", class: "btn ai lg", disabled: busy || off, onclick: () => askAI(t.id) },
          busy ? [el("span", { class: "spinner" }), "AI team working…"] : [svg(ICON.spark), "Ask AI"]);
        actions.append(ask);
        if (off && !S.aiError[t.id]) parts.push(el("p", { class: "hint" }, aiOffMessage()));
      }
      actions.append(el("button", { type: "button", class: "btn success lg", disabled: busy, onclick: (e) => setStatus(t.id, "routed", e.currentTarget) },
        svg(ICON.check), t.ai ? "Accept AI suggestion" : "Accept"));
      if (!t.ai) {
        parts.splice(0, 0, el("div", { class: "callout warn" }, el("span", { class: "ttl" }, "Needs a second look"),
          "The model wasn't sure about the team. Check it, ask the AI, then accept."));
      }
    } else if (t.status === "routed") {
      actions.append(el("button", { type: "button", class: "btn success lg", onclick: (e) => setStatus(t.id, "resolved", e.currentTarget) }, svg(ICON.check), "Mark resolved"));
    } else if (t.status === "resolved") {
      actions.append(el("button", { type: "button", class: "btn lg", onclick: (e) => setStatus(t.id, "routed", e.currentTarget) }, svg(ICON.reopen), "Reopen"));
    }
    if (actions.childNodes.length) parts.push(actions);
    if (!ro && t.status === "needs_review" && S.health.llm_enabled && !t.ai && !busy) {
      parts.push(el("p", { class: "hint" }, `Three AI agents work on it: a dispatcher picks the team, a reply writer drafts the answer and a reviewer checks both. Uses ${aiLabel()}.`));
    }

    return el("div", { class: "card decision" },
      el("div", { class: "card-head" }, el("h3", null, "Decision")),
      el("div", { class: "card-body" }, parts));
  }

  // Reply editor with debounced autosave.
  const replyTimers = {};
  function renderReply(t, keep) {
    const state = el("span", { class: "save-state", id: "saveState", "aria-live": "polite" });
    const ta = keep || el("textarea", { id: "replyBox", "aria-label": "Draft reply", spellcheck: true, "data-id": String(t.id), readOnly: !canWrite() });
    if (!keep) ta.value = t.reply || "";
    let lastSaved = t.reply || "";
    const save = async () => {
      clearTimeout(replyTimers[t.id]);
      const val = ta.value;
      if (val === lastSaved) return;
      state.className = "save-state";
      state.replaceChildren(el("span", { class: "spinner", style: "width:10px;height:10px" }), "Saving…");
      try {
        const nt = await api(`/api/tickets/${t.id}`, { method: "PATCH", body: { reply: val } });
        lastSaved = val;
        // Update without rebuilding the editor.
        if (S.ticket && S.ticket.id === nt.id) S.ticket = nt;
        const i = S.items.findIndex((x) => x.id === nt.id);
        if (i >= 0) S.items[i] = nt;
        if (state.isConnected) { state.className = "save-state ok"; state.replaceChildren(svg(ICON.check), "Saved"); }
        // Refresh the activity panel in place.
        const act = document.getElementById("activityCard");
        if (act && S.ticket && S.ticket.id === nt.id) act.replaceWith(renderActivity(nt));
      } catch (e) {
        if (state.isConnected) { state.className = "save-state err"; state.textContent = `Not saved: ${e.message}`; }
      }
    };
    if (!keep) {
      ta.addEventListener("input", () => {
        state.className = "save-state"; state.textContent = "Unsaved changes";
        clearTimeout(replyTimers[t.id]);
        replyTimers[t.id] = setTimeout(save, 900);
      });
      ta.addEventListener("blur", save);
    }
    const copyBtn = el("button", { type: "button", class: "btn sm" }, svg(ICON.copy), "Copy reply");
    copyBtn.addEventListener("click", async () => {
      const ok = await copyText(ta.value);
      copyBtn.replaceChildren(ok ? svg(ICON.check) : svg(ICON.copy), ok ? "Copied" : "Copy failed");
      setTimeout(() => copyBtn.replaceChildren(svg(ICON.copy), "Copy reply"), 1800);
    });
    return el("div", { class: "card reply" },
      el("div", { class: "card-head" }, el("h3", null, el("label", { for: "replyBox" }, "Draft reply")),
        t.ai && t.ai.draft_reply ? el("span", { class: "tag ai" }, "Written by AI") : el("span", { class: "hint" }, canWrite() ? "Edit before sending" : "Read-only")),
      el("div", { class: "card-body" }, ta,
        el("div", { class: "reply-foot" }, copyBtn, state)));
  }

  async function copyText(text) {
    try { await navigator.clipboard.writeText(text); return true; }
    catch {
      const tmp = el("textarea", { style: "position:fixed;opacity:0;top:0;left:0" });
      tmp.value = text; document.body.append(tmp); tmp.select();
      let ok = false;
      try { ok = document.execCommand("copy"); } catch { ok = false; }
      tmp.remove();
      return ok;
    }
  }

  function renderWhy(t, open) {
    const tr = t.triage || {};
    const q = (tr.fields && tr.fields.queue) || {};
    const ranked = (q.ranked || []).slice(0, 5);
    const evidence = q.evidence || [];
    const similar = tr.similar || [];
    const trace = (t.ai && t.ai.trace) || [];

    const rankSec = el("div", { class: "why-sec" }, el("h4", null, "Likely teams"),
      ranked.length ? ranked.map((r) => el("div", { class: `rank${r.label === t.team ? " current" : ""}` },
        el("span", { class: "nm", title: r.label }, r.label),
        el("span", { class: "conf-bar" }, el("i", { style: `width:${Math.round(clamp01(r.confidence) * 100)}%` })),
        el("span", { class: "pc" }, pct(r.confidence)))) : el("p", { class: "hint" }, "No ranking available."));

    const evSec = el("div", { class: "why-sec" }, el("h4", null, "Words behind this guess"),
      evidence.length ? el("div", { class: "chips" }, evidence.map((w) => el("span", { class: "chip" }, String(w))))
        : el("p", { class: "hint" }, "No strong signal words."));

    const simSec = el("div", { class: "why-sec full" }, el("h4", null, "Similar past tickets"),
      similar.length ? similar.map((s) => el("div", { class: "sim" },
        el("div", { class: "sim-top" },
          el("span", { class: "sim-s", title: s.s || "" }, s.s || "(no subject)"),
          el("span", { class: "sim-pc" }, `${pct(s.similarity)} alike`)),
        s.t ? el("p", { class: "sim-t" }, s.t) : null,
        s.q ? teamBadge(s.q) : null)) : el("p", { class: "hint" }, "No similar past tickets found."));

    const agents = (t.ai && Array.isArray(t.ai.agents)) ? t.ai.agents : [];
    const ROLE = { supervisor: "Supervisor", dispatcher: "Dispatcher", writer: "Reply writer", reviewer: "Reviewer" };
    const traceLine = (x) => {
      const qy = String(x.query || "").slice(0, 90);
      if (x.agent === "writer") {
        const n = Number(x.found) || 0;
        return el("p", { class: "trace-item" }, el("span", { class: "role writer" }, ROLE.writer), ` Looked up ${n} past repl${n === 1 ? "y" : "ies"} from `,
          el("b", null, String(x.team || "the team")), ` for “${qy}”`);
      }
      return el("p", { class: "trace-item" }, el("span", { class: "role dispatcher" }, ROLE.dispatcher), ` Searched past tickets for “${qy}” → `,
        el("b", null, (x.queues || []).join(", ") || "nothing"));
    };
    const ai = t.ai || {};
    const foot = [];
    if (ai.llm_calls) foot.push(`${ai.llm_calls} model call${ai.llm_calls === 1 ? "" : "s"}`);
    if (ai.tool_calls != null && (ai.llm_calls || agents.length)) foot.push(`${ai.tool_calls} tool call${ai.tool_calls === 1 ? "" : "s"}`);
    if (Number(ai.latency_ms) > 0) foot.push(`${(ai.latency_ms / 1000).toFixed(1)} s`);
    const traceSec = (agents.length || trace.length) ? el("div", { class: "why-sec full" },
      el("h4", null, agents.length ? "How the AI team worked" : "What the AI looked up"),
      agents.length ? el("ol", { class: "agent-steps" }, agents.map((a) => {
        const key = ROLE[a.agent] ? a.agent : "supervisor";
        const n = Number(a.llm_calls) || 0;
        return el("li", { class: "agent-step" },
          el("span", { class: `role ${key}` }, ROLE[a.agent] || cap(String(a.agent || "agent"))),
          el("div", { class: "as-body" },
            el("span", { class: "as-sum" }, String(a.summary || "")),
            a.detail ? el("span", { class: "as-detail" }, String(a.detail)) : null,
            n ? el("span", { class: "as-calls" }, `${n} model call${n === 1 ? "" : "s"}`) : null));
      })) : null,
      trace.length && agents.length ? el("h5", { class: "sub-h" }, "Tool calls") : null,
      trace.map(traceLine),
      foot.length && agents.length ? el("p", { class: "agent-foot" }, foot.join(" · ")) : null) : null;

    const u = ai.usage;
    let usageSec = null;
    if (u && typeof u === "object") {
      const by = u.by_agent && typeof u.by_agent === "object" ? Object.entries(u.by_agent) : [];
      const secs = (ms) => (Number(ms) > 0 ? `${(Number(ms) / 1000).toFixed(1)} s` : "–");
      usageSec = el("div", { class: "why-sec full" }, el("h4", null, "Usage"),
        el("p", { class: "agent-foot flat" },
          el("b", null, `${fmtInt(u.total_tokens)} tokens`),
          ` (${fmtInt(u.input_tokens)} in, ${fmtInt(u.output_tokens)} out) · model time ${secs(u.llm_ms)}`),
        by.length ? el("div", { class: "table-wrap" }, el("table", { class: "usage-table" },
          el("thead", null, el("tr", null, ["Agent", "Calls", "Tokens", "Model time"].map((h, i) => el("th", { class: i ? "num" : "" }, h)))),
          el("tbody", null, by.map(([k, v]) => el("tr", null,
            el("td", null, ROLE[k] || cap(k)),
            el("td", { class: "num" }, fmtInt(v && v.llm_calls)),
            el("td", { class: "num" }, fmtInt(((v && v.input_tokens) || 0) + ((v && v.output_tokens) || 0))),
            el("td", { class: "num" }, secs(v && v.llm_ms))))))) : null);
    }

    const maskedSec = t.masked_text ? el("div", { class: "why-sec full" }, el("h4", null, "What the model saw (personal details hidden)"),
      el("div", { class: "masked" }, t.masked_text)) : null;

    return el("details", { class: "card why", open: !!open },
      el("summary", null, "Why this answer"),
      el("div", { class: "why-body" }, rankSec, evSec, simSec, traceSec, usageSec, maskedSec));
  }

  function renderActivity(t) {
    const hist = (t.history || []).slice();
    return el("div", { class: "card o-5", id: "activityCard" },
      el("div", { class: "card-head" }, el("h3", null, "Activity")),
      el("div", { class: "card-body" },
        hist.length ? el("ol", { class: "timeline" }, hist.map((h) => el("li", null,
          el("div", { class: "tl-detail" }, h.detail || cap(String(h.action || "").replace(/_/g, " ")),
            h.by ? el("span", { class: "tl-by" }, ` · by ${h.by}`) : null),
          el("time", { class: "tl-when", datetime: h.at, title: fullTime(h.at) }, relTime(h.at)))))
          : el("p", { class: "hint" }, "No activity yet.")));
  }

  // ---------------------------------------------------------------- actions
  async function patch(id, body, disable = [], okMsg) {
    disable.forEach((d) => { d.disabled = true; });
    try {
      const t = await api(`/api/tickets/${id}`, { method: "PATCH", body });
      applyTicket(t);
      if (okMsg) toast(okMsg);
      return t;
    } catch (e) {
      if (!e.silent) toast(`Couldn't save: ${e.message}`, "err", 5000);
      renderDetail(); // restore the server state in the controls
      return null;
    } finally {
      disable.forEach((d) => { if (d.isConnected) d.disabled = false; });
    }
  }

  async function setStatus(id, status, btn) {
    if (btn) btn.disabled = true;
    const msg = { routed: S.ticket && S.ticket.status === "resolved" ? "Ticket reopened" : "Accepted and routed", resolved: "Marked as resolved" }[status];
    const t = await patch(id, { status }, [], null);
    if (t) toast(status === "routed" && msg === "Accepted and routed" ? `Routed to ${t.team}` : msg);
    else if (btn && btn.isConnected) btn.disabled = false;
  }

  // ---- live AI run (streamed)
  const LIVE_AGENTS = [["dispatcher", "Dispatcher"], ["writer", "Reply writer"], ["reviewer", "Reviewer"]];
  const newLive = () => ({
    agents: Object.fromEntries(LIVE_AGENTS.map(([k]) => [k, { state: "waiting", text: "", summary: "", tools: [] }])),
    notes: [],   // supervisor steps: { text, after } where after = index of the last agent that had started
    last: -1,
  });
  const agentIdx = (k) => LIVE_AGENTS.findIndex(([a]) => a === k);

  function toolLine(x) {
    const q = String(x.query || "").slice(0, 90);
    if (x.agent === "writer") {
      const n = Number(x.found) || 0;
      return `Looked up ${n} past repl${n === 1 ? "y" : "ies"}${x.team ? " from " + x.team : ""}${q ? ` for “${q}”` : ""}`;
    }
    const qs = Array.isArray(x.queues) ? x.queues.join(", ") : "";
    return `Searched past tickets${q ? ` for “${q}”` : ""}${qs ? ` → ${qs}` : ""}`;
  }

  function onLiveEvent(id, type, d) {
    const L = S.live[id];
    if (!L || !d || typeof d !== "object") return;
    const idx = agentIdx(d.agent);
    const A = idx >= 0 ? L.agents[d.agent] : null;
    if (type === "thinking" && A) {
      if (A.state !== "done") { A.state = "working"; A.text = d.agent === "reviewer" ? "Reviewing the answer…" : d.agent === "writer" ? "Drafting a reply…" : "Choosing a team…"; }
      L.last = Math.max(L.last, idx);
    } else if (type === "tool" && A) {
      A.state = "working";
      A.text = d.agent === "writer" ? "Looking up past replies…" : "Searching past tickets…";
      A.tools.push(toolLine(d));
      L.last = Math.max(L.last, idx);
    } else if (type === "step") {
      if (A) { A.state = "done"; A.summary = String(d.summary || "Done"); L.last = Math.max(L.last, idx); }
      else if (d.agent === "supervisor") L.notes.push({ text: String(d.summary || ""), after: L.last });
    }
    updateLive(id);
  }

  function renderLive(id) {
    const L = S.live[id] || newLive();
    const rows = [];
    const notesAfter = (i) => L.notes.filter((n) => n.after === i).map((n) => el("div", { class: "live-link" }, el("span", { class: "ll-line", "aria-hidden": "true" }), n.text));
    rows.push(...notesAfter(-1));
    LIVE_AGENTS.forEach(([k, label], i) => {
      const A = L.agents[k];
      const status = A.state === "working" ? el("span", { class: "spinner" })
        : A.state === "done" ? svg(ICON.check) : el("span", { class: "wait-dot", "aria-hidden": "true" });
      rows.push(el("div", { class: `live-row ${A.state}` },
        el("span", { class: `role ${k}` }, label),
        el("div", { class: "lr-body" },
          el("span", { class: "lr-status" }, status,
            el("span", null, A.state === "done" ? A.summary : A.state === "working" ? (A.text || "Working…") : "Waiting")),
          A.tools.map((t) => el("span", { class: "lr-tool" }, t)))));
      rows.push(...notesAfter(i));
    });
    return el("div", { class: "live", id: "livePanel", "aria-label": "AI team progress" }, rows);
  }
  function updateLive(id) {
    if (!S.ticket || S.ticket.id !== id) return;
    const p = document.getElementById("livePanel");
    if (p) p.replaceWith(renderLive(id));
  }

  /** Parse SSE frames out of a growing text buffer; returns the unconsumed rest. */
  function drainSSE(buf, onFrame) {
    // A "\r" at the very end may be half of a "\r\n" split across chunks: hold it back.
    const held = buf.endsWith("\r") ? "\r" : "";
    buf = buf.slice(0, buf.length - held.length).replace(/\r\n?/g, "\n");
    let i;
    while ((i = buf.indexOf("\n\n")) >= 0) {
      parseFrame(buf.slice(0, i), onFrame);
      buf = buf.slice(i + 2);
    }
    return buf + held;
  }
  function parseFrame(frame, onFrame) {
    let type = "message";
    const data = [];
    for (const line of frame.split("\n")) {
      if (!line || line[0] === ":") continue;
      const c = line.indexOf(":");
      const field = c < 0 ? line : line.slice(0, c);
      let val = c < 0 ? "" : line.slice(c + 1);
      if (val[0] === " ") val = val.slice(1);
      if (field === "event") type = val;
      else if (field === "data") data.push(val);
    }
    if (!data.length) return;
    let d;
    try { d = JSON.parse(data.join("\n")); } catch { return; }
    onFrame(type, d);
  }

  const aiFail = (msg, status, extra) => Object.assign(new ApiError(msg, status), extra || {});
  async function streamAskAI(id) {
    let r;
    try { r = await fetch(`/api/tickets/${id}/ai/stream`, { method: "POST", headers: { accept: "text/event-stream" } }); }
    catch { throw aiFail("Can't reach the server. Check your connection and try again.", 0, { fallback: true }); }
    if (!r.ok) {
      const data = await r.json().catch(() => ({}));
      if (r.status === 401) onUnauthorized();
      throw aiFail(typeof data.detail === "string" ? data.detail : `Request failed (${r.status})`, r.status,
        { fallback: r.status === 404 || r.status === 405, silent: r.status === 401 });
    }
    if (!r.body || !r.body.getReader) throw aiFail("Streaming isn't supported here.", 0, { fallback: true });
    const reader = r.body.getReader();
    const dec = new TextDecoder();
    let buf = "", got = false, ticket = null, errDetail = null;
    const onFrame = (type, d) => {
      got = true;
      if (type === "ticket") ticket = d;
      else if (type === "error") errDetail = typeof d.detail === "string" ? d.detail : "unknown error";
      else onLiveEvent(id, type, d);
    };
    try {
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        buf = drainSSE(buf + dec.decode(value, { stream: true }), onFrame);
      }
      buf = drainSSE(buf + dec.decode() + "\n\n", onFrame);
    } catch {
      if (!ticket && !errDetail && !got) throw aiFail("Connection lost", 0, { fallback: true });
    }
    if (ticket) return ticket;
    if (errDetail) throw aiFail(errDetail, 502, { streamDetail: errDetail });
    if (!got) throw aiFail("No response from the stream.", 0, { fallback: true });
    throw aiFail("The connection dropped before the AI finished. Nothing was changed; try again.", 0);
  }

  async function askAI(id) {
    S.aiBusy.add(id);
    S.live[id] = newLive();
    delete S.aiError[id];
    if (S.ticket && S.ticket.id === id) renderDetail();
    try {
      let t;
      try { t = await streamAskAI(id); }
      catch (e) {
        if (!e.fallback) throw e;
        t = await api(`/api/tickets/${id}/ai`, { method: "POST", quiet: true });
      }
      S.aiBusy.delete(id); delete S.live[id];
      applyTicket(t);
      toast(`AI suggests ${t.team}`, "ok");
    } catch (e) {
      S.aiBusy.delete(id); delete S.live[id];
      if (!e.silent) {
        const m = {
          503: aiOffMessage(),
          429: "The AI assistant is busy (rate limit reached). Try again in a little while.",
          502: "The AI assistant couldn't answer this time. Nothing was changed; try again.",
          0: e.message,
        };
        S.aiError[id] = e.streamDetail ? `The AI assistant couldn't finish: ${e.streamDetail.replace(/[.\s]+$/, "")}. Nothing was changed.`
          : m[e.status] || `AI request failed: ${e.message}`;
      }
      if (S.ticket && S.ticket.id === id) renderDetail();
    }
  }

  async function deleteTicket(t) {
    if (!confirm(`Delete ticket #${t.id} “${subjectOf(t)}”? This can't be undone.`)) return;
    const idx = S.items.findIndex((x) => x.id === t.id);
    try {
      await api(`/api/tickets/${t.id}`, { method: "DELETE" });
      toast("Ticket deleted");
      S.items = S.items.filter((x) => x.id !== t.id);
      const next = S.items[Math.min(Math.max(idx, 0), S.items.length - 1)];
      location.hash = next && isWide() ? `#/ticket/${next.id}` : listHash();
      loadList({ quiet: true });
    } catch (e) {
      if (!e.silent) toast(`Couldn't delete: ${e.message}`, "err", 5000);
    }
  }

  // ---------------------------------------------------------------- new ticket modal
  let examples = null, exIdx = 0;
  function openNew() {
    closeNav();
    $("newErr").hidden = true;
    const d = $("newDlg");
    if (!d.open) d.showModal();
    setTimeout(() => $("nSubject").focus(), 0);
  }
  async function fillExample() {
    if (!examples) {
      try {
        const [a, b] = await Promise.all([api("/api/samples"), api("/api/hard").catch(() => [])]);
        examples = [...(Array.isArray(a) ? a : []), ...(Array.isArray(b) ? b : [])];
      } catch { examples = []; }
    }
    if (!examples.length) { toast("No examples available", "warn"); return; }
    const ex = examples[exIdx++ % examples.length];
    const text = String(ex.t || "");
    const cut = text.indexOf(" . ");
    $("nSubject").value = cut > 0 && cut < 200 ? text.slice(0, cut) : "";
    $("nBody").value = cut > 0 && cut < 200 ? text.slice(cut + 3) : text;
    $("newErr").hidden = true;
  }
  async function submitNew(ev) {
    ev.preventDefault();
    const body = $("nBody").value.trim();
    const subject = $("nSubject").value.trim();
    const requester = $("nRequester").value.trim();
    const err = $("newErr");
    if (body.length < 5) { err.textContent = "Please write a message (at least 5 characters)."; err.hidden = false; $("nBody").focus(); return; }
    err.hidden = true;
    const btn = $("newSubmit");
    btn.disabled = true;
    btn.replaceChildren(el("span", { class: "spinner" }), "Routing…");
    try {
      const payload = { body };
      if (subject) payload.subject = subject;
      if (requester) payload.requester = requester;
      const t = await api("/api/tickets", { method: "POST", body: payload });
      $("newDlg").close();
      $("newForm").reset();
      if (t.status === "needs_review") toast(`Needs review · best guess ${t.team}`, "warn", 4500);
      else toast(`Routed to ${t.team}`);
      S.ticket = t;
      location.hash = `#/ticket/${t.id}`;
      loadList({ quiet: true });
    } catch (e) {
      err.textContent = e.message; err.hidden = false;
    } finally {
      btn.disabled = false; btn.textContent = "Create ticket";
    }
  }

  // ---------------------------------------------------------------- CSV import
  /** RFC 4180-style CSV parser: quoted fields, escaped quotes, commas/newlines inside quotes, CRLF/LF/CR. */
  function parseCSV(text) {
    if (text.charCodeAt(0) === 0xfeff) text = text.slice(1); // BOM
    const rows = [];
    let row = [], field = "", i = 0, inQ = false;
    const n = text.length;
    while (i < n) {
      const c = text[i];
      if (inQ) {
        if (c === '"') {
          if (text[i + 1] === '"') { field += '"'; i += 2; continue; }
          inQ = false; i++; continue;
        }
        field += c; i++; continue;
      }
      if (c === '"' && field === "") { inQ = true; i++; continue; }
      if (c === ",") { row.push(field); field = ""; i++; continue; }
      if (c === "\r" || c === "\n") {
        row.push(field); field = "";
        rows.push(row); row = [];
        i += c === "\r" && text[i + 1] === "\n" ? 2 : 1;
        continue;
      }
      field += c; i++;
    }
    if (field !== "" || row.length) { row.push(field); rows.push(row); }
    return rows.filter((r) => r.some((f) => f.trim() !== ""));
  }

  let importRows = [];
  function openImport() {
    closeNav();
    $("importForm").reset();
    importRows = [];
    $("importPreview").textContent = "";
    $("importErr").hidden = true;
    $("importSubmit").disabled = true;
    $("importSubmit").textContent = "Import";
    $("importDlg").showModal();
  }
  async function onCsvChosen() {
    const f = $("csvFile").files[0];
    const err = $("importErr"), prev = $("importPreview"), btn = $("importSubmit");
    importRows = []; err.hidden = true; prev.textContent = ""; btn.disabled = true;
    if (!f) return;
    let text;
    try { text = await f.text(); } catch { err.textContent = "Couldn't read that file."; err.hidden = false; return; }
    const rows = parseCSV(text);
    if (rows.length < 2) { err.textContent = "The file needs a header row and at least one ticket."; err.hidden = false; return; }
    const header = rows[0].map((h) => h.trim().toLowerCase());
    const col = (names) => header.findIndex((h) => names.includes(h));
    const iS = col(["subject", "title"]), iB = col(["body", "message", "description", "text"]), iR = col(["requester", "from", "name", "email"]);
    if (iB < 0) { err.textContent = "Couldn't find a “body” column in the header row."; err.hidden = false; return; }
    let skipped = 0;
    for (const r of rows.slice(1)) {
      const body = (r[iB] || "").trim();
      if (body.length < 5) { skipped++; continue; }
      const item = { body: body.slice(0, 6000) };
      const s = iS >= 0 ? (r[iS] || "").trim() : "";
      const q = iR >= 0 ? (r[iR] || "").trim() : "";
      if (s) item.subject = s.slice(0, 300);
      if (q) item.requester = q.slice(0, 200);
      importRows.push(item);
    }
    if (!importRows.length) { err.textContent = "No usable rows found (each ticket needs a body of at least 5 characters)."; err.hidden = false; return; }
    prev.replaceChildren(el("b", null, `${fmtInt(importRows.length)} ticket${importRows.length === 1 ? "" : "s"}`), " ready to import",
      skipped ? ` (${fmtInt(skipped)} row${skipped === 1 ? "" : "s"} skipped: empty or too short)` : "", ".",
      importRows.length > 500 ? ` Sent in ${Math.ceil(importRows.length / 500)} batches.` : "");
    btn.disabled = false;
    btn.textContent = `Import ${fmtInt(importRows.length)}`;
  }
  async function submitImport(ev) {
    ev.preventDefault();
    if (!importRows.length) return;
    const btn = $("importSubmit"), err = $("importErr"), prev = $("importPreview");
    btn.disabled = true; $("csvFile").disabled = true;
    let created = 0;
    try {
      for (let i = 0; i < importRows.length; i += 500) {
        const chunk = importRows.slice(i, i + 500);
        btn.replaceChildren(el("span", { class: "spinner" }), `Importing ${fmtInt(Math.min(i + chunk.length, importRows.length))} / ${fmtInt(importRows.length)}…`);
        const r = await api("/api/tickets/bulk", { method: "POST", body: chunk });
        created += Number(r.created || 0);
      }
      $("importDlg").close();
      toast(`Imported ${fmtInt(created)} ticket${created === 1 ? "" : "s"}`);
      if (S.route.name === "about") location.hash = "#/all"; else loadList();
    } catch (e) {
      err.textContent = created ? `Imported ${fmtInt(created)}, then stopped: ${e.message}` : `Import failed: ${e.message}`;
      err.hidden = false;
      prev.textContent = "";
      if (created) loadList({ quiet: true });
      btn.textContent = "Retry";
      btn.disabled = !!created; // avoid duplicating already-imported rows
    } finally {
      $("csvFile").disabled = false;
    }
  }

  // ---------------------------------------------------------------- about
  async function renderAbout() {
    const pane = $("aboutPane");
    if (!S.metrics) {
      try { S.metrics = await api("/api/metrics"); } catch { S.metrics = {}; }
    }
    if (S.route.name !== "about") return;
    const m = S.metrics || {};
    const pol = m.policy || {};
    const q = (m.group_split && m.group_split.queue) || {};
    const has = (v) => typeof v === "number";

    const kpi = (v, lbl, sub) => el("div", { class: "kpi" },
      el("div", { class: "big" }, has(v) ? pct(v) : "–"), el("div", { class: "lbl" }, lbl), el("div", { class: "sub" }, sub));

    const bars = [
      { lbl: "Triage Desk model", v: q.model && q.model.accuracy, me: true },
      { lbl: "Keyword rules", v: q.keyword_rules_baseline && q.keyword_rules_baseline.accuracy },
      { lbl: "Always pick the most common team", v: q.majority_baseline && q.majority_baseline.accuracy },
    ].filter((b) => has(b.v));
    const maxV = Math.max(0.0001, ...bars.map((b) => b.v));

    const h = S.health || {};
    pane.replaceChildren(el("div", { class: "about" },
      el("div", null,
        el("h1", null, "About Triage Desk"),
        el("p", { class: "lede" }, "Triage Desk reads incoming IT support tickets, sends each one to the right team, sets the type and priority, and drafts a first reply. When it isn't sure, it says so and leaves the call to a person, with an optional AI team for a second opinion: a dispatcher, a reply writer and a reviewer, coordinated by a supervisor.")),
      el("section", null,
        el("h2", null, "How a ticket is handled"),
        el("ol", { class: "steps" },
          el("li", null, el("b", null, "Clean up"), el("span", null, "Strip formatting and hide personal details like emails and phone numbers.")),
          el("li", null, el("b", null, "Seen before?"), el("span", null, "If a past ticket is almost the same, reuse its team and reply.")),
          el("li", null, el("b", null, "Model"), el("span", null, "Otherwise a model trained on past tickets picks the team, and only acts when it is confident.")),
          el("li", null, el("b", null, "Needs review"), el("span", null, "Unsure tickets wait for a person. The AI team takes over: a dispatcher picks the team, a reply writer drafts the answer from past replies, and a reviewer checks both before a person decides.")))),
      el("section", null,
        el("h2", null, "How well it works"),
        el("div", { class: "kpis" },
          kpi(pol.auto_routed_share, "handled automatically", "Tickets routed without a person"),
          kpi(pol.auto_routed_accuracy, "correct when automatic", "Accuracy of the auto-routed tickets"),
          kpi(pol.history_match && pol.history_match.accuracy, "correct when seen before", "Accuracy when a past ticket matches")),
        bars.length ? el("div", { class: "bars", style: "margin-top:12px" },
          el("p", { class: "hint" }, "Picking the right team on its own, tested on ticket groups it never saw in training:"),
          bars.map((b) => el("div", { class: `bar-row${b.me ? " me" : ""}` },
            el("span", { class: "bar-lbl" }, b.lbl),
            el("span", { class: "bar-track", role: "img", "aria-label": `${b.lbl}: ${pct(b.v)}` }, el("i", { style: `width:${(b.v / maxV) * 100}%` })),
            el("span", { class: "bar-val" }, pct(b.v))))) : null),
      el("section", null,
        el("h2", null, "Live usage"),
        el("div", { id: "statsBox" }, el("p", { class: "hint" }, "Loading…"))),
      el("section", null,
        el("h2", null, "Details"),
        el("dl", { class: "info-list" },
          el("dt", null, "AI assistant"),
          el("dd", null, h.llm_enabled ? `On · ${aiLabel()}` : "Off. Set GROQ_API_KEY on the server to turn it on."),
          el("dt", null, "Past tickets indexed"),
          el("dd", null, h.kb_size ? fmtInt(h.kb_size) : "–"),
          el("dt", null, "API"),
          el("dd", null, el("a", { href: "/docs", target: "_blank", rel: "noopener" }, "API docs")),
          el("dt", null, "Data"),
          el("dd", null, "Synthetic customer support ticket dataset by Tobias Bueck (CC BY-NC 4.0)."),
          el("dt", null, "Built with"),
          el("dd", null, "FastAPI, scikit-learn and plain JavaScript."))),
      el("section", null,
        el("h2", null, "Keyboard shortcuts"),
        el("div", { class: "shortcuts" },
          [["j / ↓", "Next ticket"], ["k / ↑", "Previous ticket"], ["Enter", "Open ticket"], ["c", "New ticket"], ["/", "Search"], ["Esc", "Close dialog"]]
            .map(([k, d]) => el("div", null, el("kbd", null, k), d))))));
    loadStats();
  }

  async function loadStats() {
    let st = null, err = null;
    try { st = await api("/api/stats"); } catch (e) { err = e; }
    const box = $("statsBox");
    if (!box || S.route.name !== "about") return;
    if (err) { if (!err.silent) box.replaceChildren(el("p", { class: "hint" }, `Usage numbers aren't available right now (${err.message}).`)); return; }
    const ai = (st && st.ai) || {};
    const tk = (st && st.tickets) || {};
    const num = (v) => typeof v === "number" && isFinite(v);
    const secs = (ms) => (num(ms) ? `${(ms / 1000).toFixed(1)} s` : "–");
    const tile = (big, lbl, sub) => el("div", { class: "kpi" }, el("div", { class: "big" }, big), el("div", { class: "lbl" }, lbl), el("div", { class: "sub" }, sub));
    const runs = num(ai.runs) ? ai.runs : 0;
    box.replaceChildren(
      el("div", { class: "kpis stats" },
        tile(fmtInt(runs), "AI runs", num(tk.all) ? `Across ${fmtInt(tk.all)} tickets` : "Tickets the AI team worked on"),
        tile(secs(ai.p50_latency_ms), "Median time", num(ai.p95_latency_ms) ? `p95 ${secs(ai.p95_latency_ms)}` : "p95 –"),
        tile(num(ai.avg_llm_calls) ? ai.avg_llm_calls.toFixed(1) : "–", "Model calls per run", "Average"),
        tile(num(ai.avg_tokens) ? fmtInt(Math.round(ai.avg_tokens)) : "–", "Tokens per run", num(ai.total_tokens) ? `${fmtInt(ai.total_tokens)} in total` : "Average"),
        tile(num(ai.approval_rate) ? pct(ai.approval_rate) : "–", "Reviewer approval", num(ai.revision_rate) ? `${pct(ai.revision_rate)} needed a revision` : "Approved on the first pass")),
      runs ? null : el("p", { class: "hint", style: "margin-top:8px" }, "No AI runs yet. Ask the AI on a ticket that needs review to see numbers here."));
  }

  // ---------------------------------------------------------------- team (admin)
  async function renderTeam() {
    const pane = $("teamPane");
    const listBox = el("div", { class: "table-wrap card-like" }, el("p", { class: "hint pad" }, "Loading…"));
    const err = el("p", { class: "form-error", role: "alert", hidden: true });
    const f = {
      email: el("input", { id: "uEmail", type: "email", autocomplete: "off", maxlength: "200", required: true }),
      name: el("input", { id: "uName", type: "text", autocomplete: "off", maxlength: "100", required: true }),
      role: el("select", { id: "uRole" }, ["agent", "viewer", "admin"].map((r) => el("option", { value: r }, cap(r)))),
      pw: el("input", { id: "uPw", type: "password", autocomplete: "new-password", maxlength: "200", required: true }),
    };
    const submit = el("button", { type: "submit", class: "btn primary" }, "Add user");
    const form = el("form", { class: "card add-user", novalidate: true },
      el("div", { class: "card-head" }, el("h3", null, "Add user")),
      el("div", { class: "card-body" },
        el("div", { class: "user-grid" },
          el("div", { class: "field" }, el("label", { for: "uEmail" }, "Email"), f.email),
          el("div", { class: "field" }, el("label", { for: "uName" }, "Name"), f.name),
          el("div", { class: "field" }, el("label", { for: "uRole" }, "Role"), f.role),
          el("div", { class: "field" }, el("label", { for: "uPw" }, "Password"), f.pw)),
        el("p", { class: "hint" }, "Passwords need at least 8 characters. Share the password with the person yourself."),
        err,
        el("div", null, submit)));
    form.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      err.hidden = true;
      const body = { email: f.email.value.trim(), name: f.name.value.trim(), role: f.role.value, password: f.pw.value };
      if (!body.email || !body.name) { err.textContent = "Enter an email and a name."; err.hidden = false; return; }
      if (body.password.length < 8) { err.textContent = "The password needs at least 8 characters."; err.hidden = false; return; }
      submit.disabled = true;
      try {
        const u = await api("/api/users", { method: "POST", body, quiet: true });
        toast(`Added ${u.name || body.name}`);
        form.reset();
        fillUsers(listBox);
      } catch (e) {
        if (!e.silent) { err.textContent = e.status === 409 ? "A user with that email already exists." : e.message; err.hidden = false; }
      } finally { submit.disabled = false; }
    });
    pane.replaceChildren(el("div", { class: "about" },
      el("div", null, el("h1", null, "Team"), el("p", { class: "lede" }, "People who can sign in to Triage Desk. Admins manage everything, agents work tickets, viewers can only look.")),
      el("section", null, el("h2", null, "Users"), listBox),
      form));
    fillUsers(listBox);
  }
  async function fillUsers(box) {
    let users;
    try { users = await api("/api/users"); }
    catch (e) { if (!e.silent) box.replaceChildren(el("p", { class: "hint pad" }, `Couldn't load users: ${e.message}`)); return; }
    if (!Array.isArray(users) || !users.length) { box.replaceChildren(el("p", { class: "hint pad" }, "No users yet.")); return; }
    box.replaceChildren(el("table", { class: "usage-table users" },
      el("thead", null, el("tr", null, ["Name", "Email", "Role", "Added"].map((h) => el("th", null, h)))),
      el("tbody", null, users.map((u) => el("tr", null,
        el("td", null, u.name || "–"), el("td", { class: "em" }, u.email || ""),
        el("td", null, el("span", { class: `role-chip ${u.role}` }, cap(u.role))),
        el("td", null, el("time", { datetime: u.created_at, title: fullTime(u.created_at) }, relTime(u.created_at))))))));
  }

  // ---------------------------------------------------------------- auth
  let pollTimer = null;
  function setBusy(btn, on, label) {
    btn.disabled = on;
    if (on) btn.replaceChildren(el("span", { class: "spinner" }), label); else btn.textContent = label;
  }
  async function loadAuthConfig() {
    if (!S.authConfig) {
      try { S.authConfig = await api("/api/auth/config", { auth: true }); } catch { S.authConfig = { demo_mode: false }; }
    }
    $("demoWrap").hidden = !S.authConfig.demo_mode;
  }
  function showLogin(message) {
    S.user = null;
    clearInterval(pollTimer);
    document.querySelectorAll("dialog[open]").forEach((d) => d.close());
    $("app").hidden = true;
    $("login").hidden = false;
    $("userBox").hidden = true;
    const err = $("loginErr");
    err.textContent = message || ""; err.hidden = !message;
    $("loginSubmit").disabled = false; $("loginSubmit").textContent = "Sign in";
    $("demoBtn").disabled = false; $("demoBtn").textContent = "Try the demo";
    $("lPassword").value = "";
    loadAuthConfig();
    setTimeout(() => ($("lEmail").value ? $("lPassword") : $("lEmail")).focus(), 0);
  }
  function onUnauthorized() {
    if (!S.user) return;
    showLogin("Your session ended. Please sign in again.");
  }
  function resetData() {
    S.items = []; S.counts = null; S.listLoaded = false; S.listError = null; S.ticket = null; S.ticketError = null;
    S.cursor = -1; S.aiBusy.clear(); S.aiError = {}; S.live = {}; S.metrics = null; S.view = "needs_review";
  }
  function applyRole() {
    const u = S.user;
    $("userBox").hidden = false;
    $("userName").textContent = u.name || u.email || "";
    $("userName").title = u.email || "";
    const chip = $("userRole");
    chip.textContent = cap(u.role);
    chip.className = `role-chip ${u.role}`;
    $("newBtn").hidden = !canWrite();
    $("importGroup").hidden = !isAdmin();
    $("teamNav").hidden = !isAdmin();
  }
  async function enterApp(user) {
    resetData();
    S.user = user;
    $("login").hidden = true;
    $("app").hidden = false;
    $("loginErr").hidden = true;
    applyRole();
    const r = parseHash();
    if (r.name === "list") S.view = r.view;
    else if (r.name === "ticket") S.view = "all";
    clearInterval(pollTimer);
    pollTimer = setInterval(() => {
      if (!S.user || document.hidden || S.route.name === "about" || S.route.name === "team") return;
      loadList({ quiet: true });
    }, 30000);
    await Promise.all([loadTeams(), loadHealth()]);
    await onRoute();
  }
  async function submitLogin(ev) {
    ev.preventDefault();
    const email = $("lEmail").value.trim(), password = $("lPassword").value;
    const err = $("loginErr"), btn = $("loginSubmit");
    if (!email || !password) { err.textContent = "Enter your email and password."; err.hidden = false; return; }
    err.hidden = true;
    setBusy(btn, true, "Signing in…");
    try {
      const r = await api("/api/auth/login", { method: "POST", body: { email, password }, auth: true });
      $("lPassword").value = "";
      await enterApp(r.user);
    } catch (e) {
      err.textContent = e.status === 429 ? "Too many failed attempts. Wait a few minutes and try again." : e.message;
      err.hidden = false;
      setBusy(btn, false, "Sign in");
    }
  }
  async function tryDemo() {
    const err = $("loginErr"), btn = $("demoBtn");
    err.hidden = true;
    setBusy(btn, true, "Opening demo…");
    try {
      const r = await api("/api/auth/demo", { method: "POST", auth: true });
      await enterApp(r.user);
    } catch (e) {
      err.textContent = e.message; err.hidden = false;
      setBusy(btn, false, "Try the demo");
    }
  }
  async function signOut() {
    try { await api("/api/auth/logout", { method: "POST", auth: true }); } catch { /* sign out locally anyway */ }
    history.replaceState(null, "", "#/needs_review");
    $("lEmail").value = "";
    showLogin("");
  }
  async function boot() {
    try {
      const r = await api("/api/auth/me", { auth: true });
      await enterApp(r.user);
    } catch (e) {
      showLogin(e.status === 401 ? "" : e.message);
    }
  }

  // ---------------------------------------------------------------- keyboard
  function isTyping(e) {
    const t = e.target;
    return t && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName));
  }
  function moveCursor(delta) {
    if (!S.items.length || S.route.name === "about" || S.route.name === "team") return;
    let cur = S.cursor;
    if (cur < 0 && S.route.name === "ticket") cur = S.items.findIndex((x) => x.id === S.route.id);
    cur = cur < 0 ? (delta > 0 ? 0 : S.items.length - 1) : Math.max(0, Math.min(S.items.length - 1, cur + delta));
    S.cursor = cur;
    const t = S.items[cur];
    if (isWide()) {
      history.replaceState(null, "", `#/ticket/${t.id}`);
      onRoute();
    } else renderList();
    const row = document.querySelector(`.trow[data-id="${t.id}"]`);
    if (row) { row.scrollIntoView({ block: "nearest" }); row.focus({ preventScroll: true }); }
  }
  document.addEventListener("keydown", (e) => {
    if (e.defaultPrevented || e.ctrlKey || e.metaKey || e.altKey) return;
    if (!S.user) return;
    if (document.querySelector("dialog[open]")) return; // native dialog handles Esc
    if (e.key === "Escape" && $("app").classList.contains("nav-open")) { closeNav(); return; }
    if (e.key === "Escape" && e.target === $("q")) { $("q").blur(); return; }
    if (isTyping(e)) return;
    switch (e.key) {
      case "j": case "ArrowDown": e.preventDefault(); moveCursor(1); break;
      case "k": case "ArrowUp": e.preventDefault(); moveCursor(-1); break;
      case "Enter": {
        if (e.target.closest && e.target.closest("a,button,summary")) return; // let native activation happen
        const t = S.items[S.cursor];
        if (t) { e.preventDefault(); location.hash = `#/ticket/${t.id}`; }
        break;
      }
      case "c": e.preventDefault(); if (canWrite()) openNew(); break;
      case "/": e.preventDefault(); $("q").focus(); $("q").select(); break;
      case "Escape":
        if (S.route.name === "ticket" && !isWide()) location.hash = listHash();
        break;
    }
  });

  // ---------------------------------------------------------------- wiring
  function wire() {
    window.addEventListener("hashchange", onRoute);
    $("loginForm").addEventListener("submit", submitLogin);
    $("demoBtn").addEventListener("click", tryDemo);
    $("logoutBtn").addEventListener("click", signOut);
    $("newBtn").addEventListener("click", openNew);
    $("importBtn").addEventListener("click", openImport);
    $("refreshBtn").addEventListener("click", () => { loadList(); if (S.route.name === "ticket") loadTicket(S.route.id); });
    $("menuBtn").addEventListener("click", () => ($("app").classList.contains("nav-open") ? closeNav() : openNav()));
    $("scrim").addEventListener("click", closeNav);
    $("newForm").addEventListener("submit", submitNew);
    $("exampleBtn").addEventListener("click", fillExample);
    $("importForm").addEventListener("submit", submitImport);
    $("csvFile").addEventListener("change", onCsvChosen);
    document.querySelectorAll("dialog [data-close]").forEach((b) => b.addEventListener("click", () => b.closest("dialog").close()));
    document.querySelectorAll("dialog").forEach((d) => d.addEventListener("click", (e) => { if (e.target === d) d.close(); }));
    // Ctrl/Cmd+Enter submits the new ticket form.
    $("nBody").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) $("newForm").requestSubmit(); });

    let qTimer;
    $("q").addEventListener("input", () => {
      clearTimeout(qTimer);
      qTimer = setTimeout(() => {
        S.q = $("q").value.trim(); S.cursor = -1;
        if (S.route.name === "about" || S.route.name === "team") location.hash = listHash(); else loadList();
      }, 250);
    });
    $("searchForm").addEventListener("submit", (e) => { e.preventDefault(); clearTimeout(qTimer); S.q = $("q").value.trim(); loadList(); });

  }

  wire();
  boot();
})();
