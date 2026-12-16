// GPU Shepherd UI helpers. Loaded as a file so the Content-Security-Policy can forbid inline scripts.
(function () {
  "use strict";
  const modal = () => document.getElementById("modal");
  // A notice arrives as ?msg=... after a form redirect. Show it once, then take it out of the address
  // bar, so a refresh (or a copied link) doesn't bring back a notice about something already dealt with.
  try {
    const here = new URL(window.location.href);
    if (here.searchParams.has("msg")) {
      here.searchParams.delete("msg");
      window.history.replaceState(window.history.state, "", here.pathname + here.search + here.hash);
    }
  } catch (e) { /* an old browser: the notice just stays in the address */ }
  // the update progress keeps asking while GPU Shepherd restarts: don't report each failed try
  // (registered before the toast below, so it can stop it)
  document.addEventListener("htmx:sendError", (e) => {
    if (e.detail.elt && e.detail.elt.closest("[data-quiet-offline]")) e.stopImmediatePropagation();
  });
  // a GitHub token handed to the server: don't leave it in the form
  document.addEventListener("credentials-sent", () => document.querySelectorAll("[name=token]").forEach((el) => { el.value = ""; }));

  function toast(msg, kind) {
    const box = document.getElementById("toasts");
    if (!box || !msg) return;
    const el = document.createElement("div");
    el.className = "toast " + (kind || "");
    el.textContent = msg;
    box.appendChild(el);
    setTimeout(() => el.remove(), kind === "error" ? 9000 : 6000);
  }
  function openModal() { const m = modal(); if (m && !m.open) m.showModal(); }
  function closeModal() { const m = modal(); if (m && m.open) m.close(); }

  document.addEventListener("toast", (e) => toast(e.detail.msg, e.detail.kind));
  document.addEventListener("open-modal", openModal);
  document.addEventListener("close-modal", closeModal);
  document.addEventListener("htmx:afterSwap", (e) => { if (e.detail.target.id === "modal-body") openModal(); });
  // the folder picker's drive list polls: once the dialog is closed it goes, so the polling stops
  // ("close" doesn't bubble, hence the capture)
  document.addEventListener("close", (e) => {
    if (e.target.id !== "modal") return;
    const pd = document.getElementById("pick-drives");
    if (pd) pd.remove();
  }, true);
  document.addEventListener("htmx:responseError", (e) => toast("Request failed (HTTP " + e.detail.xhr.status + ")", "error"));
  document.addEventListener("htmx:sendError", () => toast("GPU Shepherd is not reachable", "error"));
  // A tab nobody is looking at doesn't keep asking the server every few seconds: its timed
  // refreshes (the ones no click or other event started) are skipped, and it catches up when it
  // is shown again. Update and power progress keep going, so they notice the restart.
  document.addEventListener("htmx:beforeRequest", (e) => {
    const cfg = e.detail.requestConfig || {};
    if (document.hidden && !cfg.triggeringEvent && !(e.detail.elt && e.detail.elt.closest("[data-quiet-offline]"))) e.preventDefault();
  });
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && window.htmx) document.querySelectorAll("#dash").forEach((el) => window.htmx.trigger(el, "refresh"));
  });
  // the dashboard re-renders every few seconds: keep the "Advanced details" boxes the user opened open
  const openDetails = new Set();
  document.addEventListener("toggle", (e) => {
    const d = e.target;
    if (d.tagName !== "DETAILS" || !d.closest("#dash")) return;
    const card = d.closest("[id]");
    if (card) (d.open ? openDetails.add(card.id) : openDetails.delete(card.id));
  }, true);
  document.addEventListener("htmx:afterSwap", (e) => {
    if (e.detail.target.id !== "dash") return;
    openDetails.forEach((id) => { const d = document.querySelector("#" + CSS.escape(id) + " details"); if (d) d.open = true; });
  });
  // tooltips: hover and keyboard focus are pure CSS; a click or tap pins one open until you click elsewhere or press Esc
  const tipOf = (el) => el && el.closest(".has-tip");
  let pinned = null, focusedTip = null;
  function closeTips(except) {
    document.querySelectorAll(".has-tip.open").forEach((t) => {
      if (t === except) return;
      t.classList.remove("open");
      const b = t.querySelector(".tip-btn"); if (b) b.setAttribute("aria-expanded", "false");
    });
    if (!except) pinned = null;
  }
  function pin(t) {
    closeTips(t);
    t.classList.add("open");
    t.classList.remove("hush");
    const b = t.querySelector(".tip-btn"); if (b) b.setAttribute("aria-expanded", "true");
    pinned = t.dataset.tip;
  }
  document.addEventListener("click", (e) => {
    const btn = e.target.closest(".tip-btn");
    if (btn) { const t = tipOf(btn); t.classList.contains("open") ? closeTips() : pin(t); return; }
    if (!e.target.closest(".has-tip.open .tip")) closeTips();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key !== "Escape") return;
    const t = tipOf(document.activeElement);
    if (document.querySelector(".has-tip.open") || t) { closeTips(); if (t) t.classList.add("hush"); }
  });
  document.addEventListener("focusout", (e) => { const t = tipOf(e.target); if (t) t.classList.remove("hush"); });
  document.addEventListener("mouseleave", (e) => { if (e.target.classList && e.target.classList.contains("has-tip")) e.target.classList.remove("hush"); }, true);
  // the dashboard refresh replaces the cards: bring back a pinned tooltip and the keyboard focus
  document.addEventListener("htmx:beforeSwap", (e) => {
    if (e.detail.target.id !== "dash") return;
    const t = tipOf(document.activeElement);
    focusedTip = t && e.detail.target.contains(t) ? t.dataset.tip : null;
  });
  document.addEventListener("htmx:afterSwap", (e) => {
    if (e.detail.target.id !== "dash") return;
    const find = (key) => key && document.querySelector('.has-tip[data-tip="' + CSS.escape(key) + '"]');
    const p = find(pinned); if (p) pin(p); else pinned = null;
    const f = find(focusedTip); if (f) { const b = f.querySelector(".tip-btn"); if (b) b.focus({ preventScroll: true }); }
  });
  // (the event passed on to the dashboard comes back up here: not passed on again)
  document.addEventListener("refresh", (e) => { const d = document.getElementById("dash"); if (d && e.target !== d && window.htmx) htmx.trigger(d, "refresh"); });

  document.addEventListener("click", (e) => {
    const t = e.target;
    if (t.closest("[data-close-modal]")) { closeModal(); return; }
    const copy = t.closest("[data-copy]");
    if (copy) {
      e.preventDefault();
      if (!navigator.clipboard) { toast("Copying needs a secure (https) page: select the text and copy it", "error"); return; }
      navigator.clipboard.writeText(copy.dataset.copy).then(() => toast("Copied"),
        () => toast("Could not copy: select the text and copy it", "error"));
      return;
    }
    const pick = t.closest("[data-pick-file]");
    if (pick) {
      e.preventDefault();
      const input = document.querySelector("[name=" + (pick.dataset.pickTarget || "file") + "]");
      if (input) { input.value = pick.dataset.pickFile; input.focus(); }
      if (pick.hasAttribute("data-pick-close")) closeModal();
      const id = document.querySelector("[name=id]");
      if (id && !id.value && pick.dataset.suggestId) id.value = pick.dataset.suggestId;
      return;
    }
    const add = t.closest("[data-add-row]");
    if (add) {
      e.preventDefault();
      const tpl = document.getElementById(add.dataset.addRow);
      tpl.parentElement.insertBefore(tpl.content.cloneNode(true), tpl);
    }
    const del = t.closest("[data-remove-row]");
    if (del) { e.preventDefault(); del.closest(".autorow").remove(); }
  });

  // App Center: the category chips show one category at a time (the links still jump there without JS)
  function filterApps(group) {
    document.querySelectorAll("#apps [data-group]").forEach((el) => { el.hidden = !!group && el.dataset.group !== group; });
    document.querySelectorAll("[data-filter]").forEach((c) => c.setAttribute("aria-pressed", String(c.dataset.filter === group)));
  }
  document.addEventListener("click", (e) => {
    const chip = e.target.closest("[data-filter]");
    if (!chip) return;
    e.preventDefault();
    filterApps(chip.dataset.filter);
  });
  document.addEventListener("DOMContentLoaded", () => { if (document.getElementById("apps")) filterApps(""); });

  // theme: System (no cookie), Light or Dark. A cookie, so the server draws every page in it without a flash.
  const THEMES = { "": "System", light: "Light", dark: "Dark" };
  const ORDER = ["", "light", "dark"];
  function setTheme(t) {
    const root = document.documentElement;
    if (t) root.dataset.theme = t; else delete root.dataset.theme;
    document.cookie = "theme=" + t + "; path=/; SameSite=Strict; max-age=" + (t ? 400 * 24 * 3600 : 0);
    document.querySelectorAll("[data-theme-toggle]").forEach((b) => {
      b.title = "Theme: " + THEMES[t] + " (click to change)";
      b.setAttribute("aria-label", "Theme: " + THEMES[t]);
    });
    document.querySelectorAll("[data-theme-set]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.themeSet === t)));
  }
  document.addEventListener("click", (e) => {
    const set = e.target.closest("[data-theme-set]");
    if (set) return setTheme(set.dataset.themeSet);
    if (!e.target.closest("[data-theme-toggle]")) return;
    const now = document.documentElement.dataset.theme || "";
    setTheme(ORDER[(ORDER.indexOf(now) + 1) % ORDER.length]);
  });

  // show only the fields that fit the chosen GPU mode, busy check and model server
  const toggles = { gpu_mode: "gpuMode", gpu_vendor: "gpuVendor", drain_check: "drainCheck", server: "server" };
  function sync() {
    Object.entries(toggles).forEach(([name, key]) => {
      const sel = document.querySelector("[name=" + name + "]");
      if (!sel) return;
      document.querySelectorAll("[data-" + key.replace(/[A-Z]/g, (c) => "-" + c.toLowerCase()) + "]").forEach((el) => {
        el.hidden = !el.dataset[key].split(" ").includes(sel.value);
      });
    });
  }
  document.addEventListener("change", (e) => { if (e.target.name in toggles) sync(); });
  document.addEventListener("DOMContentLoaded", sync);
  document.addEventListener("htmx:afterSettle", sync);
})();
