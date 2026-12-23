(() => {
  "use strict";

  const API_BASE = "http://127.0.0.1:8765";
  const TIMELINE_PAGE_SIZE = 36;

  const state = {
    view: "timeline",
    mode: "search", // "search" | "ask"
    query: "",
    dateFilter: "all", // "all" | "today" | "7d" | "30d"
    dateFrom: "",
    dateTo: "",
    typeFilter: "all", // "all" | "web" | "youtube" | "pdf"
    domainFilter: "",
    tagFilter: "all",
    offset: 0,
    hasMore: false,
    capturePaused: false,
    vlmEnabled: true,
    histogramDays: [],
    ragHistory: [],
    ragStreaming: false,
    ragAbortController: null,
    reindexPollTimer: null,
    lastStats: null,
    searchImageBase64: null,
    appUpdatePollTimer: null,
    lastAppUpdateInfo: null,
  };

  // -------------------------------------------------------------------------
  // DOM References
  // -------------------------------------------------------------------------
  const $ = (id) => document.getElementById(id);

  const el = {
    navTimelineBtn: $("navTimelineBtn"),
    navSettingsBtn: $("navSettingsBtn"),
    timelineView: $("timelineView"),
    settingsView: $("settingsView"),

    backendDot: $("backendDot"),
    backendStatusText: $("backendStatusText"),
    lmStatusPill: $("lmStatusPill"),
    lmDot: $("lmDot"),
    lmStatusText: $("lmStatusText"),
    refreshCapturesBtn: $("refreshCapturesBtn"),
    togglePauseBtn: $("togglePauseBtn"),
    togglePauseLabel: $("togglePauseLabel"),

    setupBanner: $("setupBanner"),
    appUpdateBanner: $("appUpdateBanner"),
    appUpdateBannerTitle: $("appUpdateBannerTitle"),
    appUpdateBannerMsg: $("appUpdateBannerMsg"),
    appUpdateActionBtn: $("appUpdateActionBtn"),
    dismissAppUpdateBannerBtn: $("dismissAppUpdateBannerBtn"),
    openModelManagerFromBannerBtn: $("openModelManagerFromBannerBtn"),
    dismissSetupBannerBtn: $("dismissSetupBannerBtn"),
    reindexBanner: $("reindexBanner"),
    reindexBannerMsg: $("reindexBannerMsg"),
    bannerReindexBtn: $("bannerReindexBtn"),
    pendingBanner: $("pendingBanner"),
    pendingCountText: $("pendingCountText"),
    embedPendingBtn: $("embedPendingBtn"),
    vlmPendingBanner: $("vlmPendingBanner"),
    vlmPendingText: $("vlmPendingText"),
    vlmEnrichBtn: $("vlmEnrichBtn"),
    vlmDismissBtn: $("vlmDismissBtn"),
    progressBanner: $("progressBanner"),
    progressLabel: $("progressLabel"),
    progressNumbers: $("progressNumbers"),
    progressFill: $("progressFill"),
    progressSubtext: $("progressSubtext"),

    searchForm: $("searchForm"),
    searchInput: $("searchInput"),
    imageSearchBtn: $("imageSearchBtn"),
    imageSearchInput: $("imageSearchInput"),
    imageSearchPreviewStrip: $("imageSearchPreviewStrip"),
    imageSearchThumb: $("imageSearchThumb"),
    imageSearchMeta: $("imageSearchMeta"),
    clearImageSearchBtn: $("clearImageSearchBtn"),
    clearSearchBtn: $("clearSearchBtn"),
    modeSearchBtn: $("modeSearchBtn"),
    modeAskBtn: $("modeAskBtn"),
    submitSearchBtn: $("submitSearchBtn"),
    submitSearchSpinner: $("submitSearchSpinner"),
    submitSearchLabel: $("submitSearchLabel"),
    searchLoadingStrip: $("searchLoadingStrip"),
    searchLoadingLabel: $("searchLoadingLabel"),
    searchStages: $("searchStages"),

    domainFilterSelect: $("domainFilterSelect"),
    clearDomainBtn: $("clearDomainBtn"),
    typeFilters: $("typeFilters"),
    tagFilters: $("tagFilters"),
    dateFilters: $("dateFilters"),
    dateFromInput: $("dateFromInput"),
    dateToInput: $("dateToInput"),
    resetDatesBtn: $("resetDatesBtn"),
    activeDateSummary: $("activeDateSummary"),
    timebarHistogram: $("timebarHistogram"),
    timebarStartLabel: $("timebarStartLabel"),
    timebarMidLabel: $("timebarMidLabel"),
    timebarEndLabel: $("timebarEndLabel"),

    exportMdBtn: $("exportMdBtn"),
    exportJsonBtn: $("exportJsonBtn"),

    aiAnswerPanel: $("aiAnswerPanel"),
    aiModelUsed: $("aiModelUsed"),
    newRagChatBtn: $("newRagChatBtn"),
    closeAiPanelBtn: $("closeAiPanelBtn"),
    ragThread: $("ragThread"),
    aiSourcesWrap: $("aiSourcesWrap"),
    aiSourcesList: $("aiSourcesList"),
    ragFollowupForm: $("ragFollowupForm"),
    ragFollowupInput: $("ragFollowupInput"),
    ragFollowupSubmitBtn: $("ragFollowupSubmitBtn"),

    resultsSummary: $("resultsSummary"),
    resultsSpinner: $("resultsSpinner"),
    resultsMeta: $("resultsMeta"),
    resultsGrid: $("resultsGrid"),
    emptyState: $("emptyState"),
    emptyStateHint: $("emptyStateHint"),
    loadMoreBtn: $("loadMoreBtn"),

    // Stats Dashboard
    statTotalCaptures: $("statTotalCaptures"),
    statTotalChunks: $("statTotalChunks"),
    statWebCount: $("statWebCount"),
    statYtCount: $("statYtCount"),
    statVideoBreakdown: $("statVideoBreakdown"),
    statPdfCount: $("statPdfCount"),
    statTotalStorage: $("statTotalStorage"),
    segDb: $("segDb"),
    segImg: $("segImg"),
    segTxt: $("segTxt"),
    statDbSize: $("statDbSize"),
    statImagesSize: $("statImagesSize"),
    statTextSize: $("statTextSize"),
    topDomainsList: $("topDomainsList"),

    // Settings Form
    settingsForm: $("settingsForm"),
    settingStorageDir: $("settingStorageDir"),
    settingAiBackend: $("settingAiBackend"),
    openModelManagerBtn: $("openModelManagerBtn"),
    engineInlineStatus: $("engineInlineStatus"),
    settingLmUrl: $("settingLmUrl"),
    refreshModelsBtn: $("refreshModelsBtn"),
    modelsStatusNote: $("modelsStatusNote"),
    settingEmbedSelect: $("settingEmbedSelect"),
    settingEmbedManual: $("settingEmbedManual"),
    settingChatSelect: $("settingChatSelect"),
    settingChatManual: $("settingChatManual"),
    settingFastAiMode: $("settingFastAiMode"),
    settingOcrEnabled: $("settingOcrEnabled"),
    settingOcrSelect: $("settingOcrSelect"),
    settingAiStructuringEnabled: $("settingAiStructuringEnabled"),
    settingVlmEnabled: $("settingVlmEnabled"),
    settingVlmSelect: $("settingVlmSelect"),
    settingVlmManual: $("settingVlmManual"),
    settingYtInterval: $("settingYtInterval"),
    settingRetentionDays: $("settingRetentionDays"),
    settingExcludedDomains: $("settingExcludedDomains"),
    saveSettingsBtn: $("saveSettingsBtn"),
    settingsReindexBtn: $("settingsReindexBtn"),
    settingsStructureAllBtn: $("settingsStructureAllBtn"),
    settingsOcrAllBtn: $("settingsOcrAllBtn"),
    manualPurgeBtn: $("manualPurgeBtn"),
    dedupYoutubeBtn: $("dedupYoutubeBtn"),
    settingsFeedback: $("settingsFeedback"),
    appUpdateStatusNote: $("appUpdateStatusNote"),
    checkAppUpdateBtn: $("checkAppUpdateBtn"),
    settingsUpdateInstallBtn: $("settingsUpdateInstallBtn"),

    // Danger / Modals / Toast
    openResetModalBtn: $("openResetModalBtn"),
    detailModal: $("detailModal"),
    modalBackdrop: $("modalBackdrop"),
    closeModalBtn: $("closeModalBtn"),
    modalTitle: $("modalTitle"),
    modalLink: $("modalLink"),
    modalTags: $("modalTags"),
    modalBody: $("modalBody"),

    resetModal: $("resetModal"),
    resetModalBackdrop: $("resetModalBackdrop"),
    closeResetModalBtn: $("closeResetModalBtn"),
    cancelResetBtn: $("cancelResetBtn"),
    confirmResetBtn: $("confirmResetBtn"),

    modelManagerModal: $("modelManagerModal"),
    modelManagerBackdrop: $("modelManagerBackdrop"),
    closeModelManagerBtn: $("closeModelManagerBtn"),
    mmEngineStatusText: $("mmEngineStatusText"),
    mmUpdateEngineBtn: $("mmUpdateEngineBtn"),
    mmUpdateEngineVer: $("mmUpdateEngineVer"),
    mmEngineDownloadBanner: $("mmEngineDownloadBanner"),
    mmEngineDownloadLabel: $("mmEngineDownloadLabel"),
    mmEngineDownloadPct: $("mmEngineDownloadPct"),
    mmEngineDownloadFill: $("mmEngineDownloadFill"),
    mmCategoryTabs: $("mmCategoryTabs"),
    mmSelectRecommendedBtn: $("mmSelectRecommendedBtn"),
    mmClearSelectionBtn: $("mmClearSelectionBtn"),
    mmModelsGrid: $("mmModelsGrid"),
    mmSelectionSummary: $("mmSelectionSummary"),
    mmCloseFooterBtn: $("mmCloseFooterBtn"),
    mmDownloadSelectedBtn: $("mmDownloadSelectedBtn"),

    toast: $("toast"),
  };

  // -------------------------------------------------------------------------
  // Helpers
  // -------------------------------------------------------------------------
  let toastTimer = null;
  function showToast(message, durationMs = 2800) {
    if (!el.toast) return;
    el.toast.textContent = message;
    el.toast.classList.remove("hidden");
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      el.toast.classList.add("hidden");
    }, durationMs);
  }

  async function apiFetch(path, options = {}) {
    const controller = new AbortController();
    const timeoutMs = options.timeoutMs || 15000;
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const resp = await fetch(`${API_BASE}${path}`, {
        ...options,
        signal: options.signal || controller.signal,
      });
      if (!resp.ok) {
        let detail = `Erreur HTTP ${resp.status}`;
        try {
          const errJson = await resp.json();
          if (errJson && errJson.detail) detail = errJson.detail;
        } catch {
          // ignore parse failure
        }
        throw new Error(detail);
      }
      const ctype = resp.headers.get("content-type") || "";
      if (ctype.includes("application/json")) {
        return await resp.json();
      }
      return resp;
    } finally {
      clearTimeout(timer);
    }
  }

  function notifyBackgroundSettingsSync() {
    try {
      if (typeof chrome !== "undefined" && chrome.runtime && chrome.runtime.sendMessage) {
        chrome.runtime.sendMessage({ type: "SYNC_SETTINGS" }, () => {
          void chrome.runtime.lastError;
        });
      }
    } catch {
      // Ignored when opened directly on http://127.0.0.1:8765/
    }
  }

  function formatBytes(bytes) {
    const b = Math.max(0, Number(bytes) || 0);
    if (b < 1024) return `${b} o`;
    if (b < 1024 * 1024) return `${(b / 1024).toFixed(1)} Ko`;
    if (b < 1024 * 1024 * 1024) return `${(b / (1024 * 1024)).toFixed(2)} Mo`;
    return `${(b / (1024 * 1024 * 1024)).toFixed(2)} Go`;
  }

  function formatTimestampSec(sec) {
    const total = Math.max(0, Math.floor(Number(sec) || 0));
    const h = Math.floor(total / 3600);
    const m = Math.floor((total % 3600) / 60);
    const s = total % 60;
    if (h > 0) {
      return `${h}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
    }
    return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  }

  function formatRelativeDate(isoStr) {
    if (!isoStr) return "";
    const d = new Date(isoStr);
    if (Number.isNaN(d.getTime())) return isoStr;
    const diffSec = Math.floor((Date.now() - d.getTime()) / 1000);
    if (diffSec < 60 && diffSec >= 0) return "À l'instant";
    if (diffSec < 3600 && diffSec >= 0) return `Il y a ${Math.floor(diffSec / 60)} min`;
    if (diffSec < 86400 && diffSec >= 0) {
      return d.toLocaleTimeString("fr-FR", { hour: "2-digit", minute: "2-digit" });
    }
    return d.toLocaleDateString("fr-FR", {
      day: "2-digit",
      month: "short",
      hour: "2-digit",
      minute: "2-digit",
    });
  }

  function formatShortDate(isoDay) {
    if (!isoDay) return "";
    const parts = isoDay.split("-");
    if (parts.length !== 3) return isoDay;
    return `${parts[2]}/${parts[1]}/${parts[0]}`;
  }

  function getActiveDateSummary() {
    if (state.dateFrom && state.dateTo) {
      if (state.dateFrom === state.dateTo) {
        return formatShortDate(state.dateFrom);
      }
      return `${formatShortDate(state.dateFrom)} → ${formatShortDate(state.dateTo)}`;
    }
    if (state.dateFrom) return `Depuis le ${formatShortDate(state.dateFrom)}`;
    if (state.dateTo) return `Jusqu'au ${formatShortDate(state.dateTo)}`;
    if (state.dateFilter === "today") return "Aujourd'hui";
    if (state.dateFilter === "7d") return "7 derniers jours";
    if (state.dateFilter === "30d") return "30 derniers jours";
    return "Tout l'historique";
  }

  function buildFilterQueryParams() {
    const params = new URLSearchParams();
    params.set("date_filter", state.dateFilter || "all");
    params.set("type_filter", state.typeFilter || "all");
    if (state.domainFilter) params.set("domain_filter", state.domainFilter);
    if (state.tagFilter && state.tagFilter !== "all") params.set("tag_filter", state.tagFilter);
    if (state.dateFrom) params.set("date_from", state.dateFrom);
    if (state.dateTo) params.set("date_to", state.dateTo);
    return params;
  }

  function stripThinkTags(text) {
    return (text || "").replace(/<think>[\s\S]*?<\/think>/gi, "").trimStart();
  }

  function createSvgIcon(pathD, extraAttr = "") {
    return `<svg class="icon-xs" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" ${extraAttr}>${pathD}</svg>`;
  }

  // -------------------------------------------------------------------------
  // Status, Health & Stats Dashboard
  // -------------------------------------------------------------------------
  function renderDomainDropdown(topDomains) {
    const select = el.domainFilterSelect;
    if (!select) return;
    const current = state.domainFilter || "";
    const options = [{ domain: "", label: "Tous les sites" }];
    const seen = new Set([""]);

    (topDomains || []).forEach((entry) => {
      const dom = typeof entry === "string" ? entry : entry.domain;
      const cnt = typeof entry === "object" && entry.count ? ` (${entry.count})` : "";
      if (dom && !seen.has(dom)) {
        seen.add(dom);
        options.push({ domain: dom, label: `${dom}${cnt}` });
      }
    });

    if (current && !seen.has(current)) {
      options.push({ domain: current, label: current });
    }

    select.innerHTML = "";
    options.forEach((opt) => {
      const o = document.createElement("option");
      o.value = opt.domain;
      o.textContent = opt.label;
      if (opt.domain === current) o.selected = true;
      select.appendChild(o);
    });

    el.clearDomainBtn.classList.toggle("hidden", !current);
  }

  function renderTagChips(tagCounts) {
    if (!el.tagFilters || !tagCounts) return;
    const buttons = el.tagFilters.querySelectorAll(".chip[data-tag]");
    buttons.forEach((btn) => {
      const tag = btn.dataset.tag;
      if (tag === "all") return;
      const count = Number(tagCounts[tag] || 0);
      btn.textContent = count > 0 ? `${tag} (${count})` : tag;
    });
  }

  function renderStatsDashboard(stats) {
    if (!stats) return;
    state.lastStats = stats;

    el.statTotalCaptures.textContent = String(stats.total_captures || 0);
    el.statTotalChunks.textContent = `${stats.total_chunks || 0} chunks indexés`;

    const srcCounts = stats.source_counts || {};
    const ytCount = Number(srcCounts.youtube || 0);
    const socialVideoCount = Number(srcCounts.video || 0);
    el.statWebCount.textContent = String(srcCounts.web || 0);
    el.statYtCount.textContent = String(ytCount + socialVideoCount);
    if (el.statVideoBreakdown) {
      el.statVideoBreakdown.textContent = `${ytCount} YouTube · ${socialVideoCount} Réseaux/Web`;
    }
    el.statPdfCount.textContent = String(srcCounts.pdf || 0);

    const dbBytes = Number(stats.db_size_bytes || 0);
    const imgBytes = Number(stats.images_bytes || 0);
    const txtBytes = Number(stats.text_bytes || 0);
    const totalBytes = Math.max(1, dbBytes + imgBytes + txtBytes);

    el.statTotalStorage.textContent = formatBytes(dbBytes + imgBytes + txtBytes);
    el.statDbSize.textContent = formatBytes(dbBytes);
    el.statImagesSize.textContent = formatBytes(imgBytes);
    el.statTextSize.textContent = formatBytes(txtBytes);

    el.segDb.style.width = `${Math.max(4, Math.round((dbBytes / totalBytes) * 100))}%`;
    el.segImg.style.width = `${Math.max(4, Math.round((imgBytes / totalBytes) * 100))}%`;
    el.segTxt.style.width = `${Math.max(4, Math.round((txtBytes / totalBytes) * 100))}%`;

    renderDomainDropdown(stats.top_domains || []);
    renderTagChips(stats.tag_counts || {});

    el.topDomainsList.innerHTML = "";
    const domains = stats.top_domains || [];
    if (!domains.length) {
      const empty = document.createElement("span");
      empty.className = "muted-small";
      empty.textContent = "Aucun domaine capturé pour le moment.";
      el.topDomainsList.appendChild(empty);
      return;
    }

    domains.slice(0, 8).forEach((d) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "domain-stat-pill";
      btn.innerHTML = `<strong>${escapeHtml(d.domain)}</strong><span>${d.count}</span>`;
      btn.addEventListener("click", () => {
        applyDomainFilter(d.domain);
        switchView("timeline");
      });
      el.topDomainsList.appendChild(btn);
    });
  }

  function updatePauseButtonUi(paused) {
    state.capturePaused = Boolean(paused);
    el.togglePauseBtn.classList.toggle("btn-paused", state.capturePaused);
    el.togglePauseLabel.textContent = state.capturePaused
      ? "Capture en pause (Reprendre)"
      : "Pause capture";
  }

  function updateBannersFromHealth(health) {
    const stats = health.stats || {};
    const cfg = health.config || {};
    state.vlmEnabled = Boolean(cfg.vlm_enabled);

    if (stats.needs_reindex) {
      const stored = stats.dominant_stored_model || "aucun";
      el.reindexBannerMsg.textContent = `Base actuelle : "${stored}" → Actif : "${stats.active_embedding_model}".`;
      el.reindexBanner.classList.remove("hidden");
    } else {
      el.reindexBanner.classList.add("hidden");
    }

    const pending = Number(stats.pending_count || 0);
    if (pending > 0) {
      el.pendingCountText.textContent = `${pending} capture(s) en attente d'indexation vectorielle.`;
      el.pendingBanner.classList.remove("hidden");
    } else {
      el.pendingBanner.classList.add("hidden");
    }

    const vlmPending = Number(stats.vlm_pending_count || 0);
    if (state.vlmEnabled && vlmPending > 0) {
      el.vlmPendingText.textContent = `${vlmPending} capture(s) visuelle(s) sans description VLM.`;
      el.vlmPendingBanner.classList.remove("hidden");
    } else {
      el.vlmPendingBanner.classList.add("hidden");
    }

    if (health.reindex && health.reindex.running) {
      showReindexProgress(health.reindex);
      startReindexPolling();
    }
  }

  async function refreshHealth() {
    try {
      const data = await apiFetch("/api/health");
      el.backendDot.className = "dot online";
      el.backendStatusText.textContent = "Backend : Connecté";

      const lmConnected = Boolean(data.lmstudio && data.lmstudio.connected);
      const aiStatus = data.ai_status || {};
      const activeBackend = aiStatus.active_backend || (lmConnected ? "lmstudio" : "none");
      const anyConnected = Boolean(aiStatus.connected || lmConnected);

      el.lmDot.className = `dot ${anyConnected ? "online" : "offline"}`;
      if (activeBackend === "builtin") {
        el.lmStatusText.textContent = "Moteur intégré : Prêt";
      } else if (activeBackend === "lmstudio" || lmConnected) {
        el.lmStatusText.textContent = "LM Studio : Actif";
      } else {
        el.lmStatusText.textContent = "IA : Configurer";
      }

      if (el.setupBanner) {
        const setupDismissed = sessionStorage.getItem("flashback_setup_banner_hidden") === "1";
        el.setupBanner.classList.toggle("hidden", !aiStatus.needs_setup || setupDismissed);
      }

      if (el.engineInlineStatus && data.local_engine) {
        const le = data.local_engine;
        const cnts = le.installed_counts || {};
        const totalLocal =
          typeof le.unique_installed === "number"
            ? le.unique_installed
            : (cnts.embedding || 0) + (cnts.chat || 0) + (cnts.vlm || 0);
        el.engineInlineStatus.textContent =
          totalLocal > 0
            ? `${totalLocal} modèle(s) local(aux) installé(s) · Moteur ${le.engine_installed ? "prêt" : "en attente"}`
            : "Aucun modèle local installé pour l'instant (LM Studio ou téléchargement 1-clic disponible).";
      }

      if (data.config) {
        updatePauseButtonUi(data.config.capture_paused);
        if (el.settingAiBackend && state.view !== "settings") {
          const mode = data.config.ai_backend;
          el.settingAiBackend.value = ["auto", "builtin", "lmstudio"].includes(mode) ? mode : "auto";
        }
      }
      if (data.stats) {
        renderStatsDashboard(data.stats);
      }
      updateBannersFromHealth(data);
      return data;
    } catch {
      el.backendDot.className = "dot offline";
      el.backendStatusText.textContent = "Backend : Hors ligne";
      el.lmDot.className = "dot offline";
      el.lmStatusText.textContent = "LM Studio : —";
      return null;
    }
  }

  // -------------------------------------------------------------------------
  // Interactive Timebar (30-day histogram + date pickers)
  // -------------------------------------------------------------------------
  function updateDateFilterUi() {
    el.activeDateSummary.textContent = getActiveDateSummary();
    const hasCustomRange = Boolean(state.dateFrom || state.dateTo);
    el.resetDatesBtn.classList.toggle("hidden", !hasCustomRange && state.dateFilter === "all");

    el.dateFilters.querySelectorAll(".chip[data-date]").forEach((btn) => {
      const active = !hasCustomRange && btn.dataset.date === state.dateFilter;
      btn.classList.toggle("active", active);
    });

    if (el.dateFromInput.value !== (state.dateFrom || "")) {
      el.dateFromInput.value = state.dateFrom || "";
    }
    if (el.dateToInput.value !== (state.dateTo || "")) {
      el.dateToInput.value = state.dateTo || "";
    }
    renderTimebarBars();
  }

  function renderTimebarBars() {
    const container = el.timebarHistogram;
    if (!container) return;
    const days = state.histogramDays || [];
    container.innerHTML = "";

    if (!days.length) {
      container.style.gridTemplateColumns = "1fr";
      const placeholder = document.createElement("span");
      placeholder.className = "muted-small";
      placeholder.style.alignSelf = "center";
      placeholder.textContent = "Aucune donnée journalière sur les 30 derniers jours.";
      container.appendChild(placeholder);
      return;
    }

    container.style.gridTemplateColumns = `repeat(${days.length}, minmax(0, 1fr))`;
    const maxCount = Math.max(1, ...days.map((d) => Number(d.count || 0)));

    days.forEach((entry) => {
      const dayStr = entry.date;
      const count = Number(entry.count || 0);
      const pct = count === 0 ? 8 : Math.max(16, Math.round((count / maxCount) * 100));

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "timebar-bar";
      if (count > 0) btn.classList.add("has-data");

      const isSelected =
        (state.dateFrom && state.dateTo && dayStr >= state.dateFrom && dayStr <= state.dateTo) ||
        (state.dateFrom && !state.dateTo && dayStr >= state.dateFrom) ||
        (!state.dateFrom && state.dateTo && dayStr <= state.dateTo);
      if (isSelected) btn.classList.add("is-selected");

      btn.title = `${formatShortDate(dayStr)} : ${count} capture(s)`;
      btn.setAttribute("aria-label", `${formatShortDate(dayStr)}, ${count} capture(s)`);

      const fill = document.createElement("span");
      fill.className = "timebar-bar-fill";
      fill.style.height = `${pct}%`;
      btn.appendChild(fill);

      btn.addEventListener("click", () => {
        if (state.dateFrom === dayStr && state.dateTo === dayStr) {
          state.dateFrom = "";
          state.dateTo = "";
          state.dateFilter = "all";
        } else {
          state.dateFrom = dayStr;
          state.dateTo = dayStr;
          state.dateFilter = "all";
        }
        updateDateFilterUi();
        runCurrentViewQuery();
      });

      container.appendChild(btn);
    });

    el.timebarStartLabel.textContent = formatShortDate(days[0].date);
    el.timebarMidLabel.textContent = formatShortDate(days[Math.floor(days.length / 2)].date);
    el.timebarEndLabel.textContent = formatShortDate(days[days.length - 1].date);
  }

  async function refreshHistogram() {
    try {
      const params = new URLSearchParams();
      params.set("days", "30");
      params.set("type_filter", state.typeFilter || "all");
      if (state.domainFilter) params.set("domain_filter", state.domainFilter);
      if (state.tagFilter && state.tagFilter !== "all") params.set("tag_filter", state.tagFilter);

      const data = await apiFetch(`/api/timeline/histogram?${params.toString()}`);
      const rawList = data.days || data.buckets || data.histogram || [];
      state.histogramDays = Array.isArray(rawList) ? rawList : [];
      renderTimebarBars();
    } catch {
      state.histogramDays = [];
      renderTimebarBars();
    }
  }

  // -------------------------------------------------------------------------
  // Timeline & Search Execution
  // -------------------------------------------------------------------------
  function applyDomainFilter(domain) {
    state.domainFilter = (domain || "").trim();
    if (el.domainFilterSelect) {
      renderDomainDropdown((state.lastStats && state.lastStats.top_domains) || []);
    }
    refreshHistogram();
    runCurrentViewQuery();
  }

  function applyTagFilter(tag) {
    state.tagFilter = tag || "all";
    el.tagFilters.querySelectorAll(".chip[data-tag]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.tag === state.tagFilter);
    });
    refreshHistogram();
    runCurrentViewQuery();
  }

  async function loadTimeline(append = false) {
    if (!append) {
      state.offset = 0;
    }
    const params = buildFilterQueryParams();
    params.set("offset", String(state.offset));
    params.set("limit", String(TIMELINE_PAGE_SIZE));

    try {
      const data = await apiFetch(`/api/timeline?${params.toString()}`);
      const items = data.results || [];
      state.hasMore = items.length >= TIMELINE_PAGE_SIZE;
      renderResults(items, { append, isSearch: false });
      el.resultsSummary.textContent =
        items.length === 0 && !append
          ? "Aucune capture pour ces filtres"
          : `Frise chronologique (${append ? el.resultsGrid.children.length : items.length} affichée(s))`;
      el.resultsMeta.textContent = getActiveDateSummary();
    } catch (err) {
      if (!append) renderEmptyOnError(err.message);
    }
  }

  function renderSearchSkeletons(count = 6) {
    el.emptyState.classList.add("hidden");
    el.loadMoreBtn.classList.add("hidden");
    el.resultsGrid.innerHTML = "";
    const frag = document.createDocumentFragment();
    for (let i = 0; i < count; i += 1) {
      const sk = document.createElement("div");
      sk.className = "skeleton-card";
      sk.setAttribute("aria-hidden", "true");
      sk.innerHTML = `
        <div class="skeleton-thumb skeleton-shimmer"></div>
        <div class="skeleton-body">
          <div class="skeleton-line w-40 skeleton-shimmer"></div>
          <div class="skeleton-line w-85 skeleton-shimmer"></div>
          <div class="skeleton-line w-100 skeleton-shimmer"></div>
          <div class="skeleton-line w-65 skeleton-shimmer"></div>
        </div>
      `;
      frag.appendChild(sk);
    }
    el.resultsGrid.appendChild(frag);
  }

  const SEARCH_STAGE_DEFS = [
    { id: "sending", label: "Envoi de la demande" },
    { id: "embedding", label: "Vectorisation" },
    { id: "matching", label: "Traitement & affinage" },
    { id: "done", label: "Résultats" },
  ];

  const ASK_STAGE_DEFS = [
    { id: "sending", label: "Envoi de la demande" },
    { id: "searching", label: "Traitement & sources" },
    { id: "thinking", label: "Réflexion" },
    { id: "generating", label: "Synthèse" },
  ];

  const SEARCH_STEP_INDEX = {
    sending: 0,
    embedding: 1,
    matching: 2,
    expanding: 2,
    done: 3,
  };

  const ASK_STEP_INDEX = {
    sending: 0,
    searching: 1,
    embedding: 1,
    matching: 1,
    expanding: 1,
    reranking: 1,
    thinking: 2,
    generating: 3,
    done: 4,
  };

  let activeStageDefs = SEARCH_STAGE_DEFS;
  let activeStageStepMap = SEARCH_STEP_INDEX;

  function renderStagePills(currentIndex) {
    if (!el.searchStages) return;
    el.searchStages.innerHTML = "";
    activeStageDefs.forEach((st, idx) => {
      const li = document.createElement("li");
      li.className = "stage-item";
      if (idx < currentIndex) {
        li.classList.add("is-done");
      } else if (idx === currentIndex) {
        li.classList.add("is-active");
      }
      const dot = document.createElement("span");
      dot.className = "stage-dot";
      dot.setAttribute("aria-hidden", "true");
      const txt = document.createElement("span");
      txt.textContent = st.label;
      li.appendChild(dot);
      li.appendChild(txt);
      el.searchStages.appendChild(li);
    });
  }

  function advanceSearchStage(stepKey, captionText) {
    const idx = Object.prototype.hasOwnProperty.call(activeStageStepMap, stepKey)
      ? activeStageStepMap[stepKey]
      : 0;
    renderStagePills(idx);
    if (captionText && el.searchLoadingLabel) {
      el.searchLoadingLabel.textContent = captionText;
    }
  }

  function setSearchLoading(active, { mode = "search", buttonText, loadingText, showSkeletons = false } = {}) {
    if (el.searchLoadingStrip) {
      el.searchLoadingStrip.classList.toggle("hidden", !active);
    }
    if (el.resultsSpinner) {
      el.resultsSpinner.classList.toggle("hidden", !active);
    }
    if (el.submitSearchSpinner) {
      el.submitSearchSpinner.classList.toggle("hidden", !active);
    }
    if (el.submitSearchBtn) {
      el.submitSearchBtn.disabled = active;
    }
    if (el.submitSearchLabel) {
      el.submitSearchLabel.textContent = active
        ? buttonText || "Recherche..."
        : state.mode === "ask"
          ? "Demander à l'IA"
          : "Rechercher";
    }
    if (active) {
      activeStageDefs = mode === "ask" ? ASK_STAGE_DEFS : SEARCH_STAGE_DEFS;
      activeStageStepMap = mode === "ask" ? ASK_STEP_INDEX : SEARCH_STEP_INDEX;
      advanceSearchStage("sending", loadingText || "Envoi de la demande...");
    }
    if (active && showSkeletons) {
      renderSearchSkeletons(6);
    }
  }

  async function readSseStream(resp, onEvent) {
    const reader = resp.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const events = buffer.split("\n\n");
      buffer = events.pop() || "";

      for (const evt of events) {
        const lines = evt.split("\n").filter((l) => l.startsWith("data:"));
        for (const line of lines) {
          const rawJson = line.slice(5).trim();
          if (!rawJson) continue;
          try {
            const msg = JSON.parse(rawJson);
            onEvent(msg);
          } catch {
            // ignore malformed JSON chunk
          }
        }
      }
    }
  }

  function applySearchResponse(data, query) {
    if (data.active_domain && data.active_domain !== state.domainFilter) {
      state.domainFilter = data.active_domain;
      renderDomainDropdown((state.lastStats && state.lastStats.top_domains) || []);
    }

    const items = data.results || [];
    state.hasMore = false;
    renderResults(items, { append: false, isSearch: true });
    el.resultsSummary.textContent = `${items.length} résultat(s) pour « ${query} »`;
    const metaParts = [];
    if (data.active_domain) metaParts.push(`site:${data.active_domain}`);
    metaParts.push(data.lmstudio_online ? "Sémantique + Mots-clés" : "Mots-clés (LM Studio inactif)");
    el.resultsMeta.textContent = metaParts.join(" · ");
  }

  async function executeQuickSearch() {
    const query = (state.query || "").trim();
    const hasFilterOnly =
      !query &&
      (state.domainFilter ||
        state.tagFilter !== "all" ||
        state.typeFilter !== "all" ||
        state.dateFilter !== "all" ||
        state.dateFrom ||
        state.dateTo);

    if (!query && !hasFilterOnly) {
      await loadTimeline(false);
      return;
    }

    if (!query && hasFilterOnly) {
      await loadTimeline(false);
      return;
    }

    el.resultsSummary.textContent = "Recherche hybride en cours...";
    el.resultsMeta.textContent = "";
    setSearchLoading(true, {
      mode: "search",
      buttonText: "Recherche...",
      loadingText: `Envoi de la demande pour « ${query} »...`,
      showSkeletons: true,
    });

    const reqBody = JSON.stringify({
      query,
      date_filter: state.dateFilter,
      type_filter: state.typeFilter,
      domain_filter: state.domainFilter,
      tag_filter: state.tagFilter,
      date_from: state.dateFrom || null,
      date_to: state.dateTo || null,
      limit: 40,
      multilingual: true,
    });

    try {
      const streamResp = await fetch(`${API_BASE}/api/search/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: reqBody,
      });

      if (streamResp.ok && streamResp.body && (streamResp.headers.get("content-type") || "").includes("text/event-stream")) {
        let finalData = null;
        await readSseStream(streamResp, (msg) => {
          if (msg.type === "stage") {
            advanceSearchStage(msg.step, msg.label);
          } else if (msg.type === "results" && msg.data) {
            finalData = msg.data;
          } else if (msg.type === "error") {
            throw new Error(msg.detail || "Erreur pendant la recherche.");
          }
        });
        if (finalData) {
          applySearchResponse(finalData, query);
        }
      } else {
        advanceSearchStage("matching", "Traitement & recherche hybride...");
        const data = await apiFetch("/api/search", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          timeoutMs: 30000,
          body: reqBody,
        });
        advanceSearchStage("done", "Résultats prêts");
        applySearchResponse(data, query);
      }
    } catch (err) {
      renderEmptyOnError(err.message);
    } finally {
      setSearchLoading(false);
    }
  }

  function clearImageSearch({ reloadTimeline = false } = {}) {
    state.searchImageBase64 = null;
    if (el.imageSearchInput) el.imageSearchInput.value = "";
    el.imageSearchPreviewStrip?.classList.add("hidden");
    if (reloadTimeline && !state.query.trim()) {
      loadTimeline(false);
    }
  }

  function handleImageFileForSearch(file) {
    if (!file || !file.type || !file.type.startsWith("image/")) {
      showToast("Veuillez sélectionner un fichier image valide.");
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      const rawUrl = typeof reader.result === "string" ? reader.result : "";
      if (!rawUrl) return;
      const img = new Image();
      img.onload = () => {
        const maxDim = 640;
        let w = img.naturalWidth || img.width;
        let h = img.naturalHeight || img.height;
        if (w > maxDim || h > maxDim) {
          const ratio = Math.min(maxDim / w, maxDim / h);
          w = Math.max(1, Math.round(w * ratio));
          h = Math.max(1, Math.round(h * ratio));
        }
        try {
          const canvas = document.createElement("canvas");
          canvas.width = w;
          canvas.height = h;
          const ctx = canvas.getContext("2d");
          ctx.fillStyle = "#ffffff";
          ctx.fillRect(0, 0, w, h);
          ctx.drawImage(img, 0, 0, w, h);
          executeImageSearch(canvas.toDataURL("image/jpeg", 0.8));
        } catch {
          executeImageSearch(rawUrl);
        }
      };
      img.onerror = () => executeImageSearch(rawUrl);
      img.src = rawUrl;
    };
    reader.readAsDataURL(file);
  }

  async function executeImageSearch(imageDataUrl) {
    state.searchImageBase64 = imageDataUrl;
    if (el.imageSearchThumb) el.imageSearchThumb.src = imageDataUrl;
    if (el.imageSearchMeta) {
      el.imageSearchMeta.textContent = "Analyse globale par l'IA (sujet, contexte, mots-clés et OCR)...";
    }
    el.imageSearchPreviewStrip?.classList.remove("hidden");

    el.resultsSummary.textContent = "Analyse sémantique de l'image en cours...";
    el.resultsMeta.textContent = "";
    setSearchLoading(true, {
      mode: "search",
      buttonText: "Analyse...",
      loadingText: "Compréhension de l'image (VLM) & recherche sémantique...",
      showSkeletons: true,
    });

    try {
      const data = await apiFetch("/api/search/image", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        timeoutMs: 90000,
        body: JSON.stringify({
          image_base64: imageDataUrl,
          date_filter: state.dateFilter,
          type_filter: state.typeFilter,
          domain_filter: state.domainFilter,
          tag_filter: state.tagFilter,
          date_from: state.dateFrom || null,
          date_to: state.dateTo || null,
          limit: 40,
        }),
      });
      const items = data.results || [];
      state.hasMore = false;
      renderResults(items, { append: false, isSearch: true });
      el.resultsSummary.textContent = `${items.length} correspondance(s) trouvée(s)`;
      const vlmCtx = (data.vlm_context || "").trim();
      const vlmKws = Array.isArray(data.vlm_keywords) ? data.vlm_keywords.slice(0, 6) : [];
      const ocrPreview = (data.ocr_text || "").replace(/\s+/g, " ").trim();
      const metaTags = [];
      if (vlmCtx || vlmKws.length) metaTags.push("Analyse VLM + Sémantique");
      if (ocrPreview) metaTags.push("OCR");
      if (!metaTags.length) metaTags.push("Similarité visuelle");
      el.resultsMeta.textContent = metaTags.join(" · ");

      if (el.imageSearchMeta) {
        const parts = [];
        if (vlmCtx) parts.push(`Contexte : ${vlmCtx}`);
        if (vlmKws.length) parts.push(`Mots-clés : ${vlmKws.join(", ")}`);
        if (ocrPreview) {
          parts.push(`Texte lu : « ${ocrPreview.slice(0, 60)}${ocrPreview.length > 60 ? "…" : ""} »`);
        }
        el.imageSearchMeta.textContent =
          parts.length > 0 ? parts.join(" · ") : "Classement par ressemblance visuelle";
      }
    } catch (err) {
      renderEmptyOnError(err.message);
    } finally {
      setSearchLoading(false);
    }
  }

  function runCurrentViewQuery() {
    if (state.searchImageBase64) {
      executeImageSearch(state.searchImageBase64);
    } else if (state.mode === "ask" && state.query.trim()) {
      executeQuickSearch();
    } else if (state.query.trim()) {
      executeQuickSearch();
    } else {
      loadTimeline(false);
    }
  }

  // -------------------------------------------------------------------------
  // Multi-Turn AI RAG Chat
  // -------------------------------------------------------------------------
  function appendRagMessageNode(role, text = "") {
    const node = document.createElement("div");
    node.className = `rag-msg rag-msg-${role}`;
    node.textContent = text;
    el.ragThread.appendChild(node);
    el.ragThread.scrollTop = el.ragThread.scrollHeight;
    return node;
  }

  function renderRagSources(sources) {
    el.aiSourcesList.innerHTML = "";
    if (!sources || !sources.length) {
      el.aiSourcesWrap.classList.add("hidden");
      return;
    }
    el.aiSourcesWrap.classList.remove("hidden");
    sources.forEach((src, i) => {
      const a = document.createElement("a");
      a.className = "source-pill";
      a.href = src.deep_link || src.url || "#";
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      const ts =
        src.timestamp_sec !== null && src.timestamp_sec !== undefined
          ? ` (${formatTimestampSec(src.timestamp_sec)})`
          : "";
      a.textContent = `[${i + 1}] ${src.title || src.url}${ts}`;
      el.aiSourcesList.appendChild(a);
    });
  }

  function resetRagConversation({ hidePanel = false } = {}) {
    if (state.ragAbortController) {
      state.ragAbortController.abort();
      state.ragAbortController = null;
    }
    state.ragHistory = [];
    el.ragThread.innerHTML = "";
    el.aiSourcesList.innerHTML = "";
    el.aiSourcesWrap.classList.add("hidden");
    el.aiModelUsed.textContent = "";
    if (hidePanel) {
      el.aiAnswerPanel.classList.add("hidden");
    }
  }

  async function askAiQuestion(questionText, { isFollowup = false } = {}) {
    const q = (questionText || "").trim();
    if (!q) {
      showToast("Entrez une question pour l'assistant IA.");
      return;
    }

    if (state.ragStreaming && state.ragAbortController) {
      state.ragAbortController.abort();
    }

    if (!isFollowup) {
      state.ragHistory = [];
      el.ragThread.innerHTML = "";
    }

    const setRagThinkingText = (txt) => {
      assistantNode.innerHTML = `<span class="rag-thinking"><span>${escapeHtml(txt)}</span><span class="typing-dots" aria-hidden="true"><i></i><i></i><i></i></span></span>`;
    };

    el.aiAnswerPanel.classList.remove("hidden");
    appendRagMessageNode("user", q);
    const assistantNode = appendRagMessageNode("assistant", "");
    setRagThinkingText("Envoi de la demande...");

    const controller = new AbortController();
    state.ragAbortController = controller;
    state.ragStreaming = true;
    el.ragFollowupSubmitBtn.disabled = true;
    setSearchLoading(true, {
      mode: "ask",
      buttonText: "Analyse IA...",
      loadingText: "Envoi de la demande au moteur local...",
      showSkeletons: !isFollowup,
    });

    const historySnapshot = state.ragHistory.slice(-6);
    let rawAnswer = "";
    let sourcesShown = [];
    let hasError = false;

    try {
      const resp = await fetch(`${API_BASE}/api/ask/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          question: q,
          date_filter: state.dateFilter,
          type_filter: state.typeFilter,
          domain_filter: state.domainFilter,
          tag_filter: state.tagFilter,
          date_from: state.dateFrom || null,
          date_to: state.dateTo || null,
          history: historySnapshot,
        }),
      });

      if (!resp.ok || !resp.body) {
        let detail = `Erreur HTTP ${resp.status}`;
        try {
          const errJson = await resp.json();
          if (errJson && errJson.detail) detail = errJson.detail;
        } catch {
          // ignore
        }
        throw new Error(detail);
      }

      await readSseStream(resp, (msg) => {
        if (msg.type === "stage") {
          advanceSearchStage(msg.step, msg.label);
          if (!rawAnswer) {
            setRagThinkingText(msg.label || "Traitement...");
          }
        } else if (msg.type === "sources") {
          sourcesShown = msg.sources || [];
          if (msg.model_used) el.aiModelUsed.textContent = msg.model_used;
          renderRagSources(sourcesShown);
          if (sourcesShown.length > 0 && !rawAnswer) {
            setRagThinkingText("Réflexion & synthèse...");
          }
          if (!isFollowup) {
            renderResults(sourcesShown, { append: false, isSearch: true });
            el.resultsSummary.textContent = `${sourcesShown.length} source(s) analysée(s) par l'IA`;
          }
        } else if (msg.type === "token") {
          rawAnswer += msg.text || "";
          const visible = stripThinkTags(rawAnswer);
          if (visible) {
            assistantNode.textContent = visible;
          } else {
            setRagThinkingText("Réflexion...");
          }
          el.ragThread.scrollTop = el.ragThread.scrollHeight;
        } else if (msg.type === "error") {
          hasError = true;
          assistantNode.textContent = msg.detail || "Erreur pendant la génération.";
        }
      });

      const cleanFinal = stripThinkTags(rawAnswer).trim();
      if (cleanFinal) {
        assistantNode.textContent = cleanFinal;
        state.ragHistory.push({ role: "user", content: q });
        state.ragHistory.push({ role: "assistant", content: cleanFinal });
      } else if (!hasError && !sourcesShown.length && !historySnapshot.length) {
        assistantNode.textContent = "Aucun souvenir pertinent trouvé dans votre historique local.";
      }
    } catch (err) {
      if (err.name !== "AbortError") {
        assistantNode.textContent = `Erreur IA : ${err.message}`;
        if (!isFollowup && !sourcesShown.length) {
          loadTimeline(false);
        }
      }
    } finally {
      state.ragStreaming = false;
      el.ragFollowupSubmitBtn.disabled = false;
      setSearchLoading(false);
    }
  }

  // -------------------------------------------------------------------------
  // Cards Rendering & Per-Card Actions
  // -------------------------------------------------------------------------
  function escapeHtml(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function buildCardElement(item, isSearch) {
    const card = document.createElement("article");
    card.className = "capture-card";
    card.dataset.captureId = String(item.capture_id || item.id);

    const captureId = item.capture_id || item.id;
    const targetUrl = item.deep_link || item.url || "#";
    const sourceType = item.source_type || "web";
    const isYt = sourceType.startsWith("youtube");
    const isSocialVideo = sourceType === "video";
    const isPdf = sourceType === "pdf";

    let badgeClass = "badge-web";
    let badgeText = "Web";
    if (isYt) {
      badgeClass = "badge-youtube";
      const ts =
        item.timestamp_sec !== null && item.timestamp_sec !== undefined
          ? ` · ${formatTimestampSec(item.timestamp_sec)}`
          : "";
      badgeText = `YouTube${ts}`;
    } else if (isSocialVideo) {
      badgeClass = "badge-video";
      badgeText = "Vidéo";
    } else if (isPdf) {
      badgeClass = "badge-pdf";
      badgeText = "PDF";
    }

    const vlmDone = Boolean(item.vlm_done) || String(item.snippet || "").includes("[Description visuelle]");
    const imgSrc = item.image_path ? `${API_BASE}/api/images/${encodeURIComponent(item.image_path)}` : "";

    const thumbHtml = imgSrc
      ? `<img class="card-thumb" src="${imgSrc}" alt="" loading="lazy" />`
      : `<div class="card-thumb-fallback">${createSvgIcon(
          '<rect x="3" y="3" width="18" height="18" rx="2" /><circle cx="8.5" cy="8.5" r="1.5" /><polyline points="21 15 16 10 5 21" />',
          'style="width:32px;height:32px;"'
        )}</div>`;

    const tags = Array.isArray(item.tags) ? item.tags.slice(0, 3) : [];
    const tagsHtml = tags
      .map(
        (t) =>
          `<button type="button" class="tag-pill" data-card-tag="${escapeHtml(t)}">${escapeHtml(t)}</button>`
      )
      .join("");

    const scoreHtml =
      isSearch && typeof item.score === "number"
        ? `<span class="card-score tabular-nums">Pertinence ${Math.min(100, Math.round(item.score * 100))}%</span>`
        : "";

    card.innerHTML = `
      <a class="card-thumb-wrap" href="${escapeHtml(targetUrl)}" target="_blank" rel="noopener noreferrer" tabindex="-1">
        ${thumbHtml}
        <div class="card-thumb-overlays">
          <span class="badge ${badgeClass}">${escapeHtml(badgeText)}</span>
          ${vlmDone ? '<span class="badge badge-vlm" data-vlm-badge>Vision IA</span>' : '<span class="badge badge-vlm hidden" data-vlm-badge>Vision IA</span>'}
        </div>
      </a>
      <div class="card-body">
        <div class="card-meta-top">
          <button type="button" class="card-domain-btn" title="Filtrer par ${escapeHtml(item.domain || "")}">${escapeHtml(item.domain || "")}</button>
          <span class="tabular-nums">${escapeHtml(formatRelativeDate(item.created_at))}</span>
        </div>
        <h3 class="card-title">
          <a href="${escapeHtml(targetUrl)}" target="_blank" rel="noopener noreferrer">${escapeHtml(item.title || targetUrl)}</a>
        </h3>
        ${tagsHtml ? `<div class="card-tags">${tagsHtml}</div>` : ""}
        <p class="card-snippet">${escapeHtml(item.snippet || item.chunk_text || "")}</p>
        ${scoreHtml}
      </div>
      <div class="card-footer">
        <div class="card-footer-left">
          <a class="btn btn-outline btn-xs" href="${escapeHtml(targetUrl)}" target="_blank" rel="noopener noreferrer">
            ${createSvgIcon('<path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6" /><polyline points="15 3 21 3 21 9" /><line x1="10" y1="14" x2="21" y2="3" />')}
            <span>Ouvrir</span>
          </a>
          <button type="button" class="btn btn-ghost btn-xs" data-action="detail" title="Lire le texte complet">
            ${createSvgIcon('<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" /><polyline points="14 2 14 8 20 8" /><line x1="16" y1="13" x2="8" y2="13" /><line x1="16" y1="17" x2="8" y2="17" />')}
            <span>Texte</span>
          </button>
          ${
            imgSrc
              ? `<button type="button" class="btn btn-ghost btn-xs" data-action="vlm" title="Analyser cette miniature avec le modèle Vision (VLM)">
                  ${createSvgIcon('<path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z" /><circle cx="12" cy="12" r="3" />')}
                  <span>${vlmDone ? "Ré-analyser VLM" : "Analyser VLM"}</span>
                </button>`
              : ""
          }
        </div>
        <button type="button" class="btn btn-ghost btn-xs" data-action="delete" title="Supprimer cette capture" aria-label="Supprimer">
          ${createSvgIcon('<polyline points="3 6 5 6 21 6" /><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2" />')}
        </button>
      </div>
    `;

    card.querySelector(".card-domain-btn")?.addEventListener("click", () => {
      if (item.domain) applyDomainFilter(item.domain);
    });

    card.querySelectorAll("[data-card-tag]").forEach((tagBtn) => {
      tagBtn.addEventListener("click", () => {
        applyTagFilter(tagBtn.dataset.cardTag);
      });
    });

    card.querySelector('[data-action="detail"]')?.addEventListener("click", () => {
      openCaptureDetailModal(captureId);
    });

    const vlmBtn = card.querySelector('[data-action="vlm"]');
    if (vlmBtn) {
      vlmBtn.addEventListener("click", async () => {
        const labelSpan = vlmBtn.querySelector("span");
        const prevText = labelSpan.textContent;
        vlmBtn.disabled = true;
        labelSpan.textContent = "Analyse...";
        try {
          const res = await apiFetch(`/api/captures/${captureId}/vlm`, {
            method: "POST",
            timeoutMs: 90000,
          });
          card.querySelector("[data-vlm-badge]")?.classList.remove("hidden");
          const snippetEl = card.querySelector(".card-snippet");
          if (snippetEl && res.description) {
            const descText = String(res.description).trim();
            snippetEl.textContent = descText.includes("[Description visuelle]")
              ? descText
              : `[Description visuelle] ${descText}`;
          }
          labelSpan.textContent = "Ré-analyser VLM";
          showToast("Analyse visuelle ajoutée à la capture.");
          refreshHealth();
        } catch (err) {
          labelSpan.textContent = prevText;
          showToast(`VLM : ${err.message}`, 4000);
        } finally {
          vlmBtn.disabled = false;
        }
      });
    }

    card.querySelector('[data-action="delete"]')?.addEventListener("click", async () => {
      try {
        await apiFetch(`/api/captures/${captureId}`, { method: "DELETE" });
        card.remove();
        if (el.resultsGrid.children.length === 0) {
          el.emptyState.classList.remove("hidden");
        }
        showToast("Capture supprimée.");
        refreshHealth();
        refreshHistogram();
      } catch (err) {
        showToast(`Erreur suppression : ${err.message}`);
      }
    });

    return card;
  }

  function renderResults(items, { append = false, isSearch = false } = {}) {
    if (!append) {
      el.resultsGrid.innerHTML = "";
    }
    items.forEach((item) => {
      el.resultsGrid.appendChild(buildCardElement(item, isSearch));
    });

    const totalShown = el.resultsGrid.children.length;
    el.emptyState.classList.toggle("hidden", totalShown > 0);
    el.loadMoreBtn.classList.toggle("hidden", !state.hasMore || isSearch);
  }

  function renderEmptyOnError(message) {
    el.resultsGrid.innerHTML = "";
    el.emptyState.classList.remove("hidden");
    el.emptyStateHint.textContent = `Serveur Flashback inaccessible (${message}). Lancez start_tray.bat ou start_server.bat.`;
    el.resultsSummary.textContent = "Serveur hors ligne";
    el.loadMoreBtn.classList.add("hidden");
  }

  // -------------------------------------------------------------------------
  // Export (.md / .json)
  // -------------------------------------------------------------------------
  async function downloadExport(format) {
    const params = buildFilterQueryParams();
    params.set("format", format);
    try {
      const resp = await apiFetch(`/api/export?${params.toString()}`, { timeoutMs: 30000 });
      const blob = await resp.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = format === "json" ? "flashback-export.json" : "flashback-export.md";
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      showToast(`Export ${format.toUpperCase()} téléchargé.`);
    } catch (err) {
      showToast(`Erreur export : ${err.message}`);
    }
  }

  // -------------------------------------------------------------------------
  // Modals
  // -------------------------------------------------------------------------
  async function openCaptureDetailModal(captureId) {
    try {
      const detail = await apiFetch(`/api/captures/${captureId}`);
      el.modalTitle.textContent = detail.title || detail.url || "Capture";
      const link = detail.deep_link || detail.url || "#";
      el.modalLink.href = link;
      el.modalLink.textContent = link;

      el.modalTags.innerHTML = "";
      const rawTags = detail.tags;
      const tagsList = Array.isArray(rawTags)
        ? rawTags
        : typeof rawTags === "string"
          ? rawTags.split(",").map((s) => s.trim()).filter(Boolean)
          : [];
      tagsList.forEach((t) => {
        const span = document.createElement("span");
        span.className = "tag-pill";
        span.textContent = t;
        el.modalTags.appendChild(span);
      });

      el.modalBody.textContent = detail.full_text || "(Aucun texte enregistré pour cette capture.)";
      el.detailModal.classList.remove("hidden");
    } catch (err) {
      showToast(`Impossible de charger le texte : ${err.message}`);
    }
  }

  function closeDetailModal() {
    el.detailModal.classList.add("hidden");
  }

  function closeResetModal() {
    el.resetModal.classList.add("hidden");
  }

  // -------------------------------------------------------------------------
  // Built-in AI Model Manager & First-Run Setup Wizard
  // -------------------------------------------------------------------------
  const mmState = {
    category: "all",
    selectedIds: new Set(),
    pollTimer: null,
    lastData: null,
    wasDownloading: false,
    wasEngineUpdating: false,
  };

  function formatModelSizeMb(sizeMb) {
    if (sizeMb >= 1024) return `${(sizeMb / 1024).toFixed(1)} Go`;
    return `${sizeMb} Mo`;
  }

  function updateModelSelectionSummary() {
    if (!mmState.lastData || !el.mmSelectionSummary) return;
    const byId = new Map((mmState.lastData.models || []).map((m) => [m.id, m]));
    let totalMb = 0;
    let count = 0;
    mmState.selectedIds.forEach((id) => {
      const m = byId.get(id);
      if (m && !m.installed) {
        count += 1;
        totalMb += Number(m.size_mb || 0);
      }
    });
    el.mmSelectionSummary.textContent =
      count > 0
        ? `${count} modèle(s) sélectionné(s) · ~${formatModelSizeMb(totalMb)}`
        : "Sélectionnez un ou plusieurs modèles à télécharger";
    el.mmDownloadSelectedBtn.disabled = count === 0;
  }

  function renderModelManager(data) {
    mmState.lastData = data;
    const engineOk = Boolean(data.engine_installed);
    el.mmEngineStatusText.textContent = engineOk
      ? `Moteur llama-server prêt (${data.engine_variant || "local"}${data.engine_version ? " " + data.engine_version : ""})`
      : "Moteur llama-server (~45 Mo) installé auto au 1er téléchargement";

    const edl = data.engine_download;
    if (edl && (edl.status === "downloading" || edl.status === "extracting")) {
      el.mmEngineDownloadBanner.classList.remove("hidden");
      el.mmEngineDownloadLabel.textContent = edl.label || "Installation du moteur IA...";
      el.mmEngineDownloadPct.textContent = `${Math.round(edl.percent || 0)} %`;
      el.mmEngineDownloadFill.style.width = `${Math.min(100, edl.percent || 0)}%`;
    } else {
      el.mmEngineDownloadBanner.classList.add("hidden");
    }

    const active = data.active_models || {};
    const categories = [
      { key: "embedding", title: "1. Embeddings (Recherche sémantique & Frise)" },
      { key: "omni", title: "2. Tout-en-un : Chat + Vision (Omni)" },
      { key: "chat", title: "3. Chat / RAG (Synthèse & Assistant local)" },
      { key: "vlm", title: "4. Vision VLM (Description images & vidéos courtes)" },
      { key: "ocr", title: "5. OCR (Extraction de texte dans les images)" },
    ];

    el.mmModelsGrid.innerHTML = "";
    categories.forEach((cat) => {
      if (mmState.category !== "all" && mmState.category !== cat.key) {
        const hasMatchingCapability = (data.models || []).some(
          (m) => m.category === cat.key && (m.capabilities || [m.category]).includes(mmState.category)
        );
        if (!hasMatchingCapability) return;
      }
      const items = (data.models || []).filter((m) => {
        if (m.category !== cat.key) return false;
        if (mmState.category === "all") return true;
        const caps = m.capabilities || [m.category];
        return m.category === mmState.category || caps.includes(mmState.category);
      });
      if (!items.length && cat.key !== "ocr") return;

      const grp = document.createElement("div");
      grp.className = "mm-category-group";
      const h4 = document.createElement("h4");
      h4.className = "mm-category-title";
      h4.textContent = cat.title;
      grp.appendChild(h4);

      const list = document.createElement("div");
      list.className = "mm-cat-list";

      if (cat.key === "ocr" && (mmState.category === "all" || mmState.category === "ocr")) {
        const activeOcr = active.ocr || "windows-ocr";
        const winActive = activeOcr === "windows-ocr";
        const winCard = document.createElement("div");
        winCard.className = "mm-card is-installed";
        winCard.innerHTML = `
          <div class="mm-card-top">
            <div class="mm-card-head">
              <div class="mm-card-title-row">
                <strong>Windows OCR (Intégré)</strong>
                <span class="mm-badge is-installed">${winActive ? "Installé · Actif" : "Installé"}</span>
              </div>
              <div class="mm-card-meta">0 Mo · Système Windows · FR / AR / EN</div>
            </div>
          </div>
          <p class="mm-card-desc">Moteur OCR natif de Windows 10/11 : instantané (~0,4 s), sans téléchargement ni surcharge CPU.</p>
          <div class="mm-card-actions">
            ${winActive ? "" : `<button type="button" class="btn btn-primary btn-xs" data-mm-activate="windows-ocr">Activer</button>`}
          </div>
        `;
        list.appendChild(winCard);
      }

      items.forEach((m) => {
        const dl = m.download;
        const isDownloading = dl && (dl.status === "queued" || dl.status === "downloading");
        const isPaused = dl && dl.status === "paused";
        const caps = m.capabilities || [m.category];
        const activeEmbed = caps.includes("embedding") && active.embedding === m.id;
        const activeChat = caps.includes("chat") && active.chat === m.id;
        const activeVlm = caps.includes("vlm") && active.vlm === m.id && m.category !== "ocr";
        const activeOcr = caps.includes("ocr") && (active.ocr || "windows-ocr") === m.id;
        const isActive = activeEmbed || activeChat || activeVlm || activeOcr;
        const activeLabel =
          activeChat && activeVlm ? "Installé · Actif (Chat + VLM)" : "Installé · Actif";
        const checked = mmState.selectedIds.has(m.id);

        const card = document.createElement("div");
        card.className = "mm-card";
        if (checked && !m.installed) card.classList.add("is-selected");
        if (m.installed) card.classList.add("is-installed");
        if (isPaused) card.classList.add("is-paused");

        const dlHtml =
          isDownloading || isPaused
            ? `<div class="mm-card-dl">
                 <div class="mm-card-dl-meta">
                   <span>${escapeHtml(dl.label || (isPaused ? "En pause" : "Téléchargement..."))}</span>
                   <span class="tabular-nums">${Math.round(dl.percent || 0)} %${!isPaused && dl.speed_bps ? " · " + formatBytes(dl.speed_bps) + "/s" : ""}</span>
                 </div>
                 <div class="progress-track">
                   <div class="progress-fill ${isPaused ? "is-paused" : ""}" style="width:${Math.min(100, dl.percent || 0)}%"></div>
                 </div>
               </div>`
            : dl && dl.status === "error"
              ? `<small style="color:var(--danger);font-size:11.5px;">Erreur : ${escapeHtml(dl.error || "échec")}</small>`
              : "";

        card.innerHTML = `
          <div class="mm-card-top">
            ${
              m.installed || isDownloading || isPaused
                ? ""
                : `<input type="checkbox" data-mm-check="${escapeHtml(m.id)}" ${checked ? "checked" : ""} aria-label="Sélectionner ${escapeHtml(m.name)}" />`
            }
            <div class="mm-card-head">
              <div class="mm-card-title-row">
                <strong>${escapeHtml(m.name)}</strong>
                <span class="mm-badge ${m.installed ? "is-installed" : ""}">
                  ${m.installed ? (isActive ? activeLabel : "Installé") : escapeHtml(m.badge)}
                </span>
              </div>
              <div class="mm-card-meta tabular-nums">${escapeHtml(formatModelSizeMb(m.size_mb))} · ${escapeHtml(m.quant)} · ${escapeHtml(m.languages)}</div>
            </div>
          </div>
          <p class="mm-card-desc">${escapeHtml(m.description)}</p>
          ${dlHtml}
          <div class="mm-card-actions">
            ${
              isDownloading
                ? `<button type="button" class="btn btn-outline btn-xs" data-mm-pause="${escapeHtml(m.id)}">Pause</button>
                   <button type="button" class="btn btn-ghost btn-xs" data-mm-cancel="${escapeHtml(m.id)}">Annuler</button>`
                : isPaused
                  ? `<button type="button" class="btn btn-primary btn-xs" data-mm-resume="${escapeHtml(m.id)}">Reprendre</button>
                     <button type="button" class="btn btn-ghost btn-xs" data-mm-cancel="${escapeHtml(m.id)}">Annuler</button>`
                  : m.installed
                    ? `${isActive ? "" : `<button type="button" class="btn btn-primary btn-xs" data-mm-activate="${escapeHtml(m.id)}">Activer</button>`}
                       <button type="button" class="btn btn-ghost btn-xs" data-mm-delete="${escapeHtml(m.id)}">Supprimer (${formatBytes(m.disk_bytes)})</button>`
                    : `<button type="button" class="btn btn-outline btn-xs" data-mm-single="${escapeHtml(m.id)}">Télécharger</button>`
            }
          </div>
        `;
        list.appendChild(card);
      });

      grp.appendChild(list);
      el.mmModelsGrid.appendChild(grp);
    });

    if (el.mmModelsGrid.children.length === 0) {
      el.mmModelsGrid.innerHTML = `<div class="empty-state" style="padding:24px;"><p>Aucun modèle dans cette catégorie sur le serveur actif. Si vous venez d'ajouter de nouveaux modèles, faites <strong>clic droit → Redémarrer le serveur</strong> sur l'icône Flashback dans la barre des tâches puis rechargez la page.</p></div>`;
    }

    updateModelSelectionSummary();
  }

  async function refreshModelManager() {
    try {
      const data = await apiFetch("/api/models/local");
      renderModelManager(data);
      const isActive = Boolean(data.active_downloads);
      if (isActive) {
        mmState.wasDownloading = true;
        startModelPolling();
      } else if (mmState.wasDownloading) {
        mmState.wasDownloading = false;
        stopModelPolling();
        const hasPaused = (data.models || []).some(
          (m) => m.download && m.download.status === "paused"
        );
        const hasCancelled = (data.models || []).some(
          (m) => m.download && m.download.status === "cancelled"
        );
        await refreshHealth();
        if (state.view === "settings") {
          loadSettingsView();
        } else {
          refreshLmStudioModels();
        }
        if (hasPaused) {
          showToast("Téléchargement mis en pause.");
        } else if (mmState.wasEngineUpdating) {
          mmState.wasEngineUpdating = false;
          if (el.mmUpdateEngineBtn) el.mmUpdateEngineBtn.classList.add("hidden");
          showToast("Moteur llama-server mis à jour !");
        } else if (!hasCancelled) {
          showToast("Téléchargement des modèles terminé !");
        }
      }
      return data;
    } catch (err) {
      if (el.mmModelsGrid) {
        el.mmModelsGrid.innerHTML = `<div class="empty-state" style="padding:24px;"><p>Impossible de charger le catalogue (${escapeHtml(err.message)}). Vérifiez que le serveur Flashback a bien été redémarré.</p></div>`;
      }
      return null;
    }
  }

  function startModelPolling() {
    if (mmState.pollTimer) return;
    mmState.pollTimer = setInterval(refreshModelManager, 850);
  }

  function stopModelPolling() {
    if (mmState.pollTimer) {
      clearInterval(mmState.pollTimer);
      mmState.pollTimer = null;
    }
  }

  function selectRecommendedPack() {
    if (!mmState.lastData) return;
    mmState.selectedIds.clear();
    (mmState.lastData.models || []).forEach((m) => {
      if (m.recommended && !m.installed) {
        mmState.selectedIds.add(m.id);
      }
    });
    renderModelManager(mmState.lastData);
  }

  async function checkEngineUpdate() {
    if (!el.mmUpdateEngineBtn) return;
    try {
      const info = await apiFetch("/api/models/local/engine/check");
      if (info && info.update_available && info.latest_version) {
        if (el.mmUpdateEngineVer) el.mmUpdateEngineVer.textContent = info.latest_version;
        el.mmUpdateEngineBtn.disabled = false;
        el.mmUpdateEngineBtn.classList.remove("hidden");
      } else {
        el.mmUpdateEngineBtn.classList.add("hidden");
      }
    } catch {
      // Ignore silent update check errors
    }
  }

  async function startEngineUpdate() {
    if (!el.mmUpdateEngineBtn) return;
    el.mmUpdateEngineBtn.disabled = true;
    try {
      await apiFetch("/api/models/local/engine/update", { method: "POST" });
      mmState.wasDownloading = true;
      mmState.wasEngineUpdating = true;
      await refreshModelManager();
      startModelPolling();
      showToast("Mise à jour du moteur llama-server démarrée...");
    } catch (err) {
      el.mmUpdateEngineBtn.disabled = false;
      showToast(`Erreur mise à jour moteur : ${err.message}`, 4000);
    }
  }

  async function openModelManager({ preselectRecommended = false } = {}) {
    if (!el.modelManagerModal) {
      showToast("Modale introuvable : rechargez l'extension ou faites Ctrl+F5.");
      return;
    }
    el.modelManagerModal.classList.remove("hidden");
    if (el.mmModelsGrid && !mmState.lastData) {
      el.mmModelsGrid.innerHTML = `<div class="rag-thinking" style="padding:18px;"><span>Chargement du catalogue des modèles</span><span class="typing-dots"><i></i><i></i><i></i></span></div>`;
    }
    const data = await refreshModelManager();
    const shouldPreselect =
      data &&
      (preselectRecommended ||
        (data.unique_installed === 0 && !data.active_downloads && mmState.selectedIds.size === 0));
    if (shouldPreselect) {
      selectRecommendedPack();
    }
    if (data && data.active_downloads) {
      startModelPolling();
    }
    if (data && data.engine_installed) {
      checkEngineUpdate();
    } else if (el.mmUpdateEngineBtn) {
      el.mmUpdateEngineBtn.classList.add("hidden");
    }
  }

  function closeModelManager() {
    el.modelManagerModal.classList.add("hidden");
    stopModelPolling();
  }

  async function startModelDownloads(modelIds) {
    if (!modelIds.length) return;
    try {
      await apiFetch("/api/models/local/download", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_ids: modelIds, activate: true }),
      });
      modelIds.forEach((id) => mmState.selectedIds.delete(id));
      mmState.wasDownloading = true;
      await refreshModelManager();
      startModelPolling();
      showToast(`Téléchargement lancé (${modelIds.length} modèle(s))...`);
    } catch (err) {
      showToast(`Téléchargement : ${err.message}`, 4000);
    }
  }

  // -------------------------------------------------------------------------
  // Background Jobs (Reindex / Embed Pending / VLM Batch)
  // -------------------------------------------------------------------------
  function showReindexProgress(status) {
    el.progressBanner.classList.remove("hidden");
    const total = Math.max(1, Number(status.total || 0));
    const done = Number(status.done || 0);
    const pct = Math.min(100, Math.round((done / total) * 100));

    const modeNames = {
      reindex: "Ré-indexation de la base",
      pending: "Indexation des éléments en attente",
      vlm: "Analyse visuelle VLM",
      ocr: "Détection de texte dans les images (OCR)",
      structure: "Structuration IA de la base",
    };
    el.progressLabel.textContent = modeNames[status.mode] || "Traitement en cours...";
    el.progressNumbers.textContent = `${done} / ${status.total || 0}`;
    el.progressFill.style.width = `${pct}%`;
    el.progressSubtext.textContent = status.last_error
      ? `Modèle : ${status.current_model || "—"} · Dernière erreur : ${status.last_error}`
      : `Modèle actif : ${status.current_model || "—"}`;
  }

  function startReindexPolling() {
    if (state.reindexPollTimer) return;
    state.reindexPollTimer = setInterval(async () => {
      try {
        const st = await apiFetch("/api/reindex/status");
        showReindexProgress(st);
        if (!st.running) {
          clearInterval(state.reindexPollTimer);
          state.reindexPollTimer = null;
          setTimeout(() => el.progressBanner.classList.add("hidden"), 2500);
          showToast("Traitement en arrière-plan terminé.");
          await refreshHealth();
          await refreshHistogram();
          runCurrentViewQuery();
        }
      } catch {
        clearInterval(state.reindexPollTimer);
        state.reindexPollTimer = null;
      }
    }, 900);
  }

  async function triggerBackgroundJob(endpoint, startedMsg) {
    try {
      const data = await apiFetch(endpoint, { method: "POST", timeoutMs: 25000 });
      if (data.status === "nothing_to_do") {
        showToast("Aucun élément à traiter.");
        refreshHealth();
        return;
      }
      if (data.reindex) {
        showReindexProgress(data.reindex);
        startReindexPolling();
      }
      showToast(startedMsg);
    } catch (err) {
      showToast(err.message, 4200);
    }
  }

  // -------------------------------------------------------------------------
  // Settings View & LM Studio Model Pickers
  // -------------------------------------------------------------------------
  function populateModelSelect(selectEl, models, currentValue, emptyLabel) {
    selectEl.innerHTML = "";
    const firstOpt = document.createElement("option");
    firstOpt.value = "";
    firstOpt.textContent = emptyLabel;
    selectEl.appendChild(firstOpt);

    const names = (models || []).map((m) => (typeof m === "string" ? m : m.id || m.name)).filter(Boolean);
    names.forEach((name) => {
      const opt = document.createElement("option");
      opt.value = name;
      opt.textContent = name;
      if (name === currentValue) opt.selected = true;
      selectEl.appendChild(opt);
    });
  }

  async function refreshLmStudioModels() {
    el.refreshModelsBtn.disabled = true;
    el.modelsStatusNote.textContent = "Interrogation de LM Studio...";
    try {
      const data = await apiFetch("/api/lmstudio/models");
      const models = data.models || [];
      if (data.connected) {
        populateModelSelect(
          el.settingEmbedSelect,
          models,
          el.settingEmbedManual.value.trim(),
          "— Choisir un modèle chargé —"
        );
        populateModelSelect(
          el.settingChatSelect,
          models,
          el.settingChatManual.value.trim(),
          "— Détection automatique —"
        );
        populateModelSelect(
          el.settingVlmSelect,
          models,
          el.settingVlmManual.value.trim(),
          "— Détection automatique —"
        );
        el.modelsStatusNote.textContent =
          data.active_backend === "builtin"
            ? `${models.length} modèle(s) prêt(s) (Moteur intégré actif).`
            : `${models.length} modèle(s) détecté(s) dans LM Studio.`;
      } else {
        el.modelsStatusNote.textContent =
          "Aucun modèle actif. Téléchargez des modèles intégrés ci-dessus ou démarrez LM Studio (port 1234).";
      }
    } catch (err) {
      el.modelsStatusNote.textContent = `Impossible de contacter le moteur IA : ${err.message}`;
    } finally {
      el.refreshModelsBtn.disabled = false;
    }
  }

  let settingsLoaded = false;
  let settingsDirty = false;
  let settingsAutoSaveTimer = null;

  function collectSettingsPayload({ includeStorageDir = true } = {}) {
    const excluded = el.settingExcludedDomains.value
      .split(/\r?\n/)
      .map((s) => s.trim())
      .filter(Boolean);
    const payload = {
      ai_backend:
        el.settingAiBackend && el.settingAiBackend.value
          ? el.settingAiBackend.value
          : "auto",
      lmstudio_url: el.settingLmUrl.value.trim(),
      embedding_model: el.settingEmbedManual.value.trim(),
      chat_model: el.settingChatManual.value.trim(),
      vlm_enabled: el.settingVlmEnabled.checked,
      vlm_model: el.settingVlmManual.value.trim(),
      ocr_enabled: el.settingOcrEnabled ? el.settingOcrEnabled.checked : true,
      ocr_model: el.settingOcrSelect ? el.settingOcrSelect.value : "windows-ocr",
      fast_ai_mode: el.settingFastAiMode.checked,
      ai_structuring_enabled: el.settingAiStructuringEnabled
        ? el.settingAiStructuringEnabled.checked
        : false,
      youtube_interval_seconds: Number(el.settingYtInterval.value || 60),
      retention_days: Number(el.settingRetentionDays.value || 0),
      excluded_domains: excluded,
    };
    if (includeStorageDir) {
      payload.storage_dir = el.settingStorageDir.value.trim();
    }
    return payload;
  }

  async function saveSettings({ silent = false, includeStorageDir = true } = {}) {
    if (!settingsLoaded) return;
    if (settingsAutoSaveTimer) {
      clearTimeout(settingsAutoSaveTimer);
      settingsAutoSaveTimer = null;
    }
    const payload = collectSettingsPayload({ includeStorageDir });
    if (!silent) el.saveSettingsBtn.disabled = true;
    try {
      const res = await apiFetch("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        timeoutMs: 30000,
        body: JSON.stringify(payload),
      });
      settingsDirty = false;
      notifyBackgroundSettingsSync();
      if (res.stats) renderStatsDashboard(res.stats);
      await refreshHealth();
      if (silent) {
        showToast("Paramètres sauvegardés automatiquement.", 1800);
      } else {
        showSettingsFeedback("Paramètres enregistrés avec succès.");
      }
    } catch (err) {
      if (!silent) {
        showSettingsFeedback(`Erreur de sauvegarde : ${err.message}`, true);
      }
    } finally {
      if (!silent) el.saveSettingsBtn.disabled = false;
    }
  }

  function flushSettingsOnExit() {
    if (!settingsLoaded || !settingsDirty) return;
    if (settingsAutoSaveTimer) {
      clearTimeout(settingsAutoSaveTimer);
      settingsAutoSaveTimer = null;
    }
    settingsDirty = false;
    try {
      fetch(`${API_BASE}/api/settings`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(collectSettingsPayload({ includeStorageDir: true })),
        keepalive: true,
      }).catch(() => {});
      notifyBackgroundSettingsSync();
    } catch {
      // Ignore exit errors
    }
  }

  function scheduleSettingsAutoSave({ immediate = false, includeStorageDir = false } = {}) {
    if (!settingsLoaded) return;
    settingsDirty = true;
    if (settingsAutoSaveTimer) {
      clearTimeout(settingsAutoSaveTimer);
      settingsAutoSaveTimer = null;
    }
    if (immediate) {
      saveSettings({ silent: true, includeStorageDir });
      return;
    }
    settingsAutoSaveTimer = setTimeout(() => {
      saveSettings({ silent: true, includeStorageDir });
    }, 650);
  }

  async function loadSettingsView() {
    try {
      const data = await apiFetch("/api/settings");
      const cfg = data.settings || {};
      if (data.stats) renderStatsDashboard(data.stats);

      el.settingStorageDir.value = cfg.storage_dir || "";
      if (el.settingAiBackend) {
        el.settingAiBackend.value = ["auto", "builtin", "lmstudio"].includes(cfg.ai_backend)
          ? cfg.ai_backend
          : "auto";
      }
      el.settingLmUrl.value = cfg.lmstudio_url || "http://localhost:1234";
      el.settingEmbedManual.value = cfg.embedding_model || "";
      el.settingChatManual.value = cfg.chat_model || "";
      el.settingFastAiMode.checked = cfg.fast_ai_mode !== false;
      if (el.settingOcrEnabled) {
        el.settingOcrEnabled.checked = cfg.ocr_enabled !== false;
      }
      if (el.settingOcrSelect) {
        try {
          const localInfo = await apiFetch("/api/models/local");
          const currentOcr = cfg.ocr_model || "windows-ocr";
          el.settingOcrSelect.innerHTML = `<option value="windows-ocr">Windows OCR (Intégré · 0 Mo · Très rapide)</option>`;
          (localInfo.models || []).forEach((m) => {
            const caps = m.capabilities || [m.category];
            if (m.installed && caps.includes("ocr")) {
              const opt = document.createElement("option");
              opt.value = m.id;
              opt.textContent = `${m.name} (${formatModelSizeMb(m.size_mb)})`;
              el.settingOcrSelect.appendChild(opt);
            }
          });
          el.settingOcrSelect.value = currentOcr;
        } catch {
          // ignore
        }
      }
      if (el.settingAiStructuringEnabled) {
        el.settingAiStructuringEnabled.checked = Boolean(cfg.ai_structuring_enabled);
      }
      el.settingVlmEnabled.checked = Boolean(cfg.vlm_enabled);
      el.settingVlmManual.value = cfg.vlm_model || "";
      el.settingYtInterval.value = cfg.youtube_interval_seconds || 60;
      el.settingRetentionDays.value = cfg.retention_days ?? 90;
      el.settingExcludedDomains.value = (cfg.excluded_domains || []).join("\n");
      settingsLoaded = true;
      settingsDirty = false;

      await refreshLmStudioModels();
    } catch (err) {
      showSettingsFeedback(`Erreur de chargement : ${err.message}`, true);
    }
  }

  function showSettingsFeedback(message, isError = false) {
    el.settingsFeedback.textContent = message;
    el.settingsFeedback.classList.toggle("is-error", isError);
    el.settingsFeedback.classList.remove("hidden");
    setTimeout(() => {
      el.settingsFeedback.classList.add("hidden");
    }, 5000);
  }

  // -------------------------------------------------------------------------
  // App Auto-Updater (GitHub Releases)
  // -------------------------------------------------------------------------
  function renderAppUpdateState(info) {
    if (!info) return;
    state.lastAppUpdateInfo = info;

    const hasUpdate = Boolean(info.update_available);
    const hasInstaller = Boolean(info.has_installer_ready);
    const hasDownload = Boolean(info.download_url);
    const isDl = Boolean(info.downloading);
    const pct = Number(info.progress_pct || 0);

    if (el.appUpdateStatusNote) {
      if (info.error) {
        el.appUpdateStatusNote.textContent = info.error;
      } else if (isDl) {
        el.appUpdateStatusNote.textContent = `Téléchargement de la v${info.latest_version} en cours (${pct.toFixed(0)} %)…`;
      } else if (hasInstaller) {
        el.appUpdateStatusNote.textContent = `Flashback v${info.latest_version} est prêt à être installé.`;
      } else if (hasUpdate) {
        el.appUpdateStatusNote.textContent = `Nouvelle version disponible : v${info.latest_version} (actuelle : v${info.current_version}).`;
      } else {
        el.appUpdateStatusNote.textContent = `Votre version (v${info.current_version || "0.6"}) est à jour.`;
      }
    }

    if (el.settingsUpdateInstallBtn) {
      el.settingsUpdateInstallBtn.classList.toggle("hidden", !hasUpdate);
      el.settingsUpdateInstallBtn.disabled = isDl;
      el.settingsUpdateInstallBtn.textContent = isDl
        ? `Téléchargement (${pct.toFixed(0)} %)`
        : hasInstaller
          ? "Lancer l'installateur"
          : hasDownload
            ? `Télécharger v${info.latest_version}`
            : "Voir sur GitHub";
    }

    if (el.appUpdateBanner) {
      const dismissed = sessionStorage.getItem("flashback_update_dismissed") === info.latest_version;
      const showBanner = (hasUpdate || isDl || hasInstaller) && !dismissed;
      el.appUpdateBanner.classList.toggle("hidden", !showBanner);
      if (el.appUpdateBannerTitle) {
        el.appUpdateBannerTitle.textContent = hasInstaller
          ? `Flashback v${info.latest_version} prêt à installer`
          : `Nouvelle version disponible : Flashback v${info.latest_version}`;
      }
      if (el.appUpdateBannerMsg) {
        el.appUpdateBannerMsg.textContent = isDl
          ? `Téléchargement en cours : ${pct.toFixed(0)} %`
          : hasDownload
            ? `Mise à jour depuis la v${info.current_version} sans perdre vos captures.`
            : "Consultez la page GitHub pour télécharger cette version.";
      }
      if (el.appUpdateActionBtn) {
        el.appUpdateActionBtn.disabled = isDl;
        el.appUpdateActionBtn.textContent = isDl
          ? `${pct.toFixed(0)} %…`
          : hasInstaller
            ? "Installer maintenant"
            : hasDownload
              ? "Télécharger & installer"
              : "Voir sur GitHub";
      }
    }
  }

  async function checkAppUpdate({ force = false, notify = false } = {}) {
    if (el.checkAppUpdateBtn) el.checkAppUpdateBtn.disabled = true;
    try {
      const info = await apiFetch(`/api/app-update?force=${force ? "true" : "false"}`);
      renderAppUpdateState(info);
      if (notify) {
        showToast(
          info.update_available
            ? `Nouvelle version v${info.latest_version} disponible !`
            : `Flashback v${info.current_version || "0.6"} est à jour.`
        );
      }
    } catch {
      // Ignore silent startup check failures when offline
    } finally {
      if (el.checkAppUpdateBtn) el.checkAppUpdateBtn.disabled = false;
    }
  }

  function startAppUpdatePolling() {
    if (state.appUpdatePollTimer) return;
    state.appUpdatePollTimer = setInterval(async () => {
      try {
        const info = await apiFetch("/api/app-update?force=false");
        renderAppUpdateState(info);
        if (!info.downloading) {
          clearInterval(state.appUpdatePollTimer);
          state.appUpdatePollTimer = null;
          if (info.has_installer_ready) {
            showToast(`v${info.latest_version} téléchargée ! Lancement de l'installateur...`);
            await apiFetch("/api/app-update/install", { method: "POST" });
          } else if (info.error) {
            showToast(info.error, 4200);
          }
        }
      } catch {
        clearInterval(state.appUpdatePollTimer);
        state.appUpdatePollTimer = null;
      }
    }, 700);
  }

  async function handleAppUpdateAction() {
    const info = state.lastAppUpdateInfo;
    if (!info) {
      await checkAppUpdate({ force: true, notify: true });
      return;
    }
    if (info.has_installer_ready) {
      const res = await apiFetch("/api/app-update/install", { method: "POST" });
      if (res.status === "launched") {
        showToast("Installateur lancé.");
        return;
      }
    }
    if (!info.download_url) {
      window.open(info.release_url || "https://github.com/chemce/Flashback/releases", "_blank", "noopener");
      return;
    }
    const dl = await apiFetch("/api/app-update/download", { method: "POST" });
    renderAppUpdateState(dl);
    if (dl.has_installer_ready) {
      await apiFetch("/api/app-update/install", { method: "POST" });
      showToast("Installateur lancé.");
    } else if (dl.downloading || dl.status === "started") {
      startAppUpdatePolling();
      showToast("Téléchargement de la mise à jour démarré...");
    }
  }

  // -------------------------------------------------------------------------
  // Navigation
  // -------------------------------------------------------------------------
  function switchView(target) {
    if (state.view === "settings" && target !== "settings" && settingsDirty) {
      saveSettings({ silent: true, includeStorageDir: true });
    }
    state.view = target;
    const isSettings = target === "settings";
    el.timelineView.classList.toggle("hidden", isSettings);
    el.settingsView.classList.toggle("hidden", !isSettings);
    el.navTimelineBtn.classList.toggle("active", !isSettings);
    el.navSettingsBtn.classList.toggle("active", isSettings);
    if (isSettings) {
      loadSettingsView();
      checkAppUpdate({ force: false, notify: false });
    }
  }

  // -------------------------------------------------------------------------
  // Event Wiring
  // -------------------------------------------------------------------------
  function bindEvents() {
    el.navTimelineBtn.addEventListener("click", () => switchView("timeline"));
    el.navSettingsBtn.addEventListener("click", () => switchView("settings"));

    el.togglePauseBtn.addEventListener("click", async () => {
      try {
        const res = await apiFetch("/api/settings", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ capture_paused: !state.capturePaused }),
        });
        updatePauseButtonUi(res.settings.capture_paused);
        notifyBackgroundSettingsSync();
        showToast(res.settings.capture_paused ? "Capture mise en pause." : "Capture réactivée.");
      } catch (err) {
        showToast(`Erreur : ${err.message}`);
      }
    });

    el.searchInput.addEventListener("input", () => {
      state.query = el.searchInput.value;
      el.clearSearchBtn.classList.toggle("hidden", !state.query.length);
    });

    el.clearSearchBtn.addEventListener("click", () => {
      state.query = "";
      el.searchInput.value = "";
      el.clearSearchBtn.classList.add("hidden");
      clearImageSearch({ reloadTimeline: false });
      loadTimeline(false);
    });

    el.imageSearchBtn?.addEventListener("click", () => {
      el.imageSearchInput?.click();
    });
    el.imageSearchInput?.addEventListener("change", () => {
      const file = el.imageSearchInput.files && el.imageSearchInput.files[0];
      if (file) handleImageFileForSearch(file);
    });
    el.clearImageSearchBtn?.addEventListener("click", () => {
      clearImageSearch({ reloadTimeline: true });
    });

    const searchWrap = el.searchInput?.closest(".search-input-wrap");
    if (searchWrap) {
      searchWrap.addEventListener("dragover", (e) => {
        e.preventDefault();
        searchWrap.classList.add("is-dragover");
      });
      searchWrap.addEventListener("dragleave", () => {
        searchWrap.classList.remove("is-dragover");
      });
      searchWrap.addEventListener("drop", (e) => {
        e.preventDefault();
        searchWrap.classList.remove("is-dragover");
        const file = e.dataTransfer?.files?.[0];
        if (file) handleImageFileForSearch(file);
      });
    }
    el.searchInput?.addEventListener("paste", (e) => {
      const items = e.clipboardData?.items || [];
      for (const item of items) {
        if (item.type && item.type.startsWith("image/")) {
          const file = item.getAsFile();
          if (file) {
            e.preventDefault();
            handleImageFileForSearch(file);
            break;
          }
        }
      }
    });

    el.modeSearchBtn.addEventListener("click", () => {
      state.mode = "search";
      el.modeSearchBtn.classList.add("active");
      el.modeAskBtn.classList.remove("active");
      el.submitSearchLabel.textContent = "Rechercher";
    });

    el.modeAskBtn.addEventListener("click", () => {
      state.mode = "ask";
      el.modeAskBtn.classList.add("active");
      el.modeSearchBtn.classList.remove("active");
      el.submitSearchLabel.textContent = "Demander à l'IA";
    });

    el.searchForm.addEventListener("submit", (e) => {
      e.preventDefault();
      state.query = el.searchInput.value.trim();
      if (state.mode === "ask") {
        askAiQuestion(state.query, { isFollowup: false });
      } else {
        executeQuickSearch();
      }
    });

    el.ragFollowupForm.addEventListener("submit", (e) => {
      e.preventDefault();
      const q = el.ragFollowupInput.value.trim();
      if (!q) return;
      el.ragFollowupInput.value = "";
      askAiQuestion(q, { isFollowup: true });
    });

    el.newRagChatBtn.addEventListener("click", () => {
      resetRagConversation({ hidePanel: false });
      showToast("Nouvelle discussion démarrée.");
    });

    el.closeAiPanelBtn.addEventListener("click", () => {
      resetRagConversation({ hidePanel: true });
    });

    el.domainFilterSelect.addEventListener("change", () => {
      applyDomainFilter(el.domainFilterSelect.value);
    });

    el.clearDomainBtn.addEventListener("click", () => {
      applyDomainFilter("");
    });

    el.typeFilters.addEventListener("click", (e) => {
      const btn = e.target.closest(".chip[data-type]");
      if (!btn) return;
      state.typeFilter = btn.dataset.type || "all";
      el.typeFilters.querySelectorAll(".chip[data-type]").forEach((c) => {
        c.classList.toggle("active", c === btn);
      });
      refreshHistogram();
      runCurrentViewQuery();
    });

    el.tagFilters.addEventListener("click", (e) => {
      const btn = e.target.closest(".chip[data-tag]");
      if (!btn) return;
      applyTagFilter(btn.dataset.tag || "all");
    });

    el.dateFilters.addEventListener("click", (e) => {
      const btn = e.target.closest(".chip[data-date]");
      if (!btn) return;
      state.dateFilter = btn.dataset.date || "all";
      state.dateFrom = "";
      state.dateTo = "";
      updateDateFilterUi();
      runCurrentViewQuery();
    });

    const onDateInputChange = () => {
      state.dateFrom = el.dateFromInput.value || "";
      state.dateTo = el.dateToInput.value || "";
      if (state.dateFrom || state.dateTo) {
        state.dateFilter = "all";
      }
      updateDateFilterUi();
      runCurrentViewQuery();
    };
    el.dateFromInput.addEventListener("change", onDateInputChange);
    el.dateToInput.addEventListener("change", onDateInputChange);

    el.resetDatesBtn.addEventListener("click", () => {
      state.dateFrom = "";
      state.dateTo = "";
      state.dateFilter = "all";
      updateDateFilterUi();
      runCurrentViewQuery();
    });

    el.exportMdBtn.addEventListener("click", () => downloadExport("markdown"));
    el.exportJsonBtn.addEventListener("click", () => downloadExport("json"));

    el.loadMoreBtn.addEventListener("click", () => {
      state.offset += TIMELINE_PAGE_SIZE;
      loadTimeline(true);
    });

    el.refreshCapturesBtn?.addEventListener("click", async () => {
      el.refreshCapturesBtn.disabled = true;
      try {
        await Promise.all([refreshHealth(), refreshHistogram()]);
        await runCurrentViewQuery();
        showToast("Liste actualisée.");
      } finally {
        el.refreshCapturesBtn.disabled = false;
      }
    });

    el.bannerReindexBtn.addEventListener("click", () =>
      triggerBackgroundJob("/api/reindex", "Ré-indexation complète démarrée...")
    );
    el.settingsReindexBtn.addEventListener("click", () =>
      triggerBackgroundJob("/api/reindex", "Ré-indexation complète démarrée...")
    );
    el.settingsStructureAllBtn?.addEventListener("click", async () => {
      await triggerBackgroundJob(
        "/api/structure-all",
        "Structuration IA de toute la base démarrée..."
      );
    });
    el.settingsOcrAllBtn?.addEventListener("click", async () => {
      await triggerBackgroundJob(
        "/api/ocr-enrich",
        "Extraction du texte des images (OCR) démarrée..."
      );
    });
    el.checkAppUpdateBtn?.addEventListener("click", () =>
      checkAppUpdate({ force: true, notify: true })
    );
    el.settingsUpdateInstallBtn?.addEventListener("click", handleAppUpdateAction);
    el.appUpdateActionBtn?.addEventListener("click", handleAppUpdateAction);
    el.dismissAppUpdateBannerBtn?.addEventListener("click", () => {
      if (state.lastAppUpdateInfo?.latest_version) {
        sessionStorage.setItem("flashback_update_dismissed", state.lastAppUpdateInfo.latest_version);
      }
      el.appUpdateBanner?.classList.add("hidden");
    });
    el.embedPendingBtn.addEventListener("click", () =>
      triggerBackgroundJob("/api/embed-pending", "Indexation des captures en attente lancée...")
    );
    el.vlmEnrichBtn.addEventListener("click", () =>
      triggerBackgroundJob("/api/vlm-enrich", "Analyse visuelle VLM lancée...")
    );
    el.vlmDismissBtn.addEventListener("click", async () => {
      try {
        await apiFetch("/api/vlm-dismiss", { method: "POST" });
        el.vlmPendingBanner.classList.add("hidden");
        showToast("Captures visuelles ignorées.");
      } catch (err) {
        showToast(`Erreur : ${err.message}`);
      }
    });

    // Settings selects -> sync to manual inputs
    el.settingEmbedSelect.addEventListener("change", () => {
      if (el.settingEmbedSelect.value) el.settingEmbedManual.value = el.settingEmbedSelect.value;
    });
    el.settingChatSelect.addEventListener("change", () => {
      el.settingChatManual.value = el.settingChatSelect.value;
    });
    el.settingVlmSelect.addEventListener("change", () => {
      el.settingVlmManual.value = el.settingVlmSelect.value;
    });

    el.settingAiStructuringEnabled?.addEventListener("change", async () => {
      const enabled = el.settingAiStructuringEnabled.checked;
      if (enabled) {
        const ok = window.confirm(
          "Activer la structuration IA du texte capturé ?\n\n" +
            "⚠️ Attention : cette option lance une analyse IA à chaque capture et va ralentir votre PC si vous n'avez pas une très bonne configuration."
        );
        if (!ok) {
          el.settingAiStructuringEnabled.checked = false;
          return;
        }
      }
      try {
        await apiFetch("/api/settings", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ ai_structuring_enabled: enabled }),
        });
        settingsDirty = false;
        notifyBackgroundSettingsSync();
        showToast(enabled ? "Structuration IA activée." : "Structuration IA désactivée.");
      } catch (err) {
        el.settingAiStructuringEnabled.checked = !enabled;
        showToast(`Erreur : ${err.message}`);
      }
    });

    el.settingsForm.addEventListener("input", (e) => {
      if (!settingsLoaded) return;
      if (e.target === el.settingStorageDir) {
        settingsDirty = true;
        return;
      }
      scheduleSettingsAutoSave({ immediate: false, includeStorageDir: false });
    });

    el.settingsForm.addEventListener("change", (e) => {
      if (!settingsLoaded) return;
      if (e.target === el.settingAiStructuringEnabled) return;
      if (e.target === el.settingStorageDir) {
        scheduleSettingsAutoSave({ immediate: true, includeStorageDir: true });
        return;
      }
      scheduleSettingsAutoSave({ immediate: true, includeStorageDir: false });
    });

    window.addEventListener("pagehide", flushSettingsOnExit);
    window.addEventListener("beforeunload", flushSettingsOnExit);
    document.addEventListener("visibilitychange", () => {
      if (document.visibilityState === "hidden") {
        flushSettingsOnExit();
      }
    });

    el.refreshModelsBtn.addEventListener("click", refreshLmStudioModels);

    el.settingsForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      await saveSettings({ silent: false, includeStorageDir: true });
    });

    el.manualPurgeBtn.addEventListener("click", async () => {
      try {
        const res = await apiFetch("/api/purge", { method: "POST" });
        showSettingsFeedback(`${res.purged_count || 0} capture(s) expirée(s) purgée(s).`);
        if (res.stats) renderStatsDashboard(res.stats);
        refreshHistogram();
      } catch (err) {
        showSettingsFeedback(`Erreur de purge : ${err.message}`, true);
      }
    });

    el.dedupYoutubeBtn?.addEventListener("click", async () => {
      try {
        const res = await apiFetch("/api/dedup", { method: "POST" });
        const totalRemoved = res.total_removed || 0;
        const ytRemoved = res.removed_captures || 0;
        const feedRemoved = res.removed_feed_captures || 0;
        const webRemoved = res.removed_web_captures || 0;
        showSettingsFeedback(
          `Fusion terminée : ${totalRemoved} doublon(s) supprimé(s) (YouTube : ${ytRemoved}, Fils sociaux : ${feedRemoved}, Web/Contenus : ${webRemoved}).`
        );
        if (res.stats) renderStatsDashboard(res.stats);
        refreshHistogram();
        runCurrentViewQuery();
      } catch (err) {
        showSettingsFeedback(`Erreur de fusion : ${err.message}`, true);
      }
    });

    // Modals
    el.closeModalBtn.addEventListener("click", closeDetailModal);
    el.modalBackdrop.addEventListener("click", closeDetailModal);

    el.openResetModalBtn.addEventListener("click", () => {
      el.resetModal.classList.remove("hidden");
    });
    el.closeResetModalBtn.addEventListener("click", closeResetModal);
    el.resetModalBackdrop.addEventListener("click", closeResetModal);
    el.cancelResetBtn.addEventListener("click", closeResetModal);

    el.confirmResetBtn.addEventListener("click", async () => {
      el.confirmResetBtn.disabled = true;
      try {
        await apiFetch("/api/reset", { method: "POST", timeoutMs: 30000 });
        closeResetModal();
        resetRagConversation({ hidePanel: true });
        await refreshHealth();
        await refreshHistogram();
        await loadTimeline(false);
        showToast("Base de données et captures réinitialisées.");
      } catch (err) {
        showToast(`Erreur : ${err.message}`);
      } finally {
        el.confirmResetBtn.disabled = false;
      }
    });

    // Model Manager & First-Run Setup Wizard
    el.lmStatusPill?.addEventListener("click", () => openModelManager());
    el.openModelManagerBtn?.addEventListener("click", () => openModelManager());
    el.openModelManagerFromBannerBtn?.addEventListener("click", () =>
      openModelManager({ preselectRecommended: true })
    );
    el.dismissSetupBannerBtn?.addEventListener("click", () => {
      sessionStorage.setItem("flashback_setup_banner_hidden", "1");
      el.setupBanner.classList.add("hidden");
    });

    el.closeModelManagerBtn.addEventListener("click", closeModelManager);
    el.mmUpdateEngineBtn?.addEventListener("click", startEngineUpdate);
    el.modelManagerBackdrop.addEventListener("click", closeModelManager);
    el.mmCloseFooterBtn.addEventListener("click", () => {
      localStorage.setItem("flashback_setup_dismissed", "1");
      closeModelManager();
    });

    el.mmCategoryTabs.addEventListener("click", (e) => {
      const btn = e.target.closest(".chip[data-cat]");
      if (!btn || !mmState.lastData) return;
      mmState.category = btn.dataset.cat || "all";
      el.mmCategoryTabs.querySelectorAll(".chip[data-cat]").forEach((c) => {
        c.classList.toggle("active", c === btn);
      });
      renderModelManager(mmState.lastData);
    });

    el.mmSelectRecommendedBtn.addEventListener("click", selectRecommendedPack);
    el.mmClearSelectionBtn.addEventListener("click", () => {
      mmState.selectedIds.clear();
      if (mmState.lastData) renderModelManager(mmState.lastData);
    });

    el.mmDownloadSelectedBtn.addEventListener("click", () => {
      startModelDownloads(Array.from(mmState.selectedIds));
    });

    el.mmModelsGrid.addEventListener("change", (e) => {
      const cb = e.target.closest("[data-mm-check]");
      if (!cb) return;
      const mid = cb.dataset.mmCheck;
      if (cb.checked) mmState.selectedIds.add(mid);
      else mmState.selectedIds.delete(mid);
      const card = cb.closest(".mm-card");
      if (card) card.classList.toggle("is-selected", cb.checked);
      updateModelSelectionSummary();
    });

    el.mmModelsGrid.addEventListener("click", async (e) => {
      const singleBtn = e.target.closest("[data-mm-single]");
      if (singleBtn) {
        startModelDownloads([singleBtn.dataset.mmSingle]);
        return;
      }
      const resumeBtn = e.target.closest("[data-mm-resume]");
      if (resumeBtn) {
        startModelDownloads([resumeBtn.dataset.mmResume]);
        return;
      }
      const pauseBtn = e.target.closest("[data-mm-pause]");
      if (pauseBtn) {
        pauseBtn.disabled = true;
        try {
          await apiFetch("/api/models/local/pause", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ model_id: pauseBtn.dataset.mmPause }),
          });
          await refreshModelManager();
        } catch (err) {
          pauseBtn.disabled = false;
          const msg = String(err.message || "");
          if (msg.includes("405") || msg.includes("404") || msg.includes("Not Allowed")) {
            showToast("Serveur obsolète : faites clic droit sur l'icône Flashback → Redémarrer le serveur.", 5000);
          } else {
            showToast(`Pause impossible : ${msg}`, 4000);
          }
        }
        return;
      }
      const cancelBtn = e.target.closest("[data-mm-cancel]");
      if (cancelBtn) {
        cancelBtn.disabled = true;
        try {
          await apiFetch("/api/models/local/cancel", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ model_id: cancelBtn.dataset.mmCancel }),
          });
          await refreshModelManager();
        } catch (err) {
          cancelBtn.disabled = false;
          showToast(`Annulation impossible : ${err.message}`, 4000);
        }
        return;
      }
      const actBtn = e.target.closest("[data-mm-activate]");
      if (actBtn) {
        try {
          await apiFetch("/api/models/local/activate", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ model_id: actBtn.dataset.mmActivate }),
          });
          await refreshModelManager();
          await refreshHealth();
          showToast("Modèle activé.");
        } catch (err) {
          showToast(`Erreur : ${err.message}`);
        }
        return;
      }
      const delBtn = e.target.closest("[data-mm-delete]");
      if (delBtn) {
        await apiFetch(`/api/models/local/${encodeURIComponent(delBtn.dataset.mmDelete)}`, {
          method: "DELETE",
        });
        await refreshModelManager();
        await refreshHealth();
        showToast("Modèle supprimé du disque.");
      }
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        closeDetailModal();
        closeResetModal();
        closeModelManager();
      }
    });
  }

  // -------------------------------------------------------------------------
  // Init
  // -------------------------------------------------------------------------
  async function init() {
    bindEvents();
    updateDateFilterUi();
    const health = await refreshHealth();
    if (
      health &&
      health.ai_status &&
      health.ai_status.needs_setup &&
      !localStorage.getItem("flashback_setup_dismissed")
    ) {
      openModelManager({ preselectRecommended: true });
    }
    await refreshHistogram();
    await loadTimeline(false);
    checkAppUpdate({ force: false, notify: false });
    setInterval(refreshHealth, 12000);
  }

  init();
})();
