const BACKEND_URL = "http://127.0.0.1:8765";
const DWELL_MS = 3000;
const FETCH_TIMEOUT_MS = 8000;

const SYSTEM_PREFIXES = [
  "chrome://",
  "brave://",
  "edge://",
  "opera://",
  "vivaldi://",
  "about:",
  "chrome-extension://",
  "moz-extension://",
  "devtools://",
  "view-source:",
  "file://",
];

const DEFAULT_SETTINGS = {
  excluded_domains: [
    "1password.com",
    "bitwarden.com",
    "lastpass.com",
    "dashlane.com",
    "accounts.google.com",
    "login.microsoftonline.com",
    "paypal.com",
  ],
  capture_paused: false,
  youtube_interval_seconds: 60,
};

let cachedSettings = { ...DEFAULT_SETTINGS };
const pendingTimers = new Map(); // tabId -> { timerId, url }
const lastCapturedByTab = new Map(); // tabId -> { url, timestamp }
const checkedYouTubeByTab = new Map(); // tabId -> videoId
const lastFrameHashByVideo = new Map(); // videoId -> string
const capturedSocialFeeds = new Set(); // feedKey captured in current browser session
const capturedFeedVideoKeys = new Set(); // videoKey captured in current browser session

async function hasCapturedFeedVideo(videoKey) {
  if (!videoKey) return false;
  if (capturedFeedVideoKeys.has(videoKey)) return true;
  try {
    if (chrome.storage && chrome.storage.session) {
      const data = await chrome.storage.session.get("flashback_feed_videos");
      const list = Array.isArray(data && data.flashback_feed_videos) ? data.flashback_feed_videos : [];
      for (const item of list) capturedFeedVideoKeys.add(item);
      return capturedFeedVideoKeys.has(videoKey);
    }
  } catch {
    // Ignore storage.session unavailability
  }
  return false;
}

async function markFeedVideoCaptured(videoKey) {
  if (!videoKey) return;
  capturedFeedVideoKeys.add(videoKey);
  try {
    if (chrome.storage && chrome.storage.session) {
      await chrome.storage.session.set({
        flashback_feed_videos: Array.from(capturedFeedVideoKeys).slice(-200),
      });
    }
  } catch {
    // Ignore storage.session unavailability
  }
}

function getSocialFeedKey(urlStr) {
  try {
    const u = new URL(urlStr);
    let host = (u.hostname || "").toLowerCase();
    for (const p of ["www.", "m.", "web.", "mobile.", "old."]) {
      if (host.startsWith(p)) {
        host = host.slice(p.length);
        break;
      }
    }
    const path = (u.pathname || "/").replace(/\/+$/, "") || "/";
    if (host === "facebook.com") {
      if (path === "/watch" && u.searchParams.has("v")) return null;
      if (["/", "/home.php", "/watch", "/reels", "/friends", "/bookmarks", "/notifications"].includes(path)) {
        return `${host}::${path}`;
      }
      return null;
    }
    if (host === "instagram.com") {
      return ["/", "/explore", "/reels"].includes(path) ? `${host}::${path}` : null;
    }
    if (host === "x.com" || host === "twitter.com") {
      return ["/", "/home", "/explore", "/following", "/notifications"].includes(path) ? `x.com::${path}` : null;
    }
    if (host === "linkedin.com") {
      return ["/", "/feed"].includes(path) ? `${host}::${path}` : null;
    }
    if (host === "tiktok.com") {
      return ["/", "/foryou", "/following", "/explore"].includes(path) ? `${host}::${path}` : null;
    }
    if (host === "reddit.com") {
      return ["/", "/best", "/hot", "/new", "/top", "/r/popular", "/r/all"].includes(path) ? `${host}::${path}` : null;
    }
    if (host === "threads.net" || host === "threads.com") {
      return ["/", "/for_you", "/following"].includes(path) ? `threads.net::${path}` : null;
    }
  } catch {
    return null;
  }
  return null;
}

async function hasCapturedSocialFeed(feedKey) {
  if (!feedKey) return false;
  if (capturedSocialFeeds.has(feedKey)) return true;
  try {
    if (chrome.storage && chrome.storage.session) {
      const data = await chrome.storage.session.get("flashback_social_feeds");
      const list = Array.isArray(data && data.flashback_social_feeds) ? data.flashback_social_feeds : [];
      for (const item of list) capturedSocialFeeds.add(item);
      return capturedSocialFeeds.has(feedKey);
    }
  } catch {
    // Ignore storage.session unavailability
  }
  return false;
}

async function markSocialFeedCaptured(feedKey) {
  if (!feedKey) return;
  capturedSocialFeeds.add(feedKey);
  try {
    if (chrome.storage && chrome.storage.session) {
      await chrome.storage.session.set({ flashback_social_feeds: Array.from(capturedSocialFeeds) });
    }
  } catch {
    // Ignore storage.session unavailability
  }
}

// ---------------------------------------------------------------------------
// Network & Settings Helpers
// ---------------------------------------------------------------------------

async function fetchJsonWithTimeout(url, options = {}, timeoutMs = FETCH_TIMEOUT_MS) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const resp = await fetch(url, {
      ...options,
      signal: controller.signal,
    });
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status}`);
    }
    return await resp.json();
  } finally {
    clearTimeout(timer);
  }
}

async function syncSettingsFromBackend() {
  try {
    const data = await fetchJsonWithTimeout(`${BACKEND_URL}/api/settings`, {}, 3500);
    if (data && data.settings) {
      cachedSettings = {
        excluded_domains: Array.isArray(data.settings.excluded_domains)
          ? data.settings.excluded_domains
          : DEFAULT_SETTINGS.excluded_domains,
        capture_paused: Boolean(data.settings.capture_paused),
        youtube_interval_seconds: Number(data.settings.youtube_interval_seconds) || 60,
      };
      await chrome.storage.local.set({ flashback_settings: cachedSettings });
    }
  } catch {
    // Backend offline: keep cached settings from storage
    try {
      const stored = await chrome.storage.local.get("flashback_settings");
      if (stored && stored.flashback_settings) {
        cachedSettings = { ...DEFAULT_SETTINGS, ...stored.flashback_settings };
      }
    } catch {
      // Ignore storage error
    }
  }
}

// ---------------------------------------------------------------------------
// Privacy & URL Filtering
// ---------------------------------------------------------------------------

function isSystemOrUnsupportedUrl(url) {
  if (!url || typeof url !== "string") return true;
  const lower = url.toLowerCase();
  if (SYSTEM_PREFIXES.some((prefix) => lower.startsWith(prefix))) {
    return true;
  }
  if (!lower.startsWith("http://") && !lower.startsWith("https://")) {
    return true;
  }
  try {
    const u = new URL(url);
    if (
      (u.hostname === "127.0.0.1" || u.hostname === "localhost") &&
      u.port === "8765"
    ) {
      return true;
    }
  } catch {
    return true;
  }
  return false;
}

function getHostnameWithoutWww(url) {
  try {
    const host = new URL(url).hostname.toLowerCase();
    return host.startsWith("www.") ? host.slice(4) : host;
  } catch {
    return "";
  }
}

function isDomainExcluded(url) {
  const host = getHostnameWithoutWww(url);
  if (!host) return true;
  if (host === "chromewebstore.google.com") return true;

  for (const raw of cachedSettings.excluded_domains || []) {
    const clean = String(raw || "").trim().toLowerCase().replace(/^\*\./, "");
    if (!clean) continue;
    if (host === clean || host.endsWith(`.${clean}`)) {
      return true;
    }
  }
  return false;
}

function extractYouTubeVideoId(url) {
  try {
    const u = new URL(url);
    const host = u.hostname.toLowerCase();
    if (
      (host === "www.youtube.com" || host === "youtube.com" || host === "m.youtube.com") &&
      u.pathname === "/watch"
    ) {
      return u.searchParams.get("v");
    }
  } catch {
    return null;
  }
  return null;
}

function canCaptureTab(tab) {
  if (!tab || tab.id === undefined) return false;
  if (tab.incognito === true) return false;
  if (cachedSettings.capture_paused) return false;
  if (isSystemOrUnsupportedUrl(tab.url)) return false;
  if (isDomainExcluded(tab.url)) return false;
  return true;
}

// ---------------------------------------------------------------------------
// Capture Helpers
// ---------------------------------------------------------------------------

async function safeCaptureVisibleTab(windowId) {
  try {
    return await chrome.tabs.captureVisibleTab(windowId, {
      format: "jpeg",
      quality: 80,
    });
  } catch {
    return null;
  }
}

function isPdfTabUrl(url) {
  if (!url) return false;
  const clean = url.split("#")[0].split("?")[0].toLowerCase();
  return clean.endsWith(".pdf");
}

async function sendTabMessageWithRetry(tabId, message) {
  try {
    return await chrome.tabs.sendMessage(tabId, message);
  } catch {
    try {
      const tab = await chrome.tabs.get(tabId);
      if (!canCaptureTab(tab)) return null;
      await chrome.scripting.executeScript({
        target: { tabId },
        files: ["content.js"],
      });
      return await chrome.tabs.sendMessage(tabId, message);
    } catch {
      return null;
    }
  }
}

async function computeDataUrlHash(dataUrl) {
  if (!dataUrl) return "";
  try {
    const bytes = new TextEncoder().encode(dataUrl);
    const digest = await crypto.subtle.digest("SHA-256", bytes);
    const arr = Array.from(new Uint8Array(digest));
    return `${dataUrl.length}:${arr.slice(0, 8).map((b) => b.toString(16).padStart(2, "0")).join("")}`;
  } catch {
    return `${dataUrl.length}:${dataUrl.slice(-64)}`;
  }
}

async function captureClassicWebPage(tab) {
  const feedKey = getSocialFeedKey(tab.url);
  if (feedKey && (await hasCapturedSocialFeed(feedKey))) {
    return;
  }

  const prev = lastCapturedByTab.get(tab.id);
  if (prev && prev.url === tab.url && Date.now() - prev.timestamp < 60000) {
    return;
  }

  const urlIsPdf = isPdfTabUrl(tab.url);
  const extracted = await sendTabMessageWithRetry(tab.id, { type: "EXTRACT_PAGE" });
  const isPdf = Boolean((extracted && extracted.is_pdf) || urlIsPdf);
  const isVideo = Boolean(!isPdf && extracted && extracted.is_video_page);
  if (!isPdf && !isVideo && (!extracted || (!extracted.text && !extracted.title))) {
    return;
  }

  const targetUrl = (extracted && extracted.url) || tab.url;
  // Re-verify URL hasn't changed while extracting
  if (isSystemOrUnsupportedUrl(targetUrl) || isDomainExcluded(targetUrl)) {
    return;
  }

  const imageBase64 = await safeCaptureVisibleTab(tab.windowId);

  try {
    await fetchJsonWithTimeout(
      `${BACKEND_URL}/api/capture`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          source_type: isPdf ? "pdf" : isVideo ? "video" : "web",
          url: targetUrl,
          title: (extracted && extracted.title) || tab.title || targetUrl,
          text: (extracted && extracted.text) || "",
          image_base64: imageBase64,
          is_image_page: Boolean(!isVideo && extracted && extracted.is_image_page),
          is_video_page: isVideo,
          is_pdf: isPdf,
        }),
      },
      60000
    );
    lastCapturedByTab.set(tab.id, { url: tab.url, timestamp: Date.now() });
    if (feedKey) {
      await markSocialFeedCaptured(feedKey);
    }
  } catch {
    // Backend offline: silently ignore without crashing service worker
  }
}

async function handleYouTubeWatch(tab, videoId) {
  if (checkedYouTubeByTab.get(tab.id) === videoId) {
    return;
  }

  const meta = await sendTabMessageWithRetry(tab.id, { type: "GET_YOUTUBE_META" });
  const title =
    (meta && meta.title) ||
    (tab.title || "").replace(/\s*-\s*YouTube\s*$/i, "").trim() ||
    `YouTube (${videoId})`;
  const imageBase64 = await safeCaptureVisibleTab(tab.windowId);

  try {
    const res = await fetchJsonWithTimeout(
      `${BACKEND_URL}/api/youtube/check`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          video_id: videoId,
          title,
          url: `https://www.youtube.com/watch?v=${videoId}`,
          image_base64: imageBase64,
          transcript_segments: meta && meta.transcript_segments ? meta.transcript_segments : null,
          transcript_language: meta && meta.transcript_language ? meta.transcript_language : null,
        }),
      },
      60000
    );

    checkedYouTubeByTab.set(tab.id, videoId);

    if (res && (res.mode === "frames" || res.mode === "error")) {
      await sendTabMessageWithRetry(tab.id, {
        type: "START_YOUTUBE_FRAMES",
        videoId,
        intervalSeconds: res.interval_seconds || cachedSettings.youtube_interval_seconds || 60,
        enableLiveCaptions: true,
      });
    } else {
      await sendTabMessageWithRetry(tab.id, { type: "STOP_YOUTUBE_FRAMES" });
    }
  } catch {
    // Backend offline: do not mark checked so next visit can retry
  }
}

// ---------------------------------------------------------------------------
// Dwell Scheduling (3s active presence)
// ---------------------------------------------------------------------------

function clearPendingTimer(tabId) {
  const existing = pendingTimers.get(tabId);
  if (existing) {
    clearTimeout(existing.timerId);
    pendingTimers.delete(tabId);
  }
}

function scheduleCapture(tabId, expectedUrl) {
  clearPendingTimer(tabId);
  if (!expectedUrl || isSystemOrUnsupportedUrl(expectedUrl) || isDomainExcluded(expectedUrl)) {
    return;
  }
  if (cachedSettings.capture_paused) {
    return;
  }

  const timerId = setTimeout(async () => {
    pendingTimers.delete(tabId);
    try {
      const tab = await chrome.tabs.get(tabId);
      if (!tab || !tab.active || tab.url !== expectedUrl) return;
      if (!canCaptureTab(tab)) return;

      const win = await chrome.windows.get(tab.windowId);
      if (!win || win.incognito || win.state === "minimized") return;

      const ytVideoId = extractYouTubeVideoId(tab.url);
      if (ytVideoId) {
        await handleYouTubeWatch(tab, ytVideoId);
      } else {
        checkedYouTubeByTab.delete(tabId);
        await captureClassicWebPage(tab);
      }
    } catch {
      // Tab closed or unavailable before dwell completed
    }
  }, DWELL_MS);

  pendingTimers.set(tabId, { timerId, url: expectedUrl });
}

// ---------------------------------------------------------------------------
// Chrome Event Listeners
// ---------------------------------------------------------------------------

async function openFlashbackTab() {
  const timelineUrl = chrome.runtime.getURL("timeline.html");
  const tabs = await chrome.tabs.query({ url: timelineUrl });
  if (tabs && tabs.length > 0) {
    const existing = tabs[0];
    await chrome.tabs.update(existing.id, { active: true });
    if (existing.windowId !== undefined) {
      await chrome.windows.update(existing.windowId, { focused: true });
    }
    return;
  }
  await chrome.tabs.create({ url: timelineUrl });
}

function registerContextMenus() {
  if (!chrome.contextMenus) return;
  try {
    chrome.contextMenus.removeAll(() => {
      chrome.contextMenus.create({
        id: "flashback-capture-page",
        title: "Mémoriser cette page dans Flashback",
        contexts: ["page", "link", "video", "audio"],
      });
      chrome.contextMenus.create({
        id: "flashback-capture-selection",
        title: "Mémoriser la sélection dans Flashback",
        contexts: ["selection"],
      });
      chrome.contextMenus.create({
        id: "flashback-capture-image",
        title: "Mémoriser cette image dans Flashback",
        contexts: ["image"],
      });
    });
  } catch {
    // Ignore context menu registration errors
  }
}

async function flashActionBadge(text, color) {
  try {
    await chrome.action.setBadgeBackgroundColor({ color });
    await chrome.action.setBadgeText({ text });
    setTimeout(() => {
      chrome.action.setBadgeText({ text: "" }).catch(() => {});
    }, 2200);
  } catch {
    // Ignore badge errors
  }
}

chrome.runtime.onInstalled.addListener(() => {
  syncSettingsFromBackend();
  registerContextMenus();
  chrome.alarms.create("flashback_sync_settings", { periodInMinutes: 2 });
});

chrome.runtime.onStartup.addListener(() => {
  syncSettingsFromBackend();
  registerContextMenus();
  chrome.alarms.create("flashback_sync_settings", { periodInMinutes: 2 });
});

chrome.alarms.onAlarm.addListener((alarm) => {
  if (alarm.name === "flashback_sync_settings") {
    syncSettingsFromBackend();
  }
});

chrome.action.onClicked.addListener(openFlashbackTab);

if (chrome.commands) {
  chrome.commands.onCommand.addListener((command) => {
    if (command === "open-flashback") {
      openFlashbackTab();
    }
  });
}

if (chrome.contextMenus) {
  chrome.contextMenus.onClicked.addListener(async (info, tab) => {
    if (!tab || tab.incognito || !tab.url || isSystemOrUnsupportedUrl(tab.url)) {
      return;
    }
    const imageBase64 = await safeCaptureVisibleTab(tab.windowId);
    let payload = null;
    if (info.menuItemId === "flashback-capture-selection") {
      payload = {
        url: info.pageUrl || tab.url,
        title: tab.title || tab.url,
        text: (info.selectionText || "").trim(),
        image_base64: imageBase64,
        is_image_page: false,
        is_pdf: isPdfTabUrl(tab.url),
        force: true,
      };
    } else if (info.menuItemId === "flashback-capture-image") {
      payload = {
        url: info.pageUrl || tab.url,
        title: tab.title || info.srcUrl || tab.url,
        text: info.srcUrl || "",
        image_base64: imageBase64,
        is_image_page: true,
        is_pdf: false,
        force: true,
      };
    } else if (info.menuItemId === "flashback-capture-page") {
      const extracted = await sendTabMessageWithRetry(tab.id, {
        type: "EXTRACT_PAGE",
      });
      const isPdf = Boolean((extracted && extracted.is_pdf) || isPdfTabUrl(tab.url));
      const isVideo = Boolean(!isPdf && extracted && extracted.is_video_page);
      payload = {
        source_type: isPdf ? "pdf" : isVideo ? "video" : "web",
        url: (extracted && extracted.url) || tab.url,
        title: (extracted && extracted.title) || tab.title || tab.url,
        text: (extracted && extracted.text) || "",
        image_base64: imageBase64,
        is_image_page: Boolean(!isVideo && extracted && extracted.is_image_page),
        is_video_page: isVideo,
        is_pdf: isPdf,
        force: true,
      };
    }
    if (!payload) return;
    try {
      await fetchJsonWithTimeout(
        `${BACKEND_URL}/api/capture`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        },
        60000
      );
      flashActionBadge("OK", "#16a34a");
    } catch {
      flashActionBadge("ERR", "#dc2626");
    }
  });
}

chrome.tabs.onUpdated.addListener((tabId, changeInfo, tab) => {
  if (!tab || !tab.active) return;

  if (changeInfo.url) {
    const ytId = extractYouTubeVideoId(changeInfo.url);
    if (!ytId || checkedYouTubeByTab.get(tabId) !== ytId) {
      checkedYouTubeByTab.delete(tabId);
    }
  }

  if (changeInfo.status === "complete" || (changeInfo.url && tab.status === "complete")) {
    if (canCaptureTab(tab)) {
      scheduleCapture(tabId, tab.url);
    } else {
      clearPendingTimer(tabId);
    }
  }
});

chrome.tabs.onActivated.addListener(async ({ tabId }) => {
  // Cancel timers on other tabs to avoid capturing background tabs
  for (const [otherTabId] of pendingTimers) {
    if (otherTabId !== tabId) {
      clearPendingTimer(otherTabId);
    }
  }

  try {
    const tab = await chrome.tabs.get(tabId);
    if (tab && tab.status === "complete" && canCaptureTab(tab)) {
      scheduleCapture(tabId, tab.url);
    }
  } catch {
    // Ignore invalid tab
  }
});

chrome.tabs.onRemoved.addListener((tabId) => {
  clearPendingTimer(tabId);
  lastCapturedByTab.delete(tabId);
  checkedYouTubeByTab.delete(tabId);
});

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (!message || !message.type) return false;

  if (message.type === "SETTINGS_UPDATED") {
    lastCapturedByTab.clear();
    syncSettingsFromBackend().then(() => sendResponse({ ok: true }));
    return true;
  }

  if (message.type === "DATA_RESET") {
    lastCapturedByTab.clear();
    checkedYouTubeByTab.clear();
    lastFrameHashByVideo.clear();
    sendResponse({ ok: true });
    return false;
  }

  if (message.type === "SPA_URL_CHANGED" && sender.tab) {
    const tab = sender.tab;
    const newUrl = message.url || tab.url;
    const ytId = extractYouTubeVideoId(newUrl);
    if (!ytId || checkedYouTubeByTab.get(tab.id) !== ytId) {
      checkedYouTubeByTab.delete(tab.id);
    }
    if (tab.active && !tab.incognito && !cachedSettings.capture_paused) {
      scheduleCapture(tab.id, newUrl);
    }
    return false;
  }

  if (message.type === "SOCIAL_FEED_VIDEO_PLAY" && sender.tab) {
    (async () => {
      const tab = sender.tab;
      if (!tab.active || !canCaptureTab(tab) || cachedSettings.capture_paused) return;
      const { url, title, text, videoKey } = message;
      const targetUrl = url || tab.url;
      if (!targetUrl || isSystemOrUnsupportedUrl(targetUrl) || isDomainExcluded(targetUrl)) return;
      if (videoKey && (await hasCapturedFeedVideo(videoKey))) return;

      const imageBase64 = await safeCaptureVisibleTab(tab.windowId);
      try {
        await fetchJsonWithTimeout(
          `${BACKEND_URL}/api/capture`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              source_type: "video",
              url: targetUrl,
              title: title || tab.title || targetUrl,
              text: text || "",
              image_base64: imageBase64,
              is_image_page: false,
              is_video_page: true,
              is_pdf: false,
              video_key: videoKey || null,
            }),
          },
          60000
        );
        if (videoKey) {
          await markFeedVideoCaptured(videoKey);
        }
      } catch {
        // Backend offline: silently ignore
      }
    })();
    return false;
  }

  if (message.type === "YOUTUBE_LIVE_CAPTIONS" && sender.tab) {
    (async () => {
      const tab = sender.tab;
      if (!canCaptureTab(tab)) return;
      const { videoId, title, segments } = message;
      if (!videoId || !Array.isArray(segments) || segments.length === 0) return;
      const imageBase64 = tab.active ? await safeCaptureVisibleTab(tab.windowId) : null;
      try {
        await fetchJsonWithTimeout(
          `${BACKEND_URL}/api/youtube/caption-append`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              video_id: videoId,
              title: title || tab.title || `YouTube (${videoId})`,
              image_base64: imageBase64,
              segments,
            }),
          },
          20000
        );
      } catch {
        // Ignore network errors safely
      }
    })();
    return false;
  }

  if (message.type === "YOUTUBE_FRAME_TICK" && sender.tab) {
    (async () => {
      const tab = sender.tab;
      if (!tab.active || !canCaptureTab(tab)) return;
      const { videoId, title, currentTime } = message;
      if (!videoId) return;

      const imageBase64 = await safeCaptureVisibleTab(tab.windowId);
      if (!imageBase64) return;

      const frameHash = await computeDataUrlHash(imageBase64);
      if (lastFrameHashByVideo.get(videoId) === frameHash) {
        return;
      }
      lastFrameHashByVideo.set(videoId, frameHash);

      const sec = Math.max(0, Math.floor(Number(currentTime) || 0));
      const deepLink = `https://www.youtube.com/watch?v=${videoId}&t=${sec}s`;

      try {
        await fetchJsonWithTimeout(
          `${BACKEND_URL}/api/capture`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              source_type: "youtube_frame",
              video_id: videoId,
              title: title || tab.title || `YouTube (${videoId})`,
              url: deepLink,
              timestamp_sec: sec,
              image_base64: imageBase64,
            }),
          },
          30000
        );
      } catch {
        // Backend offline or timeout: ignore safely
      }
    })();
    return false;
  }

  return false;
});
