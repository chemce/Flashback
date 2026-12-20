(() => {
  if (
    location.protocol === "chrome-extension:" ||
    location.origin === "http://127.0.0.1:8765" ||
    location.origin === "http://localhost:8765"
  ) {
    return;
  }

  function isContextValid() {
    try {
      return typeof chrome !== "undefined" && Boolean(chrome.runtime && chrome.runtime.id);
    } catch {
      return false;
    }
  }

  if (!isContextValid()) return;

  if (typeof window.__flashbackTeardown === "function") {
    try {
      window.__flashbackTeardown();
    } catch {
      // Ignore stale teardown error
    }
  }

  const MAX_TEXT_CHARS = 25000;
  const SKIP_TAGS = new Set([
    "SCRIPT",
    "STYLE",
    "NOSCRIPT",
    "SVG",
    "CANVAS",
    "IFRAME",
    "NAV",
    "FOOTER",
    "ASIDE",
    "TEMPLATE",
    "INPUT",
    "TEXTAREA",
    "SELECT",
    "OPTION",
    "BUTTON",
  ]);

  let lastUrl = location.href;
  let ytTimerId = null;
  let ytInitialTimerId = null;
  let spaTimerId = null;
  let ytActiveVideoId = null;
  let tornDown = false;

  function stopYouTubeFrames() {
    if (ytInitialTimerId !== null) {
      clearTimeout(ytInitialTimerId);
      ytInitialTimerId = null;
    }
    if (ytTimerId !== null) {
      clearInterval(ytTimerId);
      ytTimerId = null;
    }
    ytActiveVideoId = null;
  }

  function teardown() {
    if (tornDown) return;
    tornDown = true;
    stopYouTubeFrames();
    if (spaTimerId !== null) {
      clearInterval(spaTimerId);
      spaTimerId = null;
    }
    window.removeEventListener("popstate", notifyIfUrlChanged);
    window.removeEventListener("hashchange", notifyIfUrlChanged);
    document.removeEventListener("yt-navigate-finish", notifyIfUrlChanged);
    try {
      if (isContextValid() && chrome.runtime.onMessage.hasListener(onRuntimeMessage)) {
        chrome.runtime.onMessage.removeListener(onRuntimeMessage);
      }
    } catch {
      // Context already invalidated
    }
  }

  window.__flashbackTeardown = teardown;

  function safeSendMessage(payload) {
    if (tornDown || !isContextValid()) {
      teardown();
      return;
    }
    try {
      const maybePromise = chrome.runtime.sendMessage(payload);
      if (maybePromise && typeof maybePromise.catch === "function") {
        maybePromise.catch(() => {
          if (!isContextValid()) teardown();
        });
      }
    } catch {
      teardown();
    }
  }

  function isElementHidden(el) {
    if (!el || el.nodeType !== Node.ELEMENT_NODE) return false;
    if (el.hasAttribute("hidden") || el.getAttribute("aria-hidden") === "true") {
      return true;
    }
    const style = window.getComputedStyle(el);
    return style.display === "none" || style.visibility === "hidden";
  }

  const HEADING_PREFIX = {
    H1: "# ",
    H2: "## ",
    H3: "### ",
    H4: "#### ",
  };
  const BLOCK_TAGS = new Set([
    "H1", "H2", "H3", "H4", "H5", "H6",
    "P", "SECTION", "ARTICLE", "LI", "BLOCKQUOTE", "PRE", "TR", "DIV", "HEADER", "MAIN",
  ]);

  function collectTextFromRoot(rootEl) {
    if (!rootEl) return "";
    const out = [];
    const seenHeadings = new Set();

    function walk(node) {
      if (!node) return;
      if (node.nodeType === Node.TEXT_NODE) {
        const txt = (node.nodeValue || "").replace(/\s+/g, " ").trim();
        if (txt) out.push(txt);
        return;
      }
      if (node.nodeType !== Node.ELEMENT_NODE) return;
      if (SKIP_TAGS.has(node.tagName)) return;
      const role = node.getAttribute("role");
      if (role === "navigation" || role === "contentinfo" || role === "menu") return;
      if (isElementHidden(node)) return;

      const tag = node.tagName;
      const hPrefix = HEADING_PREFIX[tag];
      if (hPrefix) {
        const hText = (node.innerText || node.textContent || "").replace(/\s+/g, " ").trim();
        if (hText && hText.length <= 180 && !seenHeadings.has(hText)) {
          seenHeadings.add(hText);
          out.push(`\n\n${hPrefix}${hText}\n\n`);
        }
        return;
      }

      const isBlock = BLOCK_TAGS.has(tag);
      if (isBlock) out.push("\n\n");
      for (const child of node.childNodes) {
        walk(child);
      }
      if (isBlock) out.push("\n\n");
    }

    walk(rootEl);
    return out
      .join(" ")
      .replace(/[ \t]*\n[ \t]*/g, "\n")
      .replace(/\n{3,}/g, "\n\n")
      .replace(/[ \t]{2,}/g, " ")
      .trim();
  }

  function collectImageDescriptions(rootEl) {
    if (!rootEl) {
      return {
        descriptions: [],
        hasLargeVisibleImage: false,
        largeImageCount: 0,
        visibleImageArea: 0,
      };
    }
    const seen = new Set();
    const descriptions = [];
    let hasLargeVisibleImage = false;
    let largeImageCount = 0;
    let visibleImageArea = 0;
    let totalLen = 0;

    const pushCandidate = (raw) => {
      const clean = (raw || "").replace(/\s+/g, " ").trim();
      if (clean.length < 3 || seen.has(clean.toLowerCase())) return;
      if (totalLen >= 3000) return;
      seen.add(clean.toLowerCase());
      descriptions.push(clean);
      totalLen += clean.length + 3;
    };

    const imgs = rootEl.querySelectorAll("img");
    for (const img of imgs) {
      if (isElementHidden(img)) continue;
      const rect = img.getBoundingClientRect();
      const w = rect.width || img.naturalWidth || 0;
      const h = rect.height || img.naturalHeight || 0;
      if (w > 0 && h > 0 && (w < 48 || h < 48)) {
        continue;
      }
      if (w >= 200 && h >= 140) {
        hasLargeVisibleImage = true;
        largeImageCount += 1;
      }
      if (w >= 64 && h >= 64) {
        visibleImageArea += w * h;
      }

      pushCandidate(img.getAttribute("alt"));
      pushCandidate(img.getAttribute("title"));
      pushCandidate(img.getAttribute("aria-label"));
      const figure = img.closest("figure");
      if (figure) {
        const cap = figure.querySelector("figcaption");
        if (cap && cap.textContent) pushCandidate(cap.textContent);
      }
    }

    const roleImgs = rootEl.querySelectorAll('[role="img"][aria-label]');
    for (const el of roleImgs) {
      if (isElementHidden(el)) continue;
      const rect = el.getBoundingClientRect();
      if (rect.width >= 200 && rect.height >= 140) {
        hasLargeVisibleImage = true;
        largeImageCount += 1;
        visibleImageArea += rect.width * rect.height;
      }
      pushCandidate(el.getAttribute("aria-label"));
    }

    return { descriptions, hasLargeVisibleImage, largeImageCount, visibleImageArea };
  }

  function extractFilenameHint(urlStr) {
    try {
      const pathname = new URL(urlStr).pathname || "";
      const last = pathname.split("/").filter(Boolean).pop() || "";
      const stem = last.replace(/\.[a-z0-9]{2,5}$/i, "");
      const cleaned = decodeURIComponent(stem)
        .replace(/[-_+]+/g, " ")
        .replace(/\s+/g, " ")
        .trim();
      return cleaned.length >= 3 ? cleaned : "";
    } catch {
      return "";
    }
  }

  function isSocialOrVideoUrl(urlStr) {
    try {
      const u = new URL(urlStr);
      const host = u.hostname.toLowerCase();
      const path = u.pathname.toLowerCase();
      if (host.includes("youtu.be") && path.length > 1) return true;
      if (host.includes("youtube.com") && (path.includes("/watch") || path.includes("/shorts/") || path.includes("/live/"))) {
        return true;
      }
      if (host.includes("vimeo.com") || host.includes("twitch.tv") || host.includes("dailymotion.com") || host.includes("kick.com")) {
        return path.length > 1;
      }
      if (host.includes("fb.watch")) return true;
      if (host.includes("facebook.com")) {
        if (
          path.includes("/reel/") ||
          path.includes("/reels/") ||
          path.includes("/watch") ||
          path.includes("/videos/") ||
          path.includes("/video.php")
        ) {
          return true;
        }
      }
      if (host.includes("instagram.com")) {
        if (path.includes("/reel/") || path.includes("/reels/") || path.includes("/tv/")) {
          return true;
        }
      }
      if (host.includes("vm.tiktok.com") || host.includes("vt.tiktok.com")) return true;
      if (host.includes("tiktok.com") && !path.includes("/photo/")) {
        if (
          path.includes("/video/") ||
          path.includes("/live") ||
          path === "/" ||
          path.startsWith("/following") ||
          path.startsWith("/foryou") ||
          path.startsWith("/explore")
        ) {
          return true;
        }
      }
      return /\.(mp4|webm|mov|m3u8)(\?|$)/i.test(urlStr);
    } catch {
      return false;
    }
  }

  function detectVideoContext() {
    const urlIsVideo = isSocialOrVideoUrl(location.href);
    const videos = Array.from(document.querySelectorAll("video"));
    const vw = window.innerWidth || 1280;
    const vh = window.innerHeight || 720;
    const viewportArea = Math.max(1, vw * vh);

    let activeVideo = null;
    let isPlayingVideo = false;
    let visibleVideoArea = 0;
    let maxVideoHeight = 0;

    for (const v of videos) {
      if (isElementHidden(v)) continue;
      const rect = v.getBoundingClientRect();
      if (rect.width < 150 || rect.height < 140) continue;
      if (rect.bottom <= 0 || rect.top >= vh || rect.right <= 0 || rect.left >= vw) continue;

      visibleVideoArea += rect.width * rect.height;
      if (rect.height > maxVideoHeight) maxVideoHeight = rect.height;

      const playing = !v.paused && !v.ended && v.readyState >= 2;
      if (playing && !isPlayingVideo) {
        activeVideo = v;
        isPlayingVideo = true;
      } else if (!activeVideo) {
        activeVideo = v;
      }
    }

    const dialogRoot = activeVideo ? activeVideo.closest('[role="dialog"], [aria-modal="true"]') : null;
    const host = (location.hostname || "").toLowerCase();
    const isSocialHost =
      host.includes("facebook.com") ||
      host.includes("instagram.com") ||
      host.includes("tiktok.com") ||
      host.includes("x.com") ||
      host.includes("twitter.com") ||
      host.includes("reddit.com") ||
      host.includes("threads.net");

    const hasProminentVideo = Boolean(
      activeVideo &&
        (Boolean(dialogRoot) ||
          isPlayingVideo ||
          visibleVideoArea >= viewportArea * 0.14 ||
          maxVideoHeight >= 340 ||
          isSocialHost)
    );

    const videoHint = activeVideo
      ? (activeVideo.getAttribute("aria-label") || activeVideo.getAttribute("title") || "").trim()
      : "";

    return {
      urlIsVideo,
      hasProminentVideo,
      isPlayingVideo,
      isSocialHost,
      dialogRoot,
      videoHint,
    };
  }

  function extractPageContent() {
    const isDirectImage =
      Boolean(document.contentType && document.contentType.toLowerCase().startsWith("image/")) ||
      /\.(jpe?g|png|webp|gif|avif|bmp)$/i.test(location.pathname || "");

    const videoCtx = detectVideoContext();

    const mainCandidate =
      videoCtx.dialogRoot ||
      document.querySelector("main") ||
      document.querySelector("article") ||
      document.querySelector('[role="main"]');

    let text = mainCandidate ? collectTextFromRoot(mainCandidate) : "";
    if (!videoCtx.dialogRoot && text.length < 250 && document.body) {
      text = collectTextFromRoot(document.body);
    }

    const isVideoPage =
      !isDirectImage &&
      (videoCtx.urlIsVideo ||
        (videoCtx.hasProminentVideo &&
          (Boolean(videoCtx.dialogRoot) || videoCtx.isPlayingVideo || videoCtx.isSocialHost || text.length < 2500)));

    const rootForImages = videoCtx.dialogRoot || mainCandidate || document.body || document.documentElement;
    const {
      descriptions,
      hasLargeVisibleImage,
      largeImageCount,
      visibleImageArea,
    } = collectImageDescriptions(rootForImages);

    const parts = [];
    if (text) parts.push(text);
    if (videoCtx.videoHint && !text.includes(videoCtx.videoHint)) {
      parts.push(videoCtx.videoHint);
    }
    if (!isVideoPage && descriptions.length > 0) {
      parts.push(`Images : ${descriptions.join(" | ")}`);
    }
    if (isDirectImage) {
      const hint = extractFilenameHint(location.href);
      if (hint) parts.push(hint);
    }

    let combined = parts.join("\n\n").trim();
    if (combined.length > MAX_TEXT_CHARS) {
      const cut = combined.lastIndexOf(" ", MAX_TEXT_CHARS);
      combined = combined.slice(0, cut > MAX_TEXT_CHARS * 0.8 ? cut : MAX_TEXT_CHARS).trim();
    }

    const viewportArea = Math.max(1, (window.innerWidth || 1280) * (window.innerHeight || 720));
    const isImagePage =
      !isVideoPage &&
      (isDirectImage ||
        (hasLargeVisibleImage &&
          (text.length < 2500 || visibleImageArea >= viewportArea * 0.18 || largeImageCount >= 2)));

    const isPdf =
      document.contentType === "application/pdf" ||
      Boolean(document.querySelector('embed[type="application/pdf"]')) ||
      /\.pdf$/i.test(location.pathname || "");

    return {
      url: location.href,
      title: (document.title || "").trim() || location.hostname,
      text: combined,
      is_image_page: isImagePage,
      is_video_page: isVideoPage,
      is_pdf: isPdf,
    };
  }

  function getYouTubeVideoId(urlStr) {
    try {
      const u = new URL(urlStr);
      if (
        (u.hostname === "www.youtube.com" || u.hostname === "youtube.com" || u.hostname === "m.youtube.com") &&
        u.pathname === "/watch"
      ) {
        return u.searchParams.get("v");
      }
    } catch {
      return null;
    }
    return null;
  }

  function getYouTubeTitle() {
    const h1 =
      document.querySelector("h1.ytd-watch-metadata yt-formatted-string") ||
      document.querySelector("h1.ytd-video-primary-info-renderer");
    const domTitle = h1 ? h1.textContent.trim() : "";
    if (domTitle) return domTitle;
    return (document.title || "YouTube").replace(/\s*-\s*YouTube\s*$/i, "").trim();
  }

  function startYouTubeFrames(videoId, intervalSeconds) {
    stopYouTubeFrames();
    if (tornDown || !isContextValid() || !videoId) return;
    const ms = Math.max(3, Number(intervalSeconds) || 15) * 1000;
    ytActiveVideoId = videoId;

    const tick = () => {
      if (tornDown || !isContextValid()) {
        teardown();
        return;
      }
      const currentVid = getYouTubeVideoId(location.href);
      if (!currentVid || currentVid !== ytActiveVideoId) {
        stopYouTubeFrames();
        return;
      }
      if (document.visibilityState !== "visible") return;

      const video =
        document.querySelector("video.html5-main-video") ||
        document.querySelector("video");
      if (!video || video.paused || video.ended || video.readyState < 2) {
        return;
      }

      const currentTime = Math.max(0, Math.floor(video.currentTime || 0));
      safeSendMessage({
        type: "YOUTUBE_FRAME_TICK",
        videoId: currentVid,
        title: getYouTubeTitle(),
        currentTime,
      });
    };

    // Capture an initial frame promptly once playback is active, then every intervalSeconds
    ytInitialTimerId = setTimeout(tick, 2000);
    ytTimerId = setInterval(tick, ms);
  }

  function notifyIfUrlChanged() {
    if (tornDown || !isContextValid()) {
      teardown();
      return;
    }
    if (location.href !== lastUrl) {
      lastUrl = location.href;
      stopYouTubeFrames();
      safeSendMessage({
        type: "SPA_URL_CHANGED",
        url: lastUrl,
        title: document.title || "",
      });
    }
  }

  window.addEventListener("popstate", notifyIfUrlChanged);
  window.addEventListener("hashchange", notifyIfUrlChanged);
  document.addEventListener("yt-navigate-finish", notifyIfUrlChanged);

  // Fallback observer for pushState SPAs
  spaTimerId = setInterval(notifyIfUrlChanged, 1200);

  function onRuntimeMessage(message, _sender, sendResponse) {
    if (tornDown || !isContextValid()) {
      teardown();
      return false;
    }
    if (!message || !message.type) return false;

    if (message.type === "EXTRACT_PAGE") {
      sendResponse(extractPageContent());
      return false;
    }

    if (message.type === "GET_YOUTUBE_META") {
      const vid = getYouTubeVideoId(location.href);
      sendResponse({
        videoId: vid,
        title: getYouTubeTitle(),
        url: location.href,
      });
      return false;
    }

    if (message.type === "START_YOUTUBE_FRAMES") {
      startYouTubeFrames(message.videoId, message.intervalSeconds);
      sendResponse({ ok: true });
      return false;
    }

    if (message.type === "STOP_YOUTUBE_FRAMES") {
      stopYouTubeFrames();
      sendResponse({ ok: true });
      return false;
    }

    return false;
  }

  try {
    chrome.runtime.onMessage.addListener(onRuntimeMessage);
  } catch {
    teardown();
  }
})();
