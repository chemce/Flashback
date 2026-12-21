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
  let ytCaptionPollId = null;
  let ytCaptionFlushId = null;
  let ytCaptionVideoId = null;
  let ytCaptionBuffer = [];
  let ytLastCaptionLine = "";
  let spaTimerId = null;
  let ytActiveVideoId = null;
  let tornDown = false;

  function flushYouTubeLiveCaptions() {
    if (!ytCaptionVideoId || ytCaptionBuffer.length === 0) return;
    const segments = ytCaptionBuffer.slice();
    ytCaptionBuffer = [];
    safeSendMessage({
      type: "YOUTUBE_LIVE_CAPTIONS",
      videoId: ytCaptionVideoId,
      title: getYouTubeTitle(),
      segments,
    });
  }

  function stopYouTubeLiveCaptions() {
    flushYouTubeLiveCaptions();
    if (ytCaptionPollId !== null) {
      clearInterval(ytCaptionPollId);
      ytCaptionPollId = null;
    }
    if (ytCaptionFlushId !== null) {
      clearInterval(ytCaptionFlushId);
      ytCaptionFlushId = null;
    }
    ytCaptionVideoId = null;
    ytLastCaptionLine = "";
  }

  function startYouTubeLiveCaptions(videoId) {
    stopYouTubeLiveCaptions();
    if (tornDown || !isContextValid() || !videoId) return;
    ytCaptionVideoId = videoId;

    ytCaptionPollId = setInterval(() => {
      if (tornDown || !isContextValid()) {
        teardown();
        return;
      }
      const currentVid = getYouTubeVideoId(location.href);
      if (!currentVid || currentVid !== ytCaptionVideoId) {
        stopYouTubeLiveCaptions();
        return;
      }
      const video =
        document.querySelector("video.html5-main-video") ||
        document.querySelector("video");
      if (!video || video.paused || video.ended) return;

      const segNodes = document.querySelectorAll(".ytp-caption-segment");
      if (!segNodes || segNodes.length === 0) return;
      const line = Array.from(segNodes)
        .map((n) => (n.textContent || "").trim())
        .filter(Boolean)
        .join(" ")
        .replace(/\s+/g, " ")
        .trim();
      if (!line || line === ytLastCaptionLine) return;
      if (ytLastCaptionLine && line.startsWith(ytLastCaptionLine)) {
        const delta = line.slice(ytLastCaptionLine.length).trim();
        ytLastCaptionLine = line;
        if (!delta) return;
        ytCaptionBuffer.push({
          text: delta,
          start: Math.max(0, Math.floor(video.currentTime || 0)),
        });
        return;
      }
      ytLastCaptionLine = line;
      ytCaptionBuffer.push({
        text: line,
        start: Math.max(0, Math.floor(video.currentTime || 0)),
      });
    }, 1500);

    ytCaptionFlushId = setInterval(flushYouTubeLiveCaptions, 25000);
  }

  function stopYouTubeFrames() {
    stopYouTubeLiveCaptions();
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
    document.removeEventListener("pointerdown", onSocialUserInteraction, true);
    document.removeEventListener("click", onSocialUserClick, true);
    document.removeEventListener("playing", onSocialVideoPlaying, true);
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

  function isOutsideViewport(el, vh) {
    try {
      const rect = el.getBoundingClientRect();
      if (rect.width === 0 && rect.height === 0) return false;
      return rect.bottom < -40 || rect.top > vh + 40;
    } catch {
      return false;
    }
  }

  function collectTextFromRoot(rootEl, { viewportOnly = false } = {}) {
    if (!rootEl) return "";
    const out = [];
    const seenHeadings = new Set();
    const vh = window.innerHeight || 720;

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
      if (role === "navigation" || role === "contentinfo" || role === "menu" || role === "complementary") return;
      if (isElementHidden(node)) return;

      const tag = node.tagName;
      const hPrefix = HEADING_PREFIX[tag];
      const isBlock = BLOCK_TAGS.has(tag);

      if (viewportOnly && node !== rootEl && (isBlock || hPrefix || role === "article")) {
        if (isOutsideViewport(node, vh)) return;
      }

      if (hPrefix) {
        const hText = (node.innerText || node.textContent || "").replace(/\s+/g, " ").trim();
        if (hText && hText.length <= 180 && !seenHeadings.has(hText)) {
          seenHeadings.add(hText);
          out.push(`\n\n${hPrefix}${hText}\n\n`);
        }
        return;
      }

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

  const UI_NOISE_LINES = new Set([
    "suivi", "suivi(e)", "suivre", "s'abonner", "abonné", "abonne", "abonnement", "rejoindre",
    "en voir plus", "voir plus", "voir moins", "masquer la traduction", "voir la traduction",
    "voir l’original", "voir l'original", "notez cette traduction",
    "audio d'origine", "son original", "j'aime", "aime", "commenter", "partager",
    "envoyer", "enregistrer", "répondre", "plus", "options", "plus pertinent",
    "en ligne", "indicateur de statut en ligne", "active now", "actif maintenant",
    "cette publication vous intéresse-t-elle ?", "elle m’intéresse", "elle m'intéresse",
    "elle ne m’intéresse pas", "elle ne m'intéresse pas",
    "créer une publication", "créer une story", "stories", "publications du fil", "reels",
    "invitations", "voir tout", "confirmer", "supprimer", "anniversaire", "anniversaires",
    "amis", "ami(e)s", "souvenirs", "enregistrements", "groupes", "marketplace", "fils", "meta ai",
    "follow", "following", "subscribe", "subscribed", "join", "see more", "show more", "show less",
    "see translation", "hide translation", "see original", "rate this translation",
    "original audio", "like", "comment", "share", "send", "save", "reply", "more",
    "sponsored", "sponsorisé", "publicité", "suggestions"
  ]);

  function cleanExtractedNoise(rawText) {
    if (!rawText) return "";
    const lines = String(rawText).split(/\r?\n/);
    const cleaned = [];
    let prevNorm = "";
    for (const rawLine of lines) {
      let line = rawLine.replace(/\s+/g, " ").trim();
      if (!line) continue;
      // Strip Facebook verified badge tooltip boilerplate (with or without leading "Compte vérifié")
      line = line.replace(/(?:Compte vérifié\s*)?Les comptes avec un badge Vérifié[^.\n]*\.(?:\s*Il peut s[’']agir[^.\n]*\.)?/gi, "").trim();
      if (!line) continue;
      const withoutHeading = line.replace(/^#{1,4}\s+/, "").trim();
      if (!withoutHeading) continue;
      // Drop isolated numeric counters, "+5", or tiny relative timestamps ("1 j", "2 h", "3 min")
      if (/^[+]?\d+(?:[.,]\d+)?\s*[kKmMbB]?$/.test(withoutHeading)) continue;
      if (/^\d+\s*(j|h|m|min|s|sem|d|hr|hrs|w|mo|y)$/i.test(withoutHeading)) continue;
      const low = withoutHeading.toLowerCase();
      if (UI_NOISE_LINES.has(low)) continue;
      if (/^voir \d+ réponses?$/i.test(low) || /^view \d+ repl(y|ies)$/i.test(low)) continue;
      if (/^commenter en tant que /i.test(low) || /^quoi de neuf,/i.test(low) || /^c['’]est l['’]anniversaire de /i.test(low)) continue;
      if (low === "suggestions partagé avec : public" || low === "partagé avec : public" || low === "partagé avec : groupe public") continue;
      if (low.endsWith("· audio d'origine") || low.endsWith("· original audio")) {
        const authorOnly = withoutHeading.replace(/\s*[·•-]\s*(audio d'origine|original audio)\s*$/i, "").trim();
        if (authorOnly && authorOnly.toLowerCase() !== prevNorm) {
          prevNorm = authorOnly.toLowerCase();
          cleaned.push(authorOnly);
        }
        continue;
      }
      if (low === prevNorm) continue;
      prevNorm = low;
      cleaned.push(line);
    }
    return cleaned.join("\n\n").trim();
  }

  function collectPageMetadata() {
    const pick = (sel) => {
      const el = document.querySelector(sel);
      return el ? (el.getAttribute("content") || "").replace(/\s+/g, " ").trim() : "";
    };
    const ogTitle = pick('meta[property="og:title"]');
    const ogDesc = pick('meta[property="og:description"]') || pick('meta[name="description"]');
    const author = pick('meta[name="author"]');
    return { ogTitle, ogDesc, author };
  }

  function collectImageDescriptions(rootEl, { viewportOnly = false } = {}) {
    if (!rootEl) {
      return {
        descriptions: [],
        hasLargeVisibleImage: false,
        largeImageCount: 0,
        visibleImageArea: 0,
      };
    }
    const vh = window.innerHeight || 720;
    const seen = new Set();
    const descriptions = [];
    let hasLargeVisibleImage = false;
    let largeImageCount = 0;
    let visibleImageArea = 0;
    let totalLen = 0;

    const pushCandidate = (raw) => {
      const clean = (raw || "").replace(/\s+/g, " ").trim();
      if (clean.length < 3 || seen.has(clean.toLowerCase())) return;
      if (/,\s*(voir la story|see story)$/i.test(clean)) return;
      if (/^(en ligne|indicateur de statut|photo de profil|profile picture|peut être une (image|illustration) de|may be an (image|illustration) of)/i.test(clean)) return;
      if (totalLen >= 3000) return;
      seen.add(clean.toLowerCase());
      descriptions.push(clean);
      totalLen += clean.length + 3;
    };

    const imgs = rootEl.querySelectorAll("img");
    for (const img of imgs) {
      if (isElementHidden(img)) continue;
      const rect = img.getBoundingClientRect();
      if (viewportOnly && (rect.bottom < -40 || rect.top > vh + 40)) continue;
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

  function findActiveVisibleDialog() {
    const dialogs = Array.from(document.querySelectorAll('[role="dialog"], [aria-modal="true"]'));
    if (!dialogs.length) return null;
    const vw = window.innerWidth || 1280;
    const vh = window.innerHeight || 720;
    const viewportArea = Math.max(1, vw * vh);
    let best = null;
    let bestArea = 0;

    for (const dlg of dialogs) {
      if (isElementHidden(dlg)) continue;
      const rect = dlg.getBoundingClientRect();
      if (rect.width < 260 || rect.height < 200) continue;
      const ix = Math.max(0, Math.min(rect.right, vw) - Math.max(rect.left, 0));
      const iy = Math.max(0, Math.min(rect.bottom, vh) - Math.max(rect.top, 0));
      const area = ix * iy;
      if (area < viewportArea * 0.25) continue;
      if (area >= bestArea) {
        bestArea = area;
        best = dlg;
      }
    }
    return best;
  }

  function extractPageContent() {
    const isDirectImage =
      Boolean(document.contentType && document.contentType.toLowerCase().startsWith("image/")) ||
      /\.(jpe?g|png|webp|gif|avif|bmp)$/i.test(location.pathname || "");

    const videoCtx = detectVideoContext();
    const activeDialog = videoCtx.dialogRoot || findActiveVisibleDialog();
    const viewportOnly = Boolean(videoCtx.isSocialHost && !activeDialog);

    const mainCandidate =
      activeDialog ||
      document.querySelector("main") ||
      document.querySelector("article") ||
      document.querySelector('[role="main"]');

    let text = mainCandidate ? collectTextFromRoot(mainCandidate, { viewportOnly }) : "";
    if (!activeDialog && text.length < 250 && document.body) {
      text = collectTextFromRoot(document.body, { viewportOnly });
    }
    text = cleanExtractedNoise(text);
    const meta = collectPageMetadata();
    const metaParts = [];
    if (meta.ogTitle && (!text || !text.toLowerCase().includes(meta.ogTitle.toLowerCase().slice(0, 40)))) {
      metaParts.push(meta.ogTitle);
    }
    if (meta.ogDesc && (!text || !text.toLowerCase().includes(meta.ogDesc.toLowerCase().slice(0, 40)))) {
      metaParts.push(meta.ogDesc);
    }
    if (meta.author && (!text || !text.toLowerCase().includes(meta.author.toLowerCase()))) {
      metaParts.push(`Auteur : ${meta.author}`);
    }
    if (metaParts.length > 0) {
      text = text ? `${metaParts.join(" — ")}\n\n${text}` : metaParts.join(" — ");
    }

    const isVideoPage =
      !isDirectImage &&
      (videoCtx.urlIsVideo ||
        (videoCtx.hasProminentVideo &&
          (Boolean(videoCtx.dialogRoot) || videoCtx.isPlayingVideo || videoCtx.isSocialHost || text.length < 2500)));

    const rootForImages = activeDialog || mainCandidate || document.body || document.documentElement;
    const {
      descriptions,
      hasLargeVisibleImage,
      largeImageCount,
      visibleImageArea,
    } = collectImageDescriptions(rootForImages, { viewportOnly });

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

  function extractCaptionTracksFromHtml(htmlText, expectedVideoId) {
    if (!htmlText) return null;
    if (expectedVideoId && !htmlText.includes(expectedVideoId)) return null;
    const marker = '"captionTracks":';
    const idx = htmlText.indexOf(marker);
    if (idx === -1) return null;
    const startBracket = htmlText.indexOf("[", idx + marker.length);
    if (startBracket === -1) return null;
    let depth = 0;
    let inString = false;
    let escape = false;
    for (let i = startBracket; i < htmlText.length && i < startBracket + 30000; i++) {
      const ch = htmlText[i];
      if (inString) {
        if (escape) {
          escape = false;
        } else if (ch === "\\") {
          escape = true;
        } else if (ch === '"') {
          inString = false;
        }
        continue;
      }
      if (ch === '"') {
        inString = true;
      } else if (ch === "[") {
        depth++;
      } else if (ch === "]") {
        depth--;
        if (depth === 0) {
          try {
            const parsed = JSON.parse(htmlText.slice(startBracket, i + 1));
            return Array.isArray(parsed) && parsed.length > 0 ? parsed : null;
          } catch {
            return null;
          }
        }
      }
    }
    return null;
  }

  async function extractYouTubeTranscript(videoId) {
    if (!videoId) return null;
    try {
      let tracks = null;
      const scripts = document.scripts || [];
      for (const s of scripts) {
        const text = s.textContent || "";
        if (text.includes('"captionTracks":') && text.includes(videoId)) {
          tracks = extractCaptionTracksFromHtml(text, videoId);
          if (tracks) break;
        }
      }
      if (!tracks) {
        const ctrl = new AbortController();
        const tId = setTimeout(() => ctrl.abort(), 8000);
        try {
          const pageResp = await fetch(`https://www.youtube.com/watch?v=${encodeURIComponent(videoId)}`, {
            credentials: "include",
            signal: ctrl.signal,
          });
          if (pageResp.ok) {
            const html = await pageResp.text();
            tracks = extractCaptionTracksFromHtml(html, videoId);
          }
        } finally {
          clearTimeout(tId);
        }
      }
      if (!tracks || tracks.length === 0) return null;

      const pickTrack = (langPrefix) =>
        tracks.find((t) => typeof t.languageCode === "string" && t.languageCode.toLowerCase().startsWith(langPrefix));
      const chosen = pickTrack("fr") || pickTrack("en") || tracks[0];
      if (!chosen || !chosen.baseUrl) return null;

      let jsonUrl = chosen.baseUrl;
      if (jsonUrl.includes("fmt=")) {
        jsonUrl = jsonUrl.replace(/fmt=[^&]+/, "fmt=json3");
      } else {
        jsonUrl += (jsonUrl.includes("?") ? "&" : "?") + "fmt=json3";
      }

      const ctrl2 = new AbortController();
      const tId2 = setTimeout(() => ctrl2.abort(), 8000);
      try {
        const trResp = await fetch(jsonUrl, { credentials: "include", signal: ctrl2.signal });
        if (!trResp.ok) return null;
        const data = await trResp.json();
        const events = Array.isArray(data && data.events) ? data.events : [];
        const segments = [];
        for (const ev of events) {
          if (!ev || !Array.isArray(ev.segs)) continue;
          const text = ev.segs.map((seg) => (seg && seg.utf8 ? seg.utf8 : "")).join("").replace(/\s+/g, " ").trim();
          if (!text) continue;
          segments.push({
            text,
            start: Math.max(0, Number(ev.tStartMs || 0) / 1000),
          });
        }
        if (segments.length === 0) return null;
        return {
          language: chosen.languageCode || "unknown",
          segments,
        };
      } finally {
        clearTimeout(tId2);
      }
    } catch {
      return null;
    }
  }

  function startYouTubeFrames(videoId, intervalSeconds) {
    stopYouTubeFrames();
    if (tornDown || !isContextValid() || !videoId) return;
    const ms = Math.max(5, Number(intervalSeconds) || 60) * 1000;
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

    // Capture frames strictly on intervalSeconds to avoid duplicate bursts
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

  // -------------------------------------------------------------------------
  // Social Feed Video Play Capture (once per video when user clicks to play)
  // -------------------------------------------------------------------------
  const SOCIAL_HOSTS = new Set([
    "facebook.com",
    "instagram.com",
    "x.com",
    "twitter.com",
    "linkedin.com",
    "tiktok.com",
    "reddit.com",
    "threads.net",
    "threads.com",
  ]);
  const capturedFeedVideos = new WeakSet();
  let lastSocialClickAt = 0;

  function isSocialPageHost() {
    let host = (location.hostname || "").toLowerCase();
    for (const p of ["www.", "m.", "web.", "mobile.", "old."]) {
      if (host.startsWith(p)) {
        host = host.slice(p.length);
        break;
      }
    }
    return SOCIAL_HOSTS.has(host);
  }

  function extractSocialCardInfo(video) {
    const card =
      video.closest(
        'article, [role="article"], [data-pagelet^="FeedUnit"], [data-testid="tweet"], div.feed-shared-update-v2'
      ) || video.parentElement;

    let postUrl = "";
    if (card) {
      const link = card.querySelector(
        'a[href*="/reel/"], a[href*="/watch"], a[href*="/videos/"], a[href*="/posts/"], a[href*="/permalink"], a[href*="/p/"], a[href*="/status/"], a[href*="/video/"]'
      );
      if (link && link.getAttribute("href")) {
        try {
          const u = new URL(link.getAttribute("href"), location.origin);
          ["__cft__[0]", "__tn__", "fbclid", "utm_source", "utm_medium", "utm_campaign"].forEach((k) =>
            u.searchParams.delete(k)
          );
          postUrl = u.toString();
        } catch {
          postUrl = "";
        }
      }
    }

    const rawCardText = card ? (card.innerText || card.textContent || "") : "";
    const cleanCardText = rawCardText
      .replace(/[ \t]+/g, " ")
      .replace(/\n{3,}/g, "\n\n")
      .trim()
      .slice(0, 4000);

    const posterHint = video.getAttribute("poster") || "";
    const srcHint = video.currentSrc && !video.currentSrc.startsWith("blob:") ? video.currentSrc : "";
    const videoKey =
      postUrl ||
      `${location.hostname}::${posterHint || srcHint || "blob"}::${cleanCardText.slice(0, 140)}`;

    const firstLine = cleanCardText.split("\n").map((s) => s.trim()).find((s) => s.length >= 3) || "";
    const title = firstLine ? `${firstLine.slice(0, 80)}` : (document.title || location.hostname);

    return {
      url: postUrl || location.href,
      title,
      text: cleanCardText,
      videoKey,
    };
  }

  function triggerSocialVideoCapture(video) {
    if (tornDown || !isContextValid() || !video || !isSocialPageHost()) return;
    if (capturedFeedVideos.has(video)) return;
    if (video.paused || video.ended || video.readyState < 2) return;

    const rect = video.getBoundingClientRect();
    if (!rect || rect.width < 160 || rect.height < 120) return;

    const startHref = location.href;
    capturedFeedVideos.add(video);

    setTimeout(() => {
      if (tornDown || !isContextValid()) return;
      // If clicking navigated to a dedicated post/reel URL, SPA_URL_CHANGED handles it
      if (location.href !== startHref) return;
      if (video.paused || video.ended) {
        capturedFeedVideos.delete(video);
        return;
      }
      const info = extractSocialCardInfo(video);
      safeSendMessage({
        type: "SOCIAL_FEED_VIDEO_PLAY",
        url: info.url,
        title: info.title,
        text: info.text,
        videoKey: info.videoKey,
      });
    }, 400);
  }

  function onSocialUserInteraction() {
    if (!isSocialPageHost()) return;
    lastSocialClickAt = Date.now();
  }

  function onSocialUserClick(event) {
    if (!isSocialPageHost()) return;
    lastSocialClickAt = Date.now();
    const target = event.target;
    if (!target || typeof target.closest !== "function") return;
    const container =
      target.closest('article, [role="article"], [data-pagelet^="FeedUnit"], [data-testid="tweet"], div.feed-shared-update-v2') ||
      target.parentElement;
    if (!container) return;
    const video = target.tagName === "VIDEO" ? target : container.querySelector("video");
    if (video && !capturedFeedVideos.has(video)) {
      setTimeout(() => {
        if (!video.paused && !video.ended) {
          triggerSocialVideoCapture(video);
        }
      }, 450);
    }
  }

  function onSocialVideoPlaying(event) {
    if (!isSocialPageHost()) return;
    const video = event.target;
    if (!video || video.tagName !== "VIDEO") return;
    if (Date.now() - lastSocialClickAt > 4500) return;
    triggerSocialVideoCapture(video);
  }

  document.addEventListener("pointerdown", onSocialUserInteraction, true);
  document.addEventListener("click", onSocialUserClick, true);
  document.addEventListener("playing", onSocialVideoPlaying, true);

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
      const title = getYouTubeTitle();
      const url = location.href;
      extractYouTubeTranscript(vid)
        .then((transcript) => {
          sendResponse({
            videoId: vid,
            title,
            url,
            transcript_segments: transcript ? transcript.segments : null,
            transcript_language: transcript ? transcript.language : null,
          });
        })
        .catch(() => {
          sendResponse({ videoId: vid, title, url });
        });
      return true;
    }

    if (message.type === "START_YOUTUBE_FRAMES") {
      startYouTubeFrames(message.videoId, message.intervalSeconds);
      if (message.enableLiveCaptions) {
        startYouTubeLiveCaptions(message.videoId);
      }
      sendResponse({ ok: true });
      return false;
    }

    if (message.type === "START_YOUTUBE_LIVE_CAPTIONS") {
      startYouTubeLiveCaptions(message.videoId);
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
