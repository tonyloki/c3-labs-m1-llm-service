(() => {
  const API_BASE = (window.APP_CONFIG && window.APP_CONFIG.API_BASE_URL) || "";

  const appShell = document.getElementById("appShell");
  const sidebarBackdrop = document.getElementById("sidebarBackdrop");
  const collapseSidebarBtn = document.getElementById("collapseSidebarBtn");
  const openSidebarBtn = document.getElementById("openSidebarBtn");
  const newChatBtn = document.getElementById("newChatBtn");
  const navChatBtn = document.getElementById("navChatBtn");
  const navDocBtn = document.getElementById("navDocBtn");
  const navExtractBtn = document.getElementById("navExtractBtn");
  const threadList = document.getElementById("threadList");
  const providerSelect = document.getElementById("providerSelect");
  const routePill = document.getElementById("routePill");
  const useCacheToggle = document.getElementById("useCacheToggle");
  const clearCacheBtn = document.getElementById("clearCacheBtn");
  const wakeBanner = document.getElementById("wakeBanner");
  const chatScroll = document.getElementById("chatScroll");
  const welcomeView = document.getElementById("welcomeView");
  const messagesContainer = document.getElementById("messagesContainer");
  const composerForm = document.getElementById("composerForm");
  const promptInput = document.getElementById("promptInput");
  const modeChatBtn = document.getElementById("modeChatBtn");
  const modeDocBtn = document.getElementById("modeDocBtn");
  const modeExtractBtn = document.getElementById("modeExtractBtn");
  const modeHint = document.getElementById("modeHint");
  const sendBtn = document.getElementById("sendBtn");
  const sendIcon = document.getElementById("sendIcon");
  const stopIcon = document.getElementById("stopIcon");

  const STORAGE_THREADS = "c3_llm_threads_v2";

  let threads = loadThreads();
  let activeThreadId = null;
  let currentMode = "chat";
  let abortController = null;
  let wakeTimer = null;

  function loadThreads() {
    try {
      const raw = localStorage.getItem(STORAGE_THREADS);
      const parsed = raw ? JSON.parse(raw) : [];
      return Array.isArray(parsed)
        ? parsed.filter((t) => Array.isArray(t.messages) && t.messages.length > 0)
        : [];
    } catch {
      return [];
    }
  }

  function saveThreads() {
    try {
      const nonEmpty = threads.filter((t) => t.messages.length > 0).slice(0, 30);
      localStorage.setItem(STORAGE_THREADS, JSON.stringify(nonEmpty));
    } catch {
      // Ignore storage quota errors
    }
  }

  function getActiveThread() {
    return threads.find((t) => t.id === activeThreadId) || null;
  }

  function createThread(title) {
    const thread = {
      id: "t_" + Date.now() + "_" + Math.random().toString(36).slice(2, 6),
      title: title.slice(0, 44),
      messages: [],
    };
    threads.unshift(thread);
    activeThreadId = thread.id;
    renderThreadList();
    return thread;
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function renderMarkdown(text) {
    const codeBlocks = [];
    const withPlaceholders = text.replace(/```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
      const idx = codeBlocks.length;
      const safeLang = escapeHtml(lang || "code");
      const safeCode = escapeHtml(code.replace(/\n$/, ""));
      codeBlocks.push(
        `<div class="code-block"><div class="code-header"><span>${safeLang}</span><button type="button" class="copy-btn code-copy-btn">Copy</button></div><pre><code>${safeCode}</code></pre></div>`
      );
      return `\n@@CODEBLOCK_${idx}@@\n`;
    });

    const lines = withPlaceholders.split("\n");
    const htmlParts = [];
    let inUl = false;
    let inOl = false;

    const closeLists = () => {
      if (inUl) {
        htmlParts.push("</ul>");
        inUl = false;
      }
      if (inOl) {
        htmlParts.push("</ol>");
        inOl = false;
      }
    };

    const formatInline = (raw) => {
      let s = escapeHtml(raw);
      s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
      s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
      s = s.replace(/\*([^*]+)\*/g, "<em>$1</em>");
      return s;
    };

    for (const line of lines) {
      const trimmed = line.trim();
      const cbMatch = trimmed.match(/^@@CODEBLOCK_(\d+)@@$/);
      if (cbMatch) {
        closeLists();
        htmlParts.push(codeBlocks[Number(cbMatch[1])]);
        continue;
      }
      if (!trimmed) {
        closeLists();
        continue;
      }
      if (/^###\s+/.test(trimmed)) {
        closeLists();
        htmlParts.push(`<h3>${formatInline(trimmed.replace(/^###\s+/, ""))}</h3>`);
      } else if (/^##\s+/.test(trimmed)) {
        closeLists();
        htmlParts.push(`<h2>${formatInline(trimmed.replace(/^##\s+/, ""))}</h2>`);
      } else if (/^#\s+/.test(trimmed)) {
        closeLists();
        htmlParts.push(`<h1>${formatInline(trimmed.replace(/^#\s+/, ""))}</h1>`);
      } else if (/^[-*]\s+/.test(trimmed)) {
        if (inOl) {
          htmlParts.push("</ol>");
          inOl = false;
        }
        if (!inUl) {
          htmlParts.push("<ul>");
          inUl = true;
        }
        htmlParts.push(`<li>${formatInline(trimmed.replace(/^[-*]\s+/, ""))}</li>`);
      } else if (/^\d+\.\s+/.test(trimmed)) {
        if (inUl) {
          htmlParts.push("</ul>");
          inUl = false;
        }
        if (!inOl) {
          htmlParts.push("<ol>");
          inOl = true;
        }
        htmlParts.push(`<li>${formatInline(trimmed.replace(/^\d+\.\s+/, ""))}</li>`);
      } else {
        closeLists();
        htmlParts.push(`<p>${formatInline(line)}</p>`);
      }
    }
    closeLists();
    return htmlParts.join("");
  }

  function closeSidebarOnMobile() {
    if (window.innerWidth <= 760) {
      appShell.classList.add("sidebar-collapsed");
    }
  }

  function renderThreadList() {
    threadList.innerHTML = "";
    const visibleThreads = threads.filter((t) => t.messages.length > 0);
    if (visibleThreads.length === 0) {
      const empty = document.createElement("div");
      empty.style.padding = "8px 10px";
      empty.style.fontSize = "12px";
      empty.style.color = "var(--text-muted)";
      empty.textContent = "No conversations yet";
      threadList.appendChild(empty);
      return;
    }

    visibleThreads.forEach((thread) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "thread-item" + (thread.id === activeThreadId ? " active" : "");

      const titleSpan = document.createElement("span");
      titleSpan.className = "thread-title";
      titleSpan.textContent = thread.title;

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "thread-delete";
      delBtn.textContent = "×";
      delBtn.title = "Delete conversation";
      delBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        threads = threads.filter((t) => t.id !== thread.id);
        if (activeThreadId === thread.id) {
          activeThreadId = null;
        }
        saveThreads();
        renderThreadList();
        renderMessages();
      });

      btn.appendChild(titleSpan);
      btn.appendChild(delBtn);
      btn.addEventListener("click", () => {
        activeThreadId = thread.id;
        renderThreadList();
        renderMessages();
        closeSidebarOnMobile();
      });
      threadList.appendChild(btn);
    });
  }

  function buildMetaBar(msg) {
    const meta = document.createElement("div");
    meta.className = "msg-meta";

    if (msg.provider) {
      const prov = document.createElement("span");
      prov.className = "meta-badge";
      prov.textContent = `${msg.provider}${msg.model ? " · " + msg.model : ""}`;
      meta.appendChild(prov);
    }

    if (msg.cached) {
      const cached = document.createElement("span");
      cached.className = "meta-badge cached";
      cached.textContent = "Cached · 0 quota";
      meta.appendChild(cached);
    } else if (typeof msg.latency_s === "number") {
      const lat = document.createElement("span");
      lat.className = "meta-badge";
      lat.textContent = `${msg.latency_s.toFixed(2)}s`;
      meta.appendChild(lat);
    }

    if (Array.isArray(msg.fallback_chain) && msg.fallback_chain.length > 1) {
      const fb = document.createElement("span");
      fb.className = "meta-badge fallback";
      fb.textContent = `Fallback: ${msg.fallback_chain.join(" → ")}`;
      meta.appendChild(fb);
    }

    if (!msg.streaming && !msg.loading && msg.content) {
      const copyBtn = document.createElement("button");
      copyBtn.type = "button";
      copyBtn.className = "copy-btn";
      copyBtn.textContent = "Copy";
      copyBtn.addEventListener("click", () => {
        navigator.clipboard?.writeText(msg.content);
        copyBtn.textContent = "Copied";
        setTimeout(() => {
          copyBtn.textContent = "Copy";
        }, 1400);
      });
      meta.appendChild(copyBtn);
    }

    return meta;
  }

  function renderExtractContent(msg) {
    const payments = Array.isArray(msg.extracted?.payments) && msg.extracted.payments.length > 0
      ? msg.extracted.payments
      : [{ name: msg.extracted?.name ?? null, amount: msg.extracted?.amount ?? null, date: msg.extracted?.date ?? null }];
    const jsonPretty = JSON.stringify(msg.extracted || {}, null, 2);

    const card = document.createElement("div");
    card.className = "extract-card";
    const rowsHtml = payments
      .map((p, idx) => {
        const amountLabel = p.amount !== null && p.amount !== undefined
          ? `${p.amount}${p.currency ? " " + p.currency : ""}`
          : "null";
        const dateLabel = p.date ?? (p.date_ambiguous ? "Ambiguous / Unresolved" : "null");
        const noteHtml = p.date_note
          ? `<div style="grid-column:1/-1;font-size:12px;color:var(--amber);margin-top:-2px;">Note: ${escapeHtml(p.date_note)}</div>`
          : "";
        const headerHtml = payments.length > 1
          ? `<div style="grid-column:1/-1;font-size:11px;font-weight:600;color:var(--text-muted);">Payment #${idx + 1}</div>`
          : "";
        return `
          <div class="extract-grid">
            ${headerHtml}
            <div class="extract-field">
              <div class="extract-label">Name</div>
              <div class="extract-value">${escapeHtml(p.name ?? "null")}</div>
            </div>
            <div class="extract-field">
              <div class="extract-label">Amount</div>
              <div class="extract-value">${escapeHtml(amountLabel)}</div>
            </div>
            <div class="extract-field">
              <div class="extract-label">Date</div>
              <div class="extract-value">${escapeHtml(dateLabel)}</div>
            </div>
            ${noteHtml}
          </div>`;
      })
      .join("");

    card.innerHTML = `
      <div class="extract-card-header">
        <span>Structured Extraction Result (${payments.length})</span>
      </div>
      ${rowsHtml}
      <div class="code-block" style="margin:0;">
        <div class="code-header">
          <span>json</span>
          <button type="button" class="copy-btn code-copy-btn">Copy JSON</button>
        </div>
        <pre><code>${escapeHtml(jsonPretty)}</code></pre>
      </div>
    `;
    return card;
  }

  function renderDocAnswerContent(msg) {
    const docData = msg.docAnswer || {};
    const wrap = document.createElement("div");
    wrap.className = "doc-answer-card";

    if (docData.rewritten_question && docData.rewritten_question !== msg.originalQuestion) {
      const rw = document.createElement("div");
      rw.className = "doc-rewritten";
      rw.textContent = `Rewritten query: ${docData.rewritten_question}`;
      wrap.appendChild(rw);
    }

    const prose = document.createElement("div");
    prose.className = "assistant-prose";
    prose.innerHTML = renderMarkdown(msg.content || "");
    wrap.appendChild(prose);

    const citations = Array.isArray(docData.citations) ? docData.citations : [];
    if (citations.length > 0) {
      const box = document.createElement("div");
      box.className = "citations-box";
      const title = document.createElement("div");
      title.className = "citations-title";
      title.textContent = `Verified Citations (${citations.length})`;
      box.appendChild(title);

      for (const cit of citations) {
        const item = document.createElement("div");
        item.className = "citation-item";
        item.innerHTML = `
          <div class="citation-head">
            <span>${escapeHtml(cit.source || "document")}</span>
            <span class="citation-page">p.${escapeHtml(cit.page)}</span>
          </div>
          <div class="citation-quote">${escapeHtml(cit.quote || "")}</div>
        `;
        box.appendChild(item);
      }
      wrap.appendChild(box);
    }

    return wrap;
  }

  function renderMessages() {
    const thread = getActiveThread();
    if (!thread || thread.messages.length === 0) {
      welcomeView.classList.remove("hidden");
      messagesContainer.classList.add("hidden");
      messagesContainer.innerHTML = "";
      return;
    }

    welcomeView.classList.add("hidden");
    messagesContainer.classList.remove("hidden");
    messagesContainer.innerHTML = "";

    for (const msg of thread.messages) {
      const row = document.createElement("div");
      row.className = `msg-row ${msg.role}`;

      if (msg.role === "user") {
        const bubble = document.createElement("div");
        bubble.className = "user-bubble";
        bubble.textContent = msg.content;
        row.appendChild(bubble);
      } else {
        const avatar = document.createElement("div");
        avatar.className = "msg-avatar";
        avatar.textContent = "✦";

        const body = document.createElement("div");
        body.className = "assistant-body";

        if (msg.error) {
          const err = document.createElement("div");
          err.className = "error-box";
          err.textContent = msg.error;
          body.appendChild(err);
        } else if (msg.kind === "extract" && msg.loading) {
          const loader = document.createElement("div");
          loader.className = "extract-loading";
          loader.innerHTML = `<span class="spinner" aria-hidden="true"></span><span>Extracting structured fields...</span>`;
          body.appendChild(loader);
        } else if (msg.kind === "doc" && msg.loading) {
          const loader = document.createElement("div");
          loader.className = "extract-loading";
          loader.innerHTML = `<span class="spinner" aria-hidden="true"></span><span>Searching document &amp; verifying citations...</span>`;
          body.appendChild(loader);
        } else if (msg.kind === "extract" && msg.extracted) {
          body.appendChild(renderExtractContent(msg));
        } else if (msg.kind === "doc" && msg.docAnswer) {
          body.appendChild(renderDocAnswerContent(msg));
        } else if (msg.streaming && !msg.content) {
          const typing = document.createElement("div");
          typing.className = "typing-indicator";
          typing.setAttribute("aria-label", "Generating response");
          typing.innerHTML = `<span class="typing-dot"></span><span class="typing-dot"></span><span class="typing-dot"></span>`;
          body.appendChild(typing);
        } else {
          const prose = document.createElement("div");
          prose.className = "assistant-prose";
          prose.innerHTML = renderMarkdown(msg.content || "");
          if (msg.streaming) {
            const cursor = document.createElement("span");
            cursor.className = "stream-cursor";
            prose.appendChild(cursor);
          }
          body.appendChild(prose);
        }

        if (!msg.error && !msg.loading && (msg.provider || msg.cached)) {
          body.appendChild(buildMetaBar(msg));
        }

        row.appendChild(avatar);
        row.appendChild(body);
      }

      messagesContainer.appendChild(row);
    }

    messagesContainer.querySelectorAll(".code-copy-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const codeEl = btn.closest(".code-block")?.querySelector("code");
        if (codeEl) {
          const originalLabel = btn.textContent || "Copy";
          navigator.clipboard?.writeText(codeEl.textContent || "");
          btn.textContent = "Copied";
          setTimeout(() => {
            btn.textContent = originalLabel;
          }, 1400);
        }
      });
    });

    chatScroll.scrollTop = chatScroll.scrollHeight;
  }

  function setMode(mode) {
    currentMode = mode;
    modeChatBtn.classList.toggle("active", mode === "chat");
    modeDocBtn?.classList.toggle("active", mode === "doc");
    modeExtractBtn.classList.toggle("active", mode === "extract");
    navChatBtn?.classList.toggle("active", mode === "chat");
    navDocBtn?.classList.toggle("active", mode === "doc");
    navExtractBtn?.classList.toggle("active", mode === "extract");
    if (mode === "chat") {
      promptInput.placeholder = "Message C3 LLM...";
      modeHint.textContent = "Enter to send · Shift+Enter for new line";
    } else if (mode === "doc") {
      promptInput.placeholder = "Ask a question about the indexed document...";
      modeHint.textContent = "Grounded RAG with page citations (/answer)";
    } else {
      promptInput.placeholder = 'Paste text to extract (e.g. "Rahul paid 500 rupees on 3 December 2026.")...';
      modeHint.textContent = "Extracts name, amount & date JSON";
    }
  }

  function setBusy(busy) {
    sendIcon.classList.toggle("hidden", busy);
    stopIcon.classList.toggle("hidden", !busy);
    sendBtn.title = busy ? "Stop generating" : "Send";
    promptInput.disabled = busy;
  }

  function startWakeTimer() {
    clearWakeTimer();
    wakeTimer = setTimeout(() => {
      wakeBanner.classList.remove("hidden");
    }, 2200);
  }

  function clearWakeTimer() {
    if (wakeTimer) {
      clearTimeout(wakeTimer);
      wakeTimer = null;
    }
    wakeBanner.classList.add("hidden");
  }

  async function sendPrompt(rawText) {
    const text = rawText.trim();
    if (!text || abortController) return;

    let thread = getActiveThread();
    if (!thread) {
      thread = createThread(text);
    }

    const priorHistory = thread.messages
      .filter((m) => !m.error && m.kind !== "extract" && m.content)
      .slice(-10)
      .map((m) => ({ role: m.role, content: m.content }));

    thread.messages.push({ role: "user", content: text });
    const assistantMsg = {
      role: "assistant",
      kind: currentMode,
      originalQuestion: text,
      content: "",
      streaming: currentMode === "chat",
      loading: currentMode === "extract" || currentMode === "doc",
      provider: null,
      model: null,
      cached: false,
      latency_s: null,
      fallback_chain: [],
      extracted: null,
      docAnswer: null,
      error: null,
    };
    thread.messages.push(assistantMsg);
    renderThreadList();
    renderMessages();

    promptInput.value = "";
    promptInput.style.height = "auto";

    abortController = new AbortController();
    setBusy(true);
    startWakeTimer();

    const selectedProvider = providerSelect.value;
    const useCache = useCacheToggle.checked;

    try {
      if (currentMode === "extract") {
        const resp = await fetch(`${API_BASE}/extract`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            text,
            provider: selectedProvider,
            use_cache: useCache,
          }),
          signal: abortController.signal,
        });
        clearWakeTimer();
        if (!resp.ok) {
          const errBody = await resp.json().catch(() => ({}));
          throw new Error(errBody.detail || `HTTP ${resp.status}`);
        }
        const data = await resp.json();
        assistantMsg.loading = false;
        assistantMsg.extracted = {
          payments: data.payments || [],
          name: data.name ?? null,
          amount: data.amount ?? null,
          date: data.date ?? null,
        };
        assistantMsg.content = JSON.stringify(assistantMsg.extracted, null, 2);
        assistantMsg.provider = data.provider;
        assistantMsg.model = data.model;
        assistantMsg.cached = data.cached;
        assistantMsg.latency_s = data.latency_s;
        assistantMsg.fallback_chain = data.fallback_chain || [];
      } else if (currentMode === "doc") {
        const resp = await fetch(`${API_BASE}/answer`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            question: text,
            history: priorHistory,
            provider: selectedProvider,
            use_cache: useCache,
          }),
          signal: abortController.signal,
        });
        clearWakeTimer();
        if (!resp.ok) {
          const errBody = await resp.json().catch(() => ({}));
          throw new Error(errBody.detail || `HTTP ${resp.status}`);
        }
        const data = await resp.json();
        assistantMsg.loading = false;
        assistantMsg.content = data.answer || "";
        assistantMsg.docAnswer = {
          found: Boolean(data.found),
          citations: data.citations || [],
          rewritten_question: data.rewritten_question || null,
          best_score: data.best_score,
        };
        assistantMsg.provider = data.provider || "rag";
        assistantMsg.cached = Boolean(data.cached);
        assistantMsg.latency_s = data.latency_s;
        assistantMsg.fallback_chain = data.fallback_chain || [];
      } else {
        const resp = await fetch(`${API_BASE}/chat`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            message: text,
            history: priorHistory,
            provider: selectedProvider,
            use_cache: useCache,
            stream: true,
          }),
          signal: abortController.signal,
        });

        if (!resp.ok) {
          const errBody = await resp.json().catch(() => ({}));
          throw new Error(errBody.detail || `HTTP ${resp.status}`);
        }

        const reader = resp.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        let currentEvent = "message";

        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          clearWakeTimer();

          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split("\n");
          buffer = lines.pop() || "";

          for (const rawLine of lines) {
            const line = rawLine.trimEnd();
            if (line.startsWith("event:")) {
              currentEvent = line.slice(6).trim();
            } else if (line.startsWith("data:")) {
              const payload = JSON.parse(line.slice(5).trim());
              if (currentEvent === "meta") {
                assistantMsg.provider = payload.provider;
                assistantMsg.model = payload.model;
                assistantMsg.cached = Boolean(payload.cached);
                assistantMsg.fallback_chain = payload.fallback_chain || [];
              } else if (currentEvent === "token") {
                assistantMsg.content += payload.token || "";
                renderMessages();
              } else if (currentEvent === "done") {
                assistantMsg.streaming = false;
                assistantMsg.provider = payload.provider;
                assistantMsg.model = payload.model;
                assistantMsg.cached = Boolean(payload.cached);
                assistantMsg.latency_s = payload.latency_s;
                assistantMsg.fallback_chain = payload.fallback_chain || [];
              } else if (currentEvent === "error") {
                throw new Error(payload.message || "Streaming error");
              }
            }
          }
        }
        assistantMsg.streaming = false;
      }
    } catch (err) {
      clearWakeTimer();
      assistantMsg.streaming = false;
      assistantMsg.loading = false;
      if (err.name === "AbortError") {
        if (!assistantMsg.content) {
          assistantMsg.content = "_Generation stopped._";
        }
      } else {
        assistantMsg.error = err.message || "Request failed";
      }
    } finally {
      clearWakeTimer();
      abortController = null;
      setBusy(false);
      saveThreads();
      renderThreadList();
      renderMessages();
      promptInput.focus();
    }
  }

  collapseSidebarBtn.addEventListener("click", () => {
    appShell.classList.add("sidebar-collapsed");
  });

  openSidebarBtn.addEventListener("click", () => {
    appShell.classList.remove("sidebar-collapsed");
  });

  sidebarBackdrop?.addEventListener("click", () => {
    appShell.classList.add("sidebar-collapsed");
  });

  newChatBtn.addEventListener("click", () => {
    const active = getActiveThread();
    if (!active || active.messages.length === 0) {
      activeThreadId = null;
      renderMessages();
      closeSidebarOnMobile();
      promptInput.focus();
      return;
    }
    if (abortController) abortController.abort();
    activeThreadId = null;
    renderThreadList();
    renderMessages();
    closeSidebarOnMobile();
    promptInput.focus();
  });

  navChatBtn?.addEventListener("click", () => {
    setMode("chat");
    closeSidebarOnMobile();
    promptInput.focus();
  });

  navDocBtn?.addEventListener("click", () => {
    setMode("doc");
    closeSidebarOnMobile();
    promptInput.focus();
  });

  navExtractBtn?.addEventListener("click", () => {
    setMode("extract");
    closeSidebarOnMobile();
    promptInput.focus();
  });

  providerSelect.addEventListener("change", () => {
    const val = providerSelect.value;
    routePill.textContent =
      val === "auto"
        ? "Auto · Gemini → Groq → NVIDIA"
        : `Pinned · ${val.toUpperCase()}`;
  });

  modeChatBtn.addEventListener("click", () => setMode("chat"));
  modeDocBtn?.addEventListener("click", () => setMode("doc"));
  modeExtractBtn.addEventListener("click", () => setMode("extract"));

  promptInput.addEventListener("input", () => {
    promptInput.style.height = "auto";
    promptInput.style.height = Math.min(promptInput.scrollHeight, 180) + "px";
  });

  promptInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (!abortController) {
        sendPrompt(promptInput.value);
      }
    }
  });

  composerForm.addEventListener("submit", (e) => {
    e.preventDefault();
    if (abortController) {
      abortController.abort();
    } else {
      sendPrompt(promptInput.value);
    }
  });

  document.querySelectorAll(".starter-card").forEach((card) => {
    card.addEventListener("click", () => {
      const mode = card.getAttribute("data-mode") || "chat";
      const prompt = card.getAttribute("data-prompt") || "";
      setMode(mode);
      sendPrompt(prompt);
    });
  });

  clearCacheBtn?.addEventListener("click", async () => {
    try {
      const resp = await fetch(`${API_BASE}/api/cache/clear`, { method: "POST" });
      if (resp.ok) {
        const orig = clearCacheBtn.textContent;
        clearCacheBtn.textContent = "Cleared";
        setTimeout(() => {
          clearCacheBtn.textContent = orig;
        }, 1400);
      }
    } catch {
      // Ignore transient network errors
    }
  });

  if (window.innerWidth <= 760) {
    appShell.classList.add("sidebar-collapsed");
  }
  setMode("chat");
  renderThreadList();
  renderMessages();
})();
