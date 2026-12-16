(() => {
  const modelSelect = document.getElementById("modelSelect");
  const modelMeta = document.getElementById("modelMeta");
  const browseFolderBtn = document.getElementById("browseFolderBtn");
  const refreshModelsBtn = document.getElementById("refreshModelsBtn");
  const registerPathForm = document.getElementById("registerPathForm");
  const customPathInput = document.getElementById("customPathInput");

  const recordBtn = document.getElementById("recordBtn");
  const recordBtnLabel = document.getElementById("recordBtnLabel");
  const rawMicToggle = document.getElementById("rawMicToggle");
  const levelBar = document.getElementById("levelBar");

  const RAW_MIC_STORAGE_KEY = "ruasr2_raw_mic";

  const statusBadge = document.getElementById("statusBadge");
  const statusText = document.getElementById("statusText");
  const errorBox = document.getElementById("errorBox");

  const transcriptBox = document.getElementById("transcriptBox");
  const placeholderText = document.getElementById("placeholderText");
  const finalTextEl = document.getElementById("finalText");
  const partialTextEl = document.getElementById("partialText");
  const copyBtn = document.getElementById("copyBtn");
  const clearBtn = document.getElementById("clearBtn");

  let models = [];
  let ws = null;
  let serverState = "idle"; // idle | loading | ready | recording | stopping
  let isRecording = false;
  let pendingStart = false;
  let isBrowsing = false;

  let mediaStream = null;
  let audioCtx = null;
  let workletNode = null;
  let sourceNode = null;

  const finalSegments = [];
  let currentPartial = "";

  function syncIdleStatus() {
    if (!ws || ws.readyState !== WebSocket.OPEN) {
      statusBadge.dataset.state = "error";
      statusText.textContent = "Нет связи с сервером…";
      return;
    }
    if (serverState === "loading" || serverState === "recording" || serverState === "stopping") {
      return;
    }
    if (modelSelect.value) {
      serverState = "ready";
      statusBadge.dataset.state = "ready";
      statusText.textContent = "Готово к работе";
    } else {
      serverState = "idle";
      statusBadge.dataset.state = "idle";
      statusText.textContent = "Модель не выбрана";
    }
  }

  function setStatus(state, message) {
    serverState = state;
    if (state === "idle" || state === "ready") {
      syncIdleStatus();
    } else {
      statusBadge.dataset.state = state;
      statusText.textContent = message;
    }
    updateButtons();
  }

  function showError(message) {
    if (!message) {
      errorBox.classList.add("hidden");
      errorBox.textContent = "";
      return;
    }
    errorBox.textContent = message;
    errorBox.classList.remove("hidden");
  }

  function updateButtons() {
    const wsReady = ws && ws.readyState === WebSocket.OPEN;
    const hasModel = Boolean(modelSelect.value);
    const busy = serverState === "loading" || serverState === "stopping";

    modelSelect.disabled = isRecording || busy || models.length === 0;
    browseFolderBtn.disabled = isRecording || busy || isBrowsing;
    refreshModelsBtn.disabled = isRecording || busy || isBrowsing;
    if (rawMicToggle) {
      rawMicToggle.disabled = isRecording || pendingStart || busy;
    }
    recordBtn.disabled = !wsReady || !hasModel || busy;

    recordBtn.classList.toggle("recording", isRecording);
    if (serverState === "loading") {
      recordBtnLabel.textContent = "Загрузка модели…";
    } else if (serverState === "stopping") {
      recordBtnLabel.textContent = "Завершение…";
    } else if (isRecording) {
      recordBtnLabel.textContent = "Завершить диктовку";
    } else {
      recordBtnLabel.textContent = "Начать диктовку";
    }

    const hasText = finalSegments.length > 0 || currentPartial.length > 0;
    copyBtn.disabled = !hasText;
    clearBtn.disabled = !hasText;
  }

  function renderTranscript() {
    const joinedFinal = finalSegments.join(" ");
    const hasAnything = joinedFinal.length > 0 || currentPartial.length > 0;

    placeholderText.classList.toggle("hidden", hasAnything);
    finalTextEl.textContent = joinedFinal;
    partialTextEl.textContent = currentPartial
      ? (joinedFinal ? " " : "") + currentPartial
      : "";

    transcriptBox.scrollTop = transcriptBox.scrollHeight;
    updateButtons();
  }

  function updateModelMeta() {
    const selected = models.find((m) => m.id === modelSelect.value);
    if (!selected) {
      modelMeta.textContent = "Положите модель в папку проекта или нажмите «Выбрать папку…»";
      return;
    }
    modelMeta.textContent = `${selected.engine} · ${selected.family} · ${selected.path}`;
  }

  function renderModels(list, preferId = null) {
    models = list || [];
    const prevValue = preferId || modelSelect.value;
    modelSelect.innerHTML = "";

    if (models.length === 0) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "Модели не найдены";
      modelSelect.appendChild(opt);
    } else {
      for (const m of models) {
        const opt = document.createElement("option");
        opt.value = m.id;
        opt.textContent = `${m.name} [${m.engine}]`;
        modelSelect.appendChild(opt);
      }
      if (prevValue && models.some((m) => m.id === prevValue)) {
        modelSelect.value = prevValue;
      } else {
        modelSelect.value = models[0].id;
      }
    }

    updateModelMeta();
    syncIdleStatus();
    updateButtons();
  }

  async function fetchModels(rescan = false) {
    try {
      const resp = await fetch(rescan ? "/api/models/scan" : "/api/models", {
        method: rescan ? "POST" : "GET",
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      renderModels(data.models);
      showError("");
    } catch (err) {
      showError(`Не удалось получить список моделей: ${err.message}`);
    }
  }

  function connectWebSocket() {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const url = `${proto}//${location.host}/ws/dictation`;
    ws = new WebSocket(url);
    ws.binaryType = "arraybuffer";

    ws.addEventListener("open", () => {
      showError("");
      setStatus("idle", "");
    });

    ws.addEventListener("message", (event) => {
      let msg;
      try {
        msg = JSON.parse(event.data);
      } catch {
        return;
      }

      if (msg.type === "state") {
        if (msg.state === "recording") {
          isRecording = true;
          pendingStart = false;
        } else if (msg.state === "ready" || msg.state === "idle") {
          if (isRecording) {
            stopAudioCapture();
          }
          isRecording = false;
          pendingStart = false;
        }
        setStatus(msg.state, msg.message || msg.state);
      } else if (msg.type === "partial") {
        currentPartial = msg.text || "";
        renderTranscript();
      } else if (msg.type === "final") {
        const text = (msg.text || "").trim();
        if (text) {
          finalSegments.push(text);
          currentPartial = "";
          renderTranscript();
        }
      } else if (msg.type === "error") {
        showError(msg.message || "Неизвестная ошибка сервера");
        if (pendingStart || isRecording) {
          pendingStart = false;
          isRecording = false;
          stopAudioCapture();
          updateButtons();
        }
      }
    });

    ws.addEventListener("close", () => {
      if (isRecording) {
        stopAudioCapture();
        isRecording = false;
      }
      pendingStart = false;
      setStatus("error", "Нет связи с сервером…");
      setTimeout(connectWebSocket, 1500);
    });
  }

  async function startAudioCapture() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error("Браузер не поддерживает захват микрофона (откройте страницу через http://127.0.0.1 или localhost).");
    }

    const rawMic = Boolean(rawMicToggle && rawMicToggle.checked);
    mediaStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: !rawMic,
        noiseSuppression: !rawMic,
        autoGainControl: !rawMic,
      },
      video: false,
    });

    const AudioContextCtor = window.AudioContext || window.webkitAudioContext;
    audioCtx = new AudioContextCtor({ sampleRate: 16000 });
    if (audioCtx.state === "suspended") {
      await audioCtx.resume();
    }

    await audioCtx.audioWorklet.addModule("/static/pcm-worklet.js");
    sourceNode = audioCtx.createMediaStreamSource(mediaStream);
    workletNode = new AudioWorkletNode(audioCtx, "pcm16-worklet-processor");

    workletNode.port.onmessage = (event) => {
      const { pcm, rms } = event.data;
      const pct = Math.min(100, Math.round(rms * 420));
      levelBar.style.width = `${pct}%`;
      levelBar.classList.toggle("active", pct > 6);

      if (isRecording && ws && ws.readyState === WebSocket.OPEN) {
        ws.send(pcm);
      }
    };

    sourceNode.connect(workletNode);
    // Подключаем к destination с нулевым усилением, чтобы AudioWorklet не засыпал в части браузеров
    const muteGain = audioCtx.createGain();
    muteGain.gain.value = 0;
    workletNode.connect(muteGain);
    muteGain.connect(audioCtx.destination);
  }

  function stopAudioCapture() {
    levelBar.style.width = "0%";
    levelBar.classList.remove("active");

    if (workletNode) {
      workletNode.port.onmessage = null;
      try { workletNode.disconnect(); } catch {}
      workletNode = null;
    }
    if (sourceNode) {
      try { sourceNode.disconnect(); } catch {}
      sourceNode = null;
    }
    if (audioCtx) {
      audioCtx.close().catch(() => {});
      audioCtx = null;
    }
    if (mediaStream) {
      for (const track of mediaStream.getTracks()) {
        track.stop();
      }
      mediaStream = null;
    }
  }

  async function startDictation() {
    const modelId = modelSelect.value;
    if (!modelId || !ws || ws.readyState !== WebSocket.OPEN) return;

    showError("");
    pendingStart = true;
    updateButtons();

    try {
      await startAudioCapture();
    } catch (err) {
      pendingStart = false;
      stopAudioCapture();
      updateButtons();
      showError(`Доступ к микрофону: ${err.message}`);
      return;
    }

    ws.send(JSON.stringify({ type: "start", model_id: modelId }));
  }

  function stopDictation() {
    stopAudioCapture();
    isRecording = false;
    pendingStart = false;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "stop" }));
    }
    updateButtons();
  }

  recordBtn.addEventListener("click", () => {
    if (isRecording || pendingStart) {
      stopDictation();
    } else {
      startDictation();
    }
  });

  modelSelect.addEventListener("change", () => {
    updateModelMeta();
    syncIdleStatus();
    updateButtons();
  });

  refreshModelsBtn.addEventListener("click", () => {
    fetchModels(true);
  });

  browseFolderBtn.addEventListener("click", async () => {
    if (isBrowsing) return;
    isBrowsing = true;
    const origText = browseFolderBtn.textContent;
    browseFolderBtn.textContent = "Выбор…";
    showError("");
    updateButtons();

    try {
      const resp = await fetch("/api/models/browse", { method: "POST" });
      const data = await resp.json();
      if (resp.status === 501) {
        registerPathForm.classList.remove("hidden");
        customPathInput.focus();
        throw new Error(data.detail || "Системный диалог недоступен — введите путь вручную");
      }
      if (!resp.ok) {
        throw new Error(data.detail || `HTTP ${resp.status}`);
      }
      if (!data.cancelled) {
        const firstAdded = data.added && data.added[0] ? data.added[0].id : null;
        renderModels(data.models, firstAdded);
        registerPathForm.classList.add("hidden");
      }
    } catch (err) {
      showError(err.message);
    } finally {
      isBrowsing = false;
      browseFolderBtn.textContent = origText;
      updateButtons();
    }
  });

  registerPathForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const rawPath = customPathInput.value.trim();
    if (!rawPath) return;

    showError("");
    try {
      const resp = await fetch("/api/models/register", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path: rawPath }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.detail || `HTTP ${resp.status}`);
      }
      const firstAdded = data.added && data.added[0] ? data.added[0].id : null;
      renderModels(data.models, firstAdded);
      customPathInput.value = "";
      registerPathForm.classList.add("hidden");
    } catch (err) {
      showError(err.message);
    }
  });

  copyBtn.addEventListener("click", async () => {
    const full = [finalSegments.join(" "), currentPartial].filter(Boolean).join(" ").trim();
    if (!full) return;
    try {
      await navigator.clipboard.writeText(full);
      const orig = copyBtn.textContent;
      copyBtn.textContent = "Скопировано";
      setTimeout(() => { copyBtn.textContent = orig; }, 1200);
    } catch {
      showError("Не удалось скопировать текст в буфер обмена");
    }
  });

  clearBtn.addEventListener("click", () => {
    finalSegments.length = 0;
    currentPartial = "";
    renderTranscript();
  });

  if (rawMicToggle) {
    try {
      rawMicToggle.checked = localStorage.getItem(RAW_MIC_STORAGE_KEY) === "1";
    } catch {}
    rawMicToggle.addEventListener("change", () => {
      try {
        localStorage.setItem(RAW_MIC_STORAGE_KEY, rawMicToggle.checked ? "1" : "0");
      } catch {}
    });
  }

  // Инициализация
  fetchModels(false);
  connectWebSocket();
})();
