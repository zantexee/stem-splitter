import { SAMPLE_RATE } from "./dsp.js?v=2";

const $ = id => document.getElementById(id);
const els = {
    device: $("device"), drop: $("drop"), file: $("file"), input: $("input"),
    fileName: $("file-name"), fileInfo: $("file-info"), original: $("original"),
    go: $("go"), warn: $("warn"), work: $("work"), stage: $("stage"), eta: $("eta"),
    barFill: $("bar-fill"), cancel: $("cancel"), error: $("error"),
    results: $("results"), summary: $("summary"), tracks: $("tracks"),
};

let worker = null;
let audio = null; // { file, name, left, right }; the samples move to the worker on each run
let urls = [];
let hasGPU = false;
// Phones and tablets kill pages that use a lot of memory, so they get the smaller model.
// iPads report themselves as Macs, but Macs have no touch screen.
const lite =
    /iPhone|iPad|iPod|Android/.test(navigator.userAgent) ||
    (/Macintosh/.test(navigator.userAgent) && navigator.maxTouchPoints > 1);

// ---------- device check ----------
(async () => {
    try {
        hasGPU = !!(navigator.gpu && (await navigator.gpu.requestAdapter()));
    } catch {}
    els.device.textContent = hasGPU
        ? "✓ GPU acceleration available"
        : "No GPU acceleration (WebGPU) here. Using the CPU, which is slower";
    els.device.className = "badge " + (hasGPU ? "ok" : "slow");
    navigator.storage?.persist?.().catch(() => {});
})();

// ---------- file input ----------
els.file.addEventListener("change", () => els.file.files[0] && loadFile(els.file.files[0]));
els.drop.addEventListener("keydown", e => (e.key === "Enter" || e.key === " ") && els.file.click());
["dragenter", "dragover"].forEach(t =>
    els.drop.addEventListener(t, e => (e.preventDefault(), els.drop.classList.add("over"))),
);
["dragleave", "drop"].forEach(t => els.drop.addEventListener(t, () => els.drop.classList.remove("over")));
els.drop.addEventListener("drop", e => {
    e.preventDefault();
    const f = e.dataTransfer.files[0];
    if (f) loadFile(f);
});

async function loadFile(file) {
    showError("");
    els.results.hidden = true;
    els.input.hidden = false;
    els.fileName.textContent = file.name;
    els.fileInfo.textContent = "Reading…";
    els.go.disabled = true;
    els.warn.hidden = true;
    revoke();
    els.original.src = track(URL.createObjectURL(file));
    audio = null;
    try {
        const { left, right, duration, channels } = await decode(file);
        audio = { file, left, right, name: file.name.replace(/\.[^.]+$/, "") };
        els.fileInfo.textContent = `${formatTime(duration)} · ${channels === 1 ? "mono" : "stereo"}`;
        els.go.disabled = false;
        if (duration > 15 * 60) {
            els.warn.hidden = false;
            els.warn.textContent =
                "Long file: this needs a lot of memory and time. If the tab crashes, split the file into shorter parts.";
        }
    } catch {
        audio = null;
        els.fileInfo.textContent = "";
        showError("Couldn't read this file. Try MP3, WAV or M4A, or a different browser.");
    }
}

async function decode(file) {
    const ctx = new OfflineAudioContext(2, 1, SAMPLE_RATE); // decodes and resamples to 44.1 kHz
    const buf = await ctx.decodeAudioData(await file.arrayBuffer());
    const left = buf.getChannelData(0).slice();
    const right = buf.numberOfChannels > 1 ? buf.getChannelData(1).slice() : left.slice();
    return { left, right, duration: buf.duration, channels: buf.numberOfChannels };
}

// ---------- separation ----------
els.go.addEventListener("click", start);
els.cancel.addEventListener("click", () => {
    run++;
    stopWorker();
    setBusy(false);
});

function stopWorker() {
    worker?.terminate();
    worker = null; // the model stays cached, so restarting is quick
}

let run = 0; // goes up on start and cancel, so a cancelled start can tell it is stale

async function start() {
    if (!audio) return;
    showError("");
    els.results.hidden = true;
    setBusy(true);
    setProgress(0, "Starting…", "");
    const mode = document.querySelector("input[name=mode]:checked").value;
    const thisRun = ++run;
    if (!audio.left) {
        try {
            Object.assign(audio, await decode(audio.file));
        } catch {
            if (thisRun !== run) return;
            setBusy(false);
            showError("Couldn't read this file again. Please choose it once more.");
            return;
        }
        if (thisRun !== run) return;
    }
    let segStart = 0;

    worker ??= new Worker("worker.js?v=2", { type: "module" });
    worker.onmessage = ({ data: m }) => {
        if (m.type === "download") {
            const pct = (m.loaded / m.total) * 100;
            setProgress(
                pct,
                m.cached ? "Loading model from cache…" : "Downloading model (one time only)…",
                `${(m.loaded / 1e6).toFixed(0)} / ${(m.total / 1e6).toFixed(0)} MB`,
            );
        } else if (m.type === "status") {
            els.stage.textContent = m.text;
            if (m.text.startsWith("Separating")) {
                setProgress(0, m.text, "");
                segStart = performance.now();
            }
        } else if (m.type === "progress") {
            const elapsed = (performance.now() - segStart) / 1000;
            const left = (elapsed / m.done) * (m.total - m.done);
            setProgress((m.done / m.total) * 100, "Separating…", m.done < m.total ? `about ${formatTime(left)} left` : "");
        } else if (m.type === "result") {
            if (lite) stopWorker(); // frees the model's memory for playback
            setBusy(false);
            showResults(m);
        } else if (m.type === "error") {
            setBusy(false);
            showError("Something went wrong: " + m.message);
        }
    };
    worker.onerror = e => {
        setBusy(false);
        showError("The separator crashed (possibly out of memory). Try a shorter file. " + (e.message || ""));
        worker = null;
    };
    // Moved, not copied, to save memory. Another run decodes the file again.
    const { left, right } = audio;
    audio.left = audio.right = null;
    worker.postMessage({ type: "separate", left, right, mode, lite }, [left.buffer, right.buffer]);
}

// ---------- results ----------
function showResults({ tracks, backend, seconds }) {
    els.tracks.textContent = "";
    for (const t of tracks) {
        const url = track(URL.createObjectURL(t.wav));
        const card = document.createElement("div");
        card.className = "card track";
        card.dataset.key = t.key;
        card.innerHTML = `
            <div class="row">
                <span class="name"></span>
                <a class="download" download>Download WAV</a>
            </div>
            <canvas></canvas>
            <audio controls preload="metadata"></audio>`;
        card.querySelector(".name").textContent = t.label;
        const a = card.querySelector("a");
        a.href = url;
        a.download = `${audio.name} - ${t.label}.wav`;
        const player = card.querySelector("audio");
        player.src = url;
        const canvas = card.querySelector("canvas");
        els.tracks.append(card);
        const draw = () => drawWave(canvas, t.peaks, player.duration ? player.currentTime / player.duration : 0);
        draw();
        player.addEventListener("timeupdate", draw);
        player.addEventListener("play", () => {
            document.querySelectorAll("audio").forEach(p => p !== player && p.pause());
        });
        canvas.addEventListener("click", e => {
            if (!player.duration) return;
            const r = canvas.getBoundingClientRect();
            player.currentTime = ((e.clientX - r.left) / r.width) * player.duration;
            draw();
        });
        new ResizeObserver(draw).observe(canvas);
    }
    els.summary.textContent = `Done in ${formatTime(seconds)} on ${backend === "webgpu" ? "GPU" : "CPU"}`;
    els.results.hidden = false;
    els.results.scrollIntoView({ behavior: "smooth", block: "start" });
}

function drawWave(canvas, peaks, progress) {
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (!w) return;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    const ctx = canvas.getContext("2d");
    ctx.scale(dpr, dpr);
    const style = getComputedStyle(canvas);
    const color = style.getPropertyValue("--color").trim() || "#3a5bd9";
    const dim = style.getPropertyValue("--line").trim() || "#ddd";
    const max = Math.max(0.01, ...peaks);
    const bars = Math.floor(w / 3);
    for (let i = 0; i < bars; i++) {
        const p = peaks[Math.floor((i / bars) * peaks.length)] / max;
        const bh = Math.max(1, p * (h - 4));
        ctx.fillStyle = i / bars < progress ? color : dim;
        ctx.fillRect(i * 3, (h - bh) / 2, 2, bh);
    }
}

// ---------- helpers ----------
function setBusy(busy) {
    els.work.hidden = !busy;
    els.go.disabled = busy || !audio;
    els.drop.style.pointerEvents = busy ? "none" : "";
    els.drop.style.opacity = busy ? 0.5 : "";
}
function setProgress(pct, stage, eta) {
    els.barFill.style.width = `${pct}%`;
    els.stage.textContent = stage;
    els.eta.textContent = eta;
}
function showError(msg) {
    els.error.hidden = !msg;
    els.error.textContent = msg;
}
function track(url) {
    urls.push(url);
    return url;
}
function revoke() {
    urls.forEach(u => URL.revokeObjectURL(u));
    urls = [];
}
function formatTime(s) {
    s = Math.max(0, Math.round(s));
    const m = Math.floor(s / 60);
    return m ? `${m}:${String(s % 60).padStart(2, "0")}` : `${s}s`;
}
