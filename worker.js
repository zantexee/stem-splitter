// Runs the model off the main thread: downloads + caches it, picks WebGPU or CPU, separates audio.
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs";
import { separate, segmentLayout, SAMPLE_RATE } from "./dsp.js?v=2";
import { WavWriter } from "./wav.js?v=2";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
ort.env.wasm.numThreads = 1; // GitHub Pages can't send the headers multi-threading needs
ort.env.logLevel = "error";

// HTDemucs v4 (Meta, MIT), ONNX export by the WebNN project (MIT).
const MODEL_BASE = "https://huggingface.co/webnn/stem-separator/resolve/main/onnx/";
const WEIGHTS = { name: "htdemucs_fwd.onnx.data", url: MODEL_BASE + "htdemucs_fwd.onnx.data", size: 168361984 };
// Same weights, two segment lengths. The full model peaks at about 2.5 GB, which crashes the page
// on phones. The lite graph (made by tools/shorten_model.py) works on 1.5 s pieces instead.
const MODELS = {
    full: { graph: { url: MODEL_BASE + "htdemucs_fwd.onnx", size: 2385507 }, layout: segmentLayout(336) },
    lite: {
        graph: { url: new URL("models/htdemucs_fwd_63.onnx", import.meta.url).href, size: 2283485 },
        layout: segmentLayout(63),
        // Trade a little speed for less memory: no memory pools, no second copy of the weights.
        sessionOptions: {
            enableCpuMemArena: false,
            enableMemPattern: false,
            extra: { session: { disable_prepacking: "1" } },
        },
    },
};
const CACHE_NAME = "stem-splitter-model-v1";
const CACHE_PART = 16 * 1024 * 1024;

const MODES = {
    voice: [
        { key: "voice", label: "Voice", stems: [3] },
        { key: "background", label: "Background", stems: [0, 1, 2] },
    ],
    stems: [
        { key: "vocals", label: "Vocals", stems: [3] },
        { key: "drums", label: "Drums", stems: [0] },
        { key: "bass", label: "Bass", stems: [1] },
        { key: "other", label: "Other", stems: [2] },
    ],
};

let session = null;
let model = null;
let backend = null;
const post = msg => self.postMessage(msg);

async function readCached(cache, { url, size }) {
    const whole = await cache.match(url);
    if (whole) {
        const data = new Uint8Array(await whole.arrayBuffer());
        return data.length === size ? data : null;
    }
    if (!(await cache.match(`${url}?part=0`))) return null;
    const data = new Uint8Array(size);
    for (let start = 0; start < size; start += CACHE_PART) {
        const hit = await cache.match(`${url}?part=${start / CACHE_PART}`);
        if (!hit) return null;
        const part = new Uint8Array(await hit.arrayBuffer());
        if (part.length !== Math.min(CACHE_PART, size - start)) return null;
        data.set(part, start);
    }
    return data;
}

async function fetchModelFile(file, onBytes) {
    const { url, size } = file;
    let cache = null;
    try {
        cache = await caches.open(CACHE_NAME);
        const data = await readCached(cache, file);
        if (data) {
            onBytes(size, true);
            return data;
        }
    } catch {
        // No usable cache (e.g. private mode): download instead.
    }
    const res = await fetch(url);
    if (!res.ok) throw new Error(`Model download failed (${res.status})`);
    const data = new Uint8Array(size);
    const reader = res.body.getReader();
    let received = 0;
    for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        if (received + value.length > size) throw new Error("Model download failed (unexpected size)");
        data.set(value, received);
        received += value.length;
        onBytes(received, false);
    }
    if (received !== size) throw new Error("Model download was cut off. Please try again.");
    if (cache) {
        try {
            // Stored in parts, because storing it whole needs a second full copy in memory.
            await cache.delete(url);
            for (let start = 0; start < size; start += CACHE_PART) {
                const part = data.subarray(start, Math.min(start + CACHE_PART, size));
                await cache.put(`${url}?part=${start / CACHE_PART}`, new Response(part));
            }
        } catch {
            // Storage full or private mode: still works, just re-downloads next time.
        }
    }
    return data;
}

async function hasWebGPU() {
    try {
        return !!(navigator.gpu && (await navigator.gpu.requestAdapter()));
    } catch {
        return false;
    }
}

async function createSession(providers) {
    const totalBytes = model.graph.size + WEIGHTS.size;
    let graphBytes = 0;
    let weightBytes = 0;
    let fromCache = true;
    const report = () =>
        post({ type: "download", loaded: graphBytes + weightBytes, total: totalBytes, cached: fromCache });
    const graph = await fetchModelFile(model.graph, (n, c) => ((graphBytes = n), (fromCache &&= c), report()));
    const weights = await fetchModelFile(WEIGHTS, (n, c) => ((weightBytes = n), (fromCache &&= c), report()));

    post({ type: "status", text: "Preparing the model…" });
    let lastError;
    for (const provider of providers) {
        try {
            session = await ort.InferenceSession.create(graph, {
                executionProviders: [provider],
                externalData: [{ path: WEIGHTS.name, data: weights }],
                graphOptimizationLevel: "all",
                ...model.sessionOptions,
            });
            backend = provider;
            post({ type: "backend", name: provider });
            return;
        } catch (e) {
            lastError = e;
        }
    }
    throw lastError || new Error("Could not start the model");
}

async function runSeparation(left, right, groups) {
    const writers = groups.map(() => new WavWriter(left.length, SAMPLE_RATE));
    await separate({
        left,
        right,
        layout: model.layout,
        groups: groups.map(g => g.stems),
        runModel: async (spec, wave) => {
            const out = await session.run({
                x: new ort.Tensor("float32", spec, model.layout.spectrogramShape),
                xt: new ort.Tensor("float32", wave, model.layout.waveformShape),
            });
            const result = { specOut: out.x_out.data, waveOut: out.xt_out.data };
            out.x_out.dispose?.();
            out.xt_out.dispose?.();
            return result;
        },
        onAudio: (g, start, l, r) => writers[g].write(start, l, r),
        onProgress: (done, total) => {
            post({ type: "progress", done, total });
        },
    });
    return writers;
}

self.onmessage = async ({ data }) => {
    if (data.type !== "separate") return;
    const { left, right, mode, lite } = data;
    model = lite ? MODELS.lite : MODELS.full;
    const groups = MODES[mode] || MODES.voice;
    try {
        const t0 = performance.now();
        if (!session) await createSession((await hasWebGPU()) ? ["webgpu", "wasm"] : ["wasm"]);

        post({ type: "status", text: "Separating…" });
        let writers;
        try {
            writers = await runSeparation(left, right, groups);
        } catch (e) {
            if (backend !== "webgpu") throw e;
            // Some GPUs/drivers fail at run time; retry on the CPU.
            post({ type: "status", text: "GPU failed, retrying on CPU (slower)…" });
            try {
                await session.release();
            } catch {}
            session = null;
            await createSession(["wasm"]);
            writers = await runSeparation(left, right, groups);
        }

        post({ type: "status", text: "Writing files…" });
        const tracks = writers.map((w, i) => ({
            key: groups[i].key,
            label: groups[i].label,
            wav: w.finish(),
            peaks: w.peaks,
        }));
        post({ type: "result", tracks, backend, seconds: (performance.now() - t0) / 1000 });
    } catch (e) {
        post({ type: "error", message: e?.message || String(e) });
    }
};
