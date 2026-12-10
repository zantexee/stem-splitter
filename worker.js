// Runs the model off the main thread: downloads + caches it, picks WebGPU or CPU, separates audio.
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs";
import { separate, SPECTROGRAM_SHAPE, WAVEFORM_SHAPE, SAMPLE_RATE } from "./dsp.js";
import { encodeWav, computePeaks } from "./wav.js";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
ort.env.wasm.numThreads = 1; // GitHub Pages can't send the headers multi-threading needs
ort.env.logLevel = "error";

// HTDemucs v4 (Meta, MIT), ONNX export by the WebNN project (MIT).
const MODEL_BASE = "https://huggingface.co/webnn/stem-separator/resolve/main/onnx/";
const GRAPH = "htdemucs_fwd.onnx";
const WEIGHTS = "htdemucs_fwd.onnx.data";
const SIZES = { [GRAPH]: 2385507, [WEIGHTS]: 168361984 };
const CACHE_NAME = "stem-splitter-model-v1";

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
let backend = null;
const post = (msg, transfer) => self.postMessage(msg, transfer || []);

async function fetchModelFile(name, onBytes) {
    const url = MODEL_BASE + name;
    let cache = null;
    try {
        cache = await caches.open(CACHE_NAME);
        const hit = await cache.match(url);
        if (hit) {
            const data = new Uint8Array(await hit.arrayBuffer());
            onBytes(data.length, true);
            return data;
        }
    } catch {
        cache = null;
    }
    const res = await fetch(url);
    if (!res.ok) throw new Error(`Model download failed (${res.status})`);
    const total = Number(res.headers.get("content-length")) || SIZES[name];
    const data = new Uint8Array(total);
    const reader = res.body.getReader();
    let received = 0;
    for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        data.set(value, received);
        received += value.length;
        onBytes(received, false);
    }
    if (cache) {
        try {
            await cache.put(url, new Response(data, { headers: { "content-type": "application/octet-stream" } }));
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
    const totalBytes = SIZES[GRAPH] + SIZES[WEIGHTS];
    let graphBytes = 0;
    let weightBytes = 0;
    let fromCache = true;
    const report = () =>
        post({ type: "download", loaded: graphBytes + weightBytes, total: totalBytes, cached: fromCache });
    const graph = await fetchModelFile(GRAPH, (n, c) => ((graphBytes = n), (fromCache &&= c), report()));
    const weights = await fetchModelFile(WEIGHTS, (n, c) => ((weightBytes = n), (fromCache &&= c), report()));

    post({ type: "status", text: "Preparing the model…" });
    let lastError;
    for (const provider of providers) {
        try {
            session = await ort.InferenceSession.create(graph, {
                executionProviders: [provider],
                externalData: [{ path: WEIGHTS, data: weights }],
                graphOptimizationLevel: "all",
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
    return separate({
        left,
        right,
        groups: groups.map(g => g.stems),
        runModel: async (spec, wave) => {
            const out = await session.run({
                x: new ort.Tensor("float32", spec, SPECTROGRAM_SHAPE),
                xt: new ort.Tensor("float32", wave, WAVEFORM_SHAPE),
            });
            const result = { specOut: out.x_out.data, waveOut: out.xt_out.data };
            out.x_out.dispose?.();
            out.xt_out.dispose?.();
            return result;
        },
        onProgress: (done, total) => {
            post({ type: "progress", done, total });
        },
    });
}

self.onmessage = async ({ data }) => {
    if (data.type !== "separate") return;
    const { left, right, mode } = data;
    const groups = MODES[mode] || MODES.voice;
    try {
        const t0 = performance.now();
        if (!session) await createSession((await hasWebGPU()) ? ["webgpu", "wasm"] : ["wasm"]);

        post({ type: "status", text: "Separating…" });
        let outputs;
        try {
            outputs = await runSeparation(left, right, groups);
        } catch (e) {
            if (backend !== "webgpu") throw e;
            // Some GPUs/drivers fail at run time; retry on the CPU.
            post({ type: "status", text: "GPU failed, retrying on CPU (slower)…" });
            await session.release?.();
            session = null;
            await createSession(["wasm"]);
            outputs = await runSeparation(left, right, groups);
        }

        post({ type: "status", text: "Writing files…" });
        const tracks = outputs.map(([l, r], i) => ({
            key: groups[i].key,
            label: groups[i].label,
            wav: encodeWav(l, r, SAMPLE_RATE),
            peaks: computePeaks(l, r),
        }));
        post(
            { type: "result", tracks, backend, seconds: (performance.now() - t0) / 1000 },
            tracks.map(t => t.wav),
        );
    } catch (e) {
        post({ type: "error", message: e?.message || String(e) });
    }
};
