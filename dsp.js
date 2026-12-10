// Signal processing around the HTDemucs ONNX forward pass: segmenting, STFT / iSTFT,
// input normalization, de-normalization and overlap-add.
//
// Adapted from Microsoft's WebNN Developer Preview stem-separator demo (htdemucs.js),
// Copyright (c) Microsoft Corporation, MIT License:
// https://github.com/microsoft/webnn-developer-preview/tree/main/demos/stem-separator
//
// Changes from the original: stems can be summed into groups before the iSTFT
// (e.g. "voice" vs. "background"), overlap is 25% like Demucs' default, and the
// separation loop takes any model runner, so the same code runs in the browser and in Node.

export const SAMPLE_RATE = 44100;
export const SEGMENT_LENGTH = 343980; // 7.8 s, the length HTDemucs was trained on
export const OVERLAP = SEGMENT_LENGTH / 4; // 85995 samples
export const HOP = SEGMENT_LENGTH - OVERLAP;
export const STEM_NAMES = ["drums", "bass", "other", "vocals"];

const FFT_SIZE = 4096;
const STFT_HOP = 1024;
const FREQUENCY_BINS = FFT_SIZE / 2; // Nyquist bin dropped
const TIME_FRAMES = 336;
export const SPECTROGRAM_SHAPE = [1, 4, FREQUENCY_BINS, TIME_FRAMES];
export const WAVEFORM_SHAPE = [1, 2, SEGMENT_LENGTH];
// Demucs reflect-pads (1536, ...) and torch.stft(center=True) reflect-pads (2048, 2048) again.
const DEMUCS_PAD = (STFT_HOP / 2) * 3;
const CENTER_PAD = FFT_SIZE / 2;
const STFT_SCALE = 1 / Math.sqrt(FFT_SIZE); // torch.stft normalized=True
const NORMALIZE_EPSILON = 1e-5;
const CHANNEL_SIZE = FREQUENCY_BINS * TIME_FRAMES;

// ---------------------------------------------------------------------------
// Segmenting and overlap-add
// ---------------------------------------------------------------------------

export function segmentCount(totalSamples) {
    return Math.max(1, Math.ceil((totalSamples - OVERLAP) / HOP));
}

function extractSegment(left, right, index) {
    const start = index * HOP;
    const end = Math.min(start + SEGMENT_LENGTH, left.length);
    const segment = new Float32Array(2 * SEGMENT_LENGTH); // zero-padded past the end
    segment.set(left.subarray(start, end), 0);
    segment.set(right.subarray(start, end), SEGMENT_LENGTH);
    return segment;
}

// Trapezoid crossfade: ramps over the overlapping regions, flat in the middle.
function buildOverlapWeights() {
    const weights = new Float32Array(SEGMENT_LENGTH);
    for (let i = 0; i < SEGMENT_LENGTH; i++) {
        if (i < OVERLAP) weights[i] = (i + 1) / OVERLAP;
        else if (i >= SEGMENT_LENGTH - OVERLAP) weights[i] = (SEGMENT_LENGTH - i) / OVERLAP;
        else weights[i] = 1;
    }
    return weights;
}

// ---------------------------------------------------------------------------
// FFT (radix-2, size FFT_SIZE)
// ---------------------------------------------------------------------------

const HANN_WINDOW = (() => {
    const w = new Float32Array(FFT_SIZE);
    for (let i = 0; i < FFT_SIZE; i++) w[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / FFT_SIZE);
    return w;
})();

const TWIDDLE_COS = new Float32Array(FFT_SIZE / 2);
const TWIDDLE_SIN = new Float32Array(FFT_SIZE / 2);
for (let i = 0; i < FFT_SIZE / 2; i++) {
    const angle = (-2 * Math.PI * i) / FFT_SIZE;
    TWIDDLE_COS[i] = Math.cos(angle);
    TWIDDLE_SIN[i] = Math.sin(angle);
}

const BIT_REVERSE = (() => {
    const table = new Uint32Array(FFT_SIZE);
    const bits = Math.log2(FFT_SIZE) | 0;
    for (let i = 0; i < FFT_SIZE; i++) {
        let r = 0;
        let v = i;
        for (let b = 0; b < bits; b++) {
            r = (r << 1) | (v & 1);
            v >>= 1;
        }
        table[i] = r;
    }
    return table;
})();

const FFT_RE = new Float32Array(FFT_SIZE);
const FFT_IM = new Float32Array(FFT_SIZE);

function fftInPlace(re, im) {
    for (let i = 0; i < FFT_SIZE; i++) {
        const j = BIT_REVERSE[i];
        if (j > i) {
            let t = re[i];
            re[i] = re[j];
            re[j] = t;
            t = im[i];
            im[i] = im[j];
            im[j] = t;
        }
    }
    for (let size = 2; size <= FFT_SIZE; size <<= 1) {
        const half = size >> 1;
        const step = FFT_SIZE / size;
        for (let start = 0; start < FFT_SIZE; start += size) {
            for (let k = 0; k < half; k++) {
                const wr = TWIDDLE_COS[k * step];
                const wi = TWIDDLE_SIN[k * step];
                const a = start + k;
                const b = a + half;
                const pr = wr * re[b] - wi * im[b];
                const pi = wr * im[b] + wi * re[b];
                re[b] = re[a] - pr;
                im[b] = im[a] - pi;
                re[a] += pr;
                im[a] += pi;
            }
        }
    }
}

// Real part of ifft(x) = conj(fft(conj(x))) / n.
function inverseFftRealInPlace(re, im) {
    for (let i = 0; i < FFT_SIZE; i++) im[i] = -im[i];
    fftInPlace(re, im);
    for (let i = 0; i < FFT_SIZE; i++) re[i] /= FFT_SIZE;
}

// ---------------------------------------------------------------------------
// STFT / iSTFT, matching demucs htdemucs._spec / _ispec
// ---------------------------------------------------------------------------

function padReflect(signal, padLeft, padRight) {
    const n = signal.length;
    const out = new Float32Array(padLeft + n + padRight);
    out.set(signal, padLeft);
    for (let i = 0; i < padLeft; i++) out[padLeft - 1 - i] = signal[i + 1];
    for (let i = 0; i < padRight; i++) out[padLeft + n + i] = signal[n - 2 - i];
    return out;
}

function stftChannel(signal, output, reOffset, imOffset) {
    const demucsPadded = padReflect(signal, DEMUCS_PAD, DEMUCS_PAD + TIME_FRAMES * STFT_HOP - signal.length);
    const centered = padReflect(demucsPadded, CENTER_PAD, CENTER_PAD);
    for (let frame = 0; frame < TIME_FRAMES; frame++) {
        const start = (frame + 2) * STFT_HOP; // demucs keeps frames [2, 2 + TIME_FRAMES)
        for (let i = 0; i < FFT_SIZE; i++) {
            FFT_RE[i] = centered[start + i] * HANN_WINDOW[i];
            FFT_IM[i] = 0;
        }
        fftInPlace(FFT_RE, FFT_IM);
        for (let bin = 0; bin < FREQUENCY_BINS; bin++) {
            output[reOffset + bin * TIME_FRAMES + frame] = FFT_RE[bin] * STFT_SCALE;
            output[imOffset + bin * TIME_FRAMES + frame] = FFT_IM[bin] * STFT_SCALE;
        }
    }
}

// `re` / `im` hold (FREQUENCY_BINS + 1) x frameCount half-spectra.
function istftChannel(re, im, frameCount) {
    const halfBins = FFT_SIZE / 2 + 1;
    const rawLength = (frameCount - 1) * STFT_HOP + FFT_SIZE;
    const acc = new Float32Array(rawLength);
    const windowSum = new Float32Array(rawLength);
    const scale = Math.sqrt(FFT_SIZE);
    for (let frame = 0; frame < frameCount; frame++) {
        for (let bin = 0; bin < halfBins; bin++) {
            FFT_RE[bin] = re[bin * frameCount + frame];
            FFT_IM[bin] = im[bin * frameCount + frame];
        }
        for (let bin = 1; bin < FFT_SIZE / 2; bin++) {
            FFT_RE[FFT_SIZE - bin] = FFT_RE[bin];
            FFT_IM[FFT_SIZE - bin] = -FFT_IM[bin];
        }
        inverseFftRealInPlace(FFT_RE, FFT_IM);
        const base = frame * STFT_HOP;
        for (let i = 0; i < FFT_SIZE; i++) {
            const w = HANN_WINDOW[i];
            acc[base + i] += FFT_RE[i] * w * scale;
            windowSum[base + i] += w * w;
        }
    }
    for (let i = 0; i < rawLength; i++) if (windowSum[i] > 1e-8) acc[i] /= windowSum[i];
    return acc.subarray(CENTER_PAD, rawLength - CENTER_PAD);
}

// ---------------------------------------------------------------------------
// Model input / output
// ---------------------------------------------------------------------------

// (values - mean) / (eps + std), unbiased std like torch.Tensor.std.
function normalizeInPlace(values) {
    const n = values.length;
    let sum = 0;
    for (let i = 0; i < n; i++) sum += values[i];
    const mean = sum / n;
    let sq = 0;
    for (let i = 0; i < n; i++) {
        const d = values[i] - mean;
        sq += d * d;
    }
    const std = Math.sqrt(sq / (n - 1));
    const k = 1 / (NORMALIZE_EPSILON + std);
    for (let i = 0; i < n; i++) values[i] = (values[i] - mean) * k;
    return { mean, std };
}

function preForward(segment) {
    const spectrogram = new Float32Array(4 * CHANNEL_SIZE); // [re_L, im_L, re_R, im_R]
    stftChannel(segment.subarray(0, SEGMENT_LENGTH), spectrogram, 0, CHANNEL_SIZE);
    stftChannel(segment.subarray(SEGMENT_LENGTH), spectrogram, 2 * CHANNEL_SIZE, 3 * CHANNEL_SIZE);
    const specStats = normalizeInPlace(spectrogram);
    const waveform = segment.slice();
    const waveStats = normalizeInPlace(waveform);
    return { spectrogram, waveform, specStats, waveStats };
}

// Turns x_out [1, 16, F, T] and xt_out [1, 8, SEGMENT_LENGTH] into one stereo waveform per group.
// Both branches are linear after de-normalization, so the stems of a group are summed before
// the (expensive) iSTFT. Returns Float32Array laid out [group][channel][SEGMENT_LENGTH].
function postForward(specOut, waveOut, specStats, waveStats, groups) {
    const paddedFrames = TIME_FRAMES + 4; // _ispec pads 2 zero frames each side + a zero Nyquist bin
    const re = new Float32Array((FREQUENCY_BINS + 1) * paddedFrames);
    const im = new Float32Array(re.length);
    const out = new Float32Array(groups.length * 2 * SEGMENT_LENGTH);
    groups.forEach((stems, g) => {
        for (let ch = 0; ch < 2; ch++) {
            re.fill(0);
            im.fill(0);
            for (const stem of stems) {
                const reOffset = (stem * 4 + ch * 2) * CHANNEL_SIZE;
                const imOffset = reOffset + CHANNEL_SIZE;
                for (let bin = 0; bin < FREQUENCY_BINS; bin++) {
                    const src = bin * TIME_FRAMES;
                    const dst = bin * paddedFrames + 2;
                    for (let f = 0; f < TIME_FRAMES; f++) {
                        re[dst + f] += specOut[reOffset + src + f] * specStats.std + specStats.mean;
                        im[dst + f] += specOut[imOffset + src + f] * specStats.std + specStats.mean;
                    }
                }
            }
            const spectral = istftChannel(re, im, paddedFrames);
            const dst = (g * 2 + ch) * SEGMENT_LENGTH;
            for (let i = 0; i < SEGMENT_LENGTH; i++) out[dst + i] = spectral[DEMUCS_PAD + i];
            for (const stem of stems) {
                const src = (stem * 2 + ch) * SEGMENT_LENGTH;
                for (let i = 0; i < SEGMENT_LENGTH; i++) {
                    out[dst + i] += waveOut[src + i] * waveStats.std + waveStats.mean;
                }
            }
        }
    });
    return out;
}

// ---------------------------------------------------------------------------
// Whole-track separation
// ---------------------------------------------------------------------------

/**
 * @param left, right  Float32Array, 44.1 kHz
 * @param groups       array of stem-index arrays, e.g. [[3], [0, 1, 2]] for voice / background
 * @param runModel     async (spectrogram, waveform) => { specOut, waveOut } (Float32Arrays)
 * @param onProgress   (done, total) => void
 * @returns array of [left, right] Float32Arrays, one per group
 */
export async function separate({ left, right, groups, runModel, onProgress = () => {} }) {
    const total = left.length;
    const count = segmentCount(total);
    const weights = buildOverlapWeights();
    const outputs = groups.map(() => [new Float32Array(total), new Float32Array(total)]);
    const weightTotals = new Float32Array(total);

    for (let s = 0; s < count; s++) {
        const start = s * HOP;
        const pre = preForward(extractSegment(left, right, s));
        const { specOut, waveOut } = await runModel(pre.spectrogram, pre.waveform);
        const sources = postForward(specOut, waveOut, pre.specStats, pre.waveStats, groups);
        const n = Math.min(SEGMENT_LENGTH, total - start);
        outputs.forEach(([l, r], g) => {
            const lo = g * 2 * SEGMENT_LENGTH;
            const ro = lo + SEGMENT_LENGTH;
            for (let i = 0; i < n; i++) {
                l[start + i] += sources[lo + i] * weights[i];
                r[start + i] += sources[ro + i] * weights[i];
            }
        });
        for (let i = 0; i < n; i++) weightTotals[start + i] += weights[i];
        onProgress(s + 1, count);
    }

    for (const [l, r] of outputs) {
        for (let i = 0; i < total; i++) {
            const w = weightTotals[i];
            if (w > 0) {
                l[i] /= w;
                r[i] /= w;
            }
        }
    }
    return outputs;
}
