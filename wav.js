// 16-bit stereo PCM WAV encoder and waveform peak extraction.

export function encodeWav(left, right, sampleRate) {
    const n = left.length;
    const buffer = new ArrayBuffer(44 + n * 4);
    const v = new DataView(buffer);
    const str = (o, s) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
    str(0, "RIFF");
    v.setUint32(4, 36 + n * 4, true);
    str(8, "WAVEfmt ");
    v.setUint32(16, 16, true);
    v.setUint16(20, 1, true); // PCM
    v.setUint16(22, 2, true); // stereo
    v.setUint32(24, sampleRate, true);
    v.setUint32(28, sampleRate * 4, true);
    v.setUint16(32, 4, true);
    v.setUint16(34, 16, true);
    str(36, "data");
    v.setUint32(40, n * 4, true);
    const pcm = new Int16Array(buffer, 44);
    for (let i = 0; i < n; i++) {
        pcm[2 * i] = Math.max(-32768, Math.min(32767, Math.round(left[i] * 32767)));
        pcm[2 * i + 1] = Math.max(-32768, Math.min(32767, Math.round(right[i] * 32767)));
    }
    return buffer;
}

export function computePeaks(left, right, count = 800) {
    const peaks = new Float32Array(count);
    const step = Math.max(1, Math.floor(left.length / count));
    for (let p = 0; p < count; p++) {
        let max = 0;
        const end = Math.min(left.length, (p + 1) * step);
        for (let i = p * step; i < end; i++) {
            const a = Math.max(Math.abs(left[i]), Math.abs(right[i]));
            if (a > max) max = a;
        }
        peaks[p] = max;
    }
    return peaks;
}
