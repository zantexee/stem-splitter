// Streams 16-bit stereo PCM into a WAV Blob, and collects waveform peaks along the way.
// Each finished piece goes straight into a Blob, so a whole track never sits in the JS heap.

export class WavWriter {
    constructor(totalSamples, sampleRate, peakCount = 800) {
        this.parts = [wavHeader(totalSamples, sampleRate)];
        this.peaks = new Float32Array(peakCount);
        this.step = Math.max(1, Math.floor(totalSamples / peakCount));
    }

    // Pieces must arrive in order; `start` is the position of the first sample in the track.
    write(start, left, right) {
        const n = left.length;
        const pcm = new Int16Array(2 * n);
        for (let i = 0; i < n; i++) {
            const l = left[i];
            const r = right[i];
            pcm[2 * i] = Math.max(-32768, Math.min(32767, Math.round(l * 32767)));
            pcm[2 * i + 1] = Math.max(-32768, Math.min(32767, Math.round(r * 32767)));
            const p = Math.floor((start + i) / this.step);
            const a = Math.max(Math.abs(l), Math.abs(r));
            if (p < this.peaks.length && a > this.peaks[p]) this.peaks[p] = a;
        }
        this.parts.push(new Blob([pcm]));
    }

    finish() {
        return new Blob(this.parts, { type: "audio/wav" });
    }
}

function wavHeader(n, sampleRate) {
    const buffer = new ArrayBuffer(44);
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
    return buffer;
}
