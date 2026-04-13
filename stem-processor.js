// ============================================
//  STEM PROCESSOR — AudioWorklet DSP Engine
//  Pass 1: Spectral stem separation
//    - Mid/Side stereo decomposition (vocals)
//    - HPSS median filtering (drums)
//    - Spectral masking (bass, instruments)
//  Pass 2: Professional enhancement
//    - Spectral cleanup (anomaly removal)
//    - Mastering EQ curve
//    - Harmonic exciter + sub-harmonic
//  Engine: Cooley-Tukey FFT/iFFT + Hann OLA
// ============================================

class StemProcessor extends AudioWorkletProcessor {

    static get parameterDescriptors() {
        return [
            { name: 'gainVocals', defaultValue: 1.0, minValue: 0, maxValue: 1.5, automationRate: 'k-rate' },
            { name: 'gainDrums', defaultValue: 1.0, minValue: 0, maxValue: 1.5, automationRate: 'k-rate' },
            { name: 'gainOther', defaultValue: 1.0, minValue: 0, maxValue: 1.5, automationRate: 'k-rate' },
            // Enhancement controls
            { name: 'cleanup', defaultValue: 0.7, minValue: 0, maxValue: 1.0, automationRate: 'k-rate' },
            { name: 'masterEQ', defaultValue: 1.0, minValue: 0, maxValue: 1.0, automationRate: 'k-rate' },
            { name: 'exciter', defaultValue: 0.5, minValue: 0, maxValue: 1.0, automationRate: 'k-rate' }
        ];
    }

    constructor(options) {
        super(options);

        this.N = 2048;          // FFT size
        this.hop = 512;         // 75% overlap
        this.halfN = this.N / 2 + 1;

        // Store the sample rate from AudioWorkletGlobalScope
        this.sr = sampleRate; // global in AudioWorkletGlobalScope

        // Input ring buffers (L and R)
        this.inL = new Float32Array(this.N);
        this.inR = new Float32Array(this.N);
        this.inPtr = 0;

        // Hop counter and total input counter
        this.hopCount = 0;
        this.totalIn = 0;

        // Output ring buffers — large enough for overlap-add
        this.outSize = this.N * 4;
        this.outL = new Float32Array(this.outSize);
        this.outR = new Float32Array(this.outSize);
        this.outWin = new Float32Array(this.outSize); // window sum for normalization
        this.outWriteBase = 0;
        this.outReadPtr = 0;

        // Precompute Hann window
        this.window = new Float32Array(this.N);
        for (let i = 0; i < this.N; i++) {
            this.window[i] = 0.5 * (1 - Math.cos(2 * Math.PI * i / this.N));
        }

        // HPSS: history of magnitude frames for median filtering
        // Increased history length for better harmonic tracking (stricter drum separation)
        this.hpssLen = 31;
        this.magHistory = [];
        for (let i = 0; i < this.hpssLen; i++) {
            this.magHistory.push(new Float32Array(this.halfN));
        }
        this.histIdx = 0;

        // Frame counter for level reporting
        this.frameCnt = 0;

        // Precompute mastering EQ curve (gains per bin)
        this.eqCurve = new Float32Array(this.halfN);
        this.computeEQCurve();

        // Messaging
        this.port.onmessage = () => { };
    }

    // ========== MASTERING EQ CURVE ==========
    computeEQCurve() {
        const fpb = this.sr / this.N;
        for (let bin = 0; bin < this.halfN; bin++) {
            const f = bin * fpb;
            let gain = 1.0;

            // High-pass: rumble removal below 25Hz
            if (f < 25) gain *= f / 25;

            // Sub-bass warmth: +1dB at 40-80Hz
            if (f >= 40 && f < 80) gain *= 1.12;

            // Low warmth: +1.5dB at 80-120Hz
            if (f >= 80 && f < 120) gain *= 1.19;

            // Mud cut: -2dB at 200-400Hz (smooth bell)
            if (f >= 200 && f < 400) {
                const center = 300, width = 100;
                const dist = Math.abs(f - center) / width;
                gain *= 1.0 - 0.21 * Math.max(0, 1 - dist * dist);
            }

            // Low-mid clarity: slight cut at 500-800Hz, -0.5dB
            if (f >= 500 && f < 800) gain *= 0.944;

            // Presence: +2dB at 2-4kHz
            if (f >= 2000 && f < 4000) {
                const center = 3000, width = 1000;
                const dist = Math.abs(f - center) / width;
                gain *= 1.0 + 0.26 * Math.max(0, 1 - dist * dist);
            }

            // Clarity: +1dB at 5-7kHz
            if (f >= 5000 && f < 7000) gain *= 1.12;

            // Air: +1.5dB at 8-12kHz
            if (f >= 8000 && f < 12000) {
                const center = 10000, width = 2000;
                const dist = Math.abs(f - center) / width;
                gain *= 1.0 + 0.19 * Math.max(0, 1 - dist * dist);
            }

            // Brilliance roll-off: gentle above 16kHz
            if (f >= 16000) {
                gain *= Math.max(0.3, 1.0 - (f - 16000) / 6000);
            }

            this.eqCurve[bin] = gain;
        }
    }

    // ========== COOLEY-TUKEY RADIX-2 FFT ==========
    fft(real, imag, inverse) {
        const n = real.length;
        if (n <= 1) return;

        // Bit-reversal permutation
        let j = 0;
        for (let i = 0; i < n; i++) {
            if (i < j) {
                let tmp = real[i]; real[i] = real[j]; real[j] = tmp;
                tmp = imag[i]; imag[i] = imag[j]; imag[j] = tmp;
            }
            let m = n >> 1;
            while (m >= 1 && j >= m) { j -= m; m >>= 1; }
            j += m;
        }

        // Butterfly stages
        const dir = inverse ? -1 : 1;
        for (let size = 2; size <= n; size *= 2) {
            const half = size >> 1;
            const angle = dir * 2 * Math.PI / size;
            const wRe = Math.cos(angle);
            const wIm = Math.sin(angle);

            for (let i = 0; i < n; i += size) {
                let cRe = 1, cIm = 0;
                for (let k = 0; k < half; k++) {
                    const e = i + k;
                    const o = i + k + half;
                    const tRe = cRe * real[o] - cIm * imag[o];
                    const tIm = cRe * imag[o] + cIm * real[o];
                    real[o] = real[e] - tRe;
                    imag[o] = imag[e] - tIm;
                    real[e] += tRe;
                    imag[e] += tIm;
                    const nRe = cRe * wRe - cIm * wIm;
                    cIm = cRe * wIm + cIm * wRe;
                    cRe = nRe;
                }
            }
        }

        if (inverse) {
            for (let i = 0; i < n; i++) { real[i] /= n; imag[i] /= n; }
        }
    }

    // ========== MEDIAN (for small arrays) ==========
    median(arr, len) {
        // Simple insertion sort + median for small len
        const tmp = new Float32Array(len);
        for (let i = 0; i < len; i++) tmp[i] = arr[i];
        // Sort
        for (let i = 1; i < len; i++) {
            const v = tmp[i]; let j = i - 1;
            while (j >= 0 && tmp[j] > v) { tmp[j + 1] = tmp[j]; j--; }
            tmp[j + 1] = v;
        }
        return tmp[len >> 1];
    }

    // ========== PASS 2: SPECTRAL CLEANUP ==========
    cleanSpectralPeaks(real, imag, halfN, N, intensity) {
        if (intensity < 0.01) return;
        const localK = 9; // ±9 bins = ~80Hz window
        const threshold = 2.5 + (1.0 - intensity) * 2.0; // higher intensity = lower threshold
        const buf = new Float32Array(localK * 2 + 1);

        // Compute magnitude
        const mag = new Float32Array(halfN);
        for (let i = 0; i < halfN; i++) {
            mag[i] = Math.sqrt(real[i] * real[i] + imag[i] * imag[i]);
        }

        for (let bin = 1; bin < halfN - 1; bin++) {
            // Compute local median
            let cnt = 0;
            for (let k = -localK; k <= localK; k++) {
                const idx = bin + k;
                if (idx >= 0 && idx < halfN) buf[cnt++] = mag[idx];
            }
            const localMed = this.median(buf, cnt);

            // If this bin is anomalously loud, attenuate it
            if (mag[bin] > localMed * threshold && localMed > 1e-8) {
                // Soft blend: reduce toward local median
                const ratio = localMed * threshold / (mag[bin] + 1e-10);
                const attenuation = 1.0 - intensity * (1.0 - ratio);
                real[bin] *= attenuation;
                imag[bin] *= attenuation;
                // Mirror
                if (bin > 0 && bin < halfN - 1) {
                    real[N - bin] *= attenuation;
                    imag[N - bin] *= attenuation;
                }
            }
        }
    }

    // ========== PASS 2: MASTERING EQ ==========
    applyMasteringEQ(real, imag, halfN, N, intensity) {
        if (intensity < 0.01) return;
        for (let bin = 0; bin < halfN; bin++) {
            // Blend between flat (1.0) and shaped EQ based on intensity
            const eqGain = 1.0 + (this.eqCurve[bin] - 1.0) * intensity;
            real[bin] *= eqGain;
            imag[bin] *= eqGain;
            if (bin > 0 && bin < halfN - 1) {
                real[N - bin] *= eqGain;
                imag[N - bin] *= eqGain;
            }
        }
    }

    // ========== PASS 2: HARMONIC EXCITER ==========
    harmonicEnhance(real, imag, halfN, N, intensity) {
        if (intensity < 0.01) return;
        const fpb = this.sr / N;
        const peakThreshold = 0.001; // minimum magnitude to consider as a "note"

        // Compute magnitude
        const mag = new Float32Array(halfN);
        for (let i = 0; i < halfN; i++) {
            mag[i] = Math.sqrt(real[i] * real[i] + imag[i] * imag[i]);
        }

        // Find spectral peaks (local maxima above threshold)
        const peaks = [];
        for (let bin = 2; bin < halfN - 2; bin++) {
            if (mag[bin] > mag[bin - 1] && mag[bin] > mag[bin + 1] &&
                mag[bin] > mag[bin - 2] && mag[bin] > mag[bin + 2] &&
                mag[bin] > peakThreshold) {
                peaks.push({ bin, mag: mag[bin], freq: bin * fpb });
            }
        }

        // Sort by magnitude, keep top 30 peaks
        peaks.sort((a, b) => b.mag - a.mag);
        const topPeaks = peaks.slice(0, 30);

        // For each peak, add harmonics at 2x, 3x, 4x
        const harmonicLevels = [0.065, 0.035, 0.018]; // ~-24dB, ~-29dB, ~-35dB
        for (const peak of topPeaks) {
            const phase = Math.atan2(imag[peak.bin], real[peak.bin]);

            for (let h = 0; h < harmonicLevels.length; h++) {
                const harmBin = Math.round(peak.bin * (h + 2));
                if (harmBin >= halfN) continue;

                // Only add if the harmonic is weaker than expected
                const expectedLevel = peak.mag * harmonicLevels[h] * intensity;
                if (mag[harmBin] < expectedLevel * 2) {
                    const addLevel = expectedLevel;
                    const harmPhase = phase * (h + 2); // phase-locked
                    real[harmBin] += addLevel * Math.cos(harmPhase);
                    imag[harmBin] += addLevel * Math.sin(harmPhase);
                    if (harmBin > 0 && harmBin < halfN - 1) {
                        real[N - harmBin] = real[harmBin];
                        imag[N - harmBin] = -imag[harmBin];
                    }
                }
            }

            // Sub-harmonic generator: for bass peaks (40-200Hz), add sub-octave
            if (peak.freq >= 40 && peak.freq <= 200) {
                const subBin = Math.round(peak.bin * 0.5);
                if (subBin >= 1 && subBin < halfN) {
                    const subLevel = peak.mag * 0.12 * intensity; // ~-18dB
                    if (mag[subBin] < subLevel * 2) {
                        const subPhase = phase * 0.5;
                        real[subBin] += subLevel * Math.cos(subPhase);
                        imag[subBin] += subLevel * Math.sin(subPhase);
                        if (subBin > 0 && subBin < halfN - 1) {
                            real[N - subBin] = real[subBin];
                            imag[N - subBin] = -imag[subBin];
                        }
                    }
                }
            }
        }

        // Spectral gap fill: interpolate between strong bins
        for (let bin = 2; bin < halfN - 2; bin++) {
            const avg = (mag[bin - 1] + mag[bin + 1]) * 0.5;
            if (mag[bin] < avg * 0.3 && avg > peakThreshold * 0.5) {
                // Fill gap subtly
                const fillLevel = avg * 0.15 * intensity;
                const fillPhase = (Math.atan2(imag[bin - 1], real[bin - 1]) +
                    Math.atan2(imag[bin + 1], real[bin + 1])) * 0.5;
                real[bin] += fillLevel * Math.cos(fillPhase);
                imag[bin] += fillLevel * Math.sin(fillPhase);
                if (bin > 0 && bin < halfN - 1) {
                    real[N - bin] = real[bin];
                    imag[N - bin] = -imag[bin];
                }
            }
        }
    }

    // ========== PROCESS ONE FFT FRAME ==========
    processFrame(frameL, frameR, gV, gD, gO, cleanup, masterEQ, exciter) {
        const N = this.N;
        const halfN = this.halfN;
        const hasStereo = (frameR !== null);
        const freqPerBin = this.sr / N;

        // -- Build Mid and Side signals --
        const midSig = new Float32Array(N);
        const sideSig = new Float32Array(N);

        if (hasStereo) {
            for (let i = 0; i < N; i++) {
                const wL = frameL[i] * this.window[i];
                const wR = frameR[i] * this.window[i];
                midSig[i] = (wL + wR) * 0.5;
                sideSig[i] = (wL - wR) * 0.5;
            }
        } else {
            for (let i = 0; i < N; i++) {
                midSig[i] = frameL[i] * this.window[i];
            }
        }

        // -- FFT of Mid --
        const mR = new Float32Array(N); mR.set(midSig);
        const mI = new Float32Array(N);
        this.fft(mR, mI, false);

        // -- FFT of Side --
        const sR = new Float32Array(N);
        const sI = new Float32Array(N);

        // ADRess-style Azimuth array (Pan index)
        const azimRng = new Float32Array(halfN);

        if (hasStereo) {
            sR.set(sideSig);
            this.fft(sR, sI, false);

            // Compute panning index (0.0 = mono center, 1.0 = hard panned)
            for (let i = 0; i < halfN; i++) {
                const mM = Math.sqrt(mR[i] * mR[i] + mI[i] * mI[i]) + 1e-10;
                const sM = Math.sqrt(sR[i] * sR[i] + sI[i] * sI[i]);
                // Normalized side energy relative to total (mid + side)
                azimRng[i] = sM / (mM + sM);
            }
        }

        // -- Magnitude of Mid --
        const mag = new Float32Array(halfN);
        for (let i = 0; i < halfN; i++) {
            mag[i] = Math.sqrt(mR[i] * mR[i] + mI[i] * mI[i]);
        }

        // -- Store in HPSS history --
        this.magHistory[this.histIdx].set(mag);
        this.histIdx = (this.histIdx + 1) % this.hpssLen;

        // -- HPSS: Iterative Multi-Resolution approximation --
        // Pass 1: Standard median filtering
        const harmMag1 = new Float32Array(halfN);
        const percMag1 = new Float32Array(halfN);
        const freqK = 17;
        const halfFK = freqK >> 1;
        const timeBuf = new Float32Array(this.hpssLen);
        const freqBuf = new Float32Array(freqK);

        for (let bin = 0; bin < halfN; bin++) {
            // Horizontal median (time axis → harmonic)
            for (let t = 0; t < this.hpssLen; t++) {
                timeBuf[t] = this.magHistory[t][bin];
            }
            harmMag1[bin] = this.median(timeBuf, this.hpssLen);

            // Vertical median (freq axis → percussive)
            let cnt = 0;
            for (let f = -halfFK; f <= halfFK; f++) {
                const idx = bin + f;
                if (idx >= 0 && idx < halfN) freqBuf[cnt++] = mag[idx];
            }
            percMag1[bin] = this.median(freqBuf, cnt);
        }

        // Pass 2: Iterative refinement (Enhance harmonic stability, suppress percussive bleed)
        const harmMag = new Float32Array(halfN);
        const percMag = new Float32Array(halfN);

        for (let bin = 0; bin < halfN; bin++) {
            // If harmonic energy is strong, boost it relative to percussion
            if (harmMag1[bin] > percMag1[bin] * 1.5) {
                harmMag[bin] = harmMag1[bin] * 1.2;
                percMag[bin] = percMag1[bin] * 0.5;
            }
            // If percussive energy is strong, suppress harmonics
            else if (percMag1[bin] > harmMag1[bin] * 1.5) {
                percMag[bin] = percMag1[bin] * 1.2;
                harmMag[bin] = harmMag1[bin] * 0.5;
            }
            // Otherwise, keep original estimates
            else {
                harmMag[bin] = harmMag1[bin];
                percMag[bin] = percMag1[bin];
            }
        }

        // -- Build Perceptual Wiener-like Masks (3 Archetypes) --
        const eps = 1e-10;
        const vMask = new Float32Array(halfN);
        const dMask = new Float32Array(halfN);
        const oMask = new Float32Array(halfN);

        for (let bin = 0; bin < halfN; bin++) {
            const freq = bin * freqPerBin;
            const h = harmMag[bin];
            const p = percMag[bin];
            const hh = h * h, pp = p * p;
            const harmRatio = hh / (hh + pp + eps);
            const percRatio = pp / (hh + pp + eps);

            // BASS: sub-250Hz spectral region
            let bW = 0;
            if (freq < 180) bW = 1.0;
            else if (freq < 300) bW = 1.0 - (freq - 180) / 120;

            // DRUMS: percussive content across key drum frequency bands
            // Tighter boundaries to avoid bleeding vocals into drums
            let dFW = 0;
            if (freq >= 20 && freq < 100) dFW = 0.95; // Kick core
            else if (freq >= 100 && freq < 300) dFW = 0.8; // Snare body
            else if (freq >= 300 && freq < 2000) dFW = 0.15; // Cut out vocal fundamental range
            else if (freq >= 2000 && freq < 12000) dFW = 0.9; // Cymbals, hi-hats, snare snap
            else dFW = 0.05;
            let dW = percRatio * dFW * 1.5; // Boost drumming confidence

            // VOCALS: harmonic content in speech/singing range, center-panned
            // Stricter filtering to isolate human voice specifically
            let vFW = 0;
            if (freq >= 120 && freq < 300) vFW = 0.4; // Fundamental male
            else if (freq >= 300 && freq < 1000) vFW = 0.95; // Core vowel range
            else if (freq >= 1000 && freq < 4000) vFW = 1.0; // Consonants and presence
            else if (freq >= 4000 && freq < 10000) vFW = 0.6; // Air and breath
            else vFW = 0.05;

            // Apply ADRess pan penalty: if heavily panned (high azimRng), it's probably NOT main vocals
            let panPenalty = 1.0;
            if (hasStereo) {
                // If azim > 0.3 (significant side content), penalize heavily
                const az = azimRng[bin];
                if (az > 0.3) panPenalty = 0.1;
                else if (az > 0.1) panPenalty = 1.0 - ((az - 0.1) / 0.2) * 0.9;
            }

            let vW = harmRatio * vFW * panPenalty;
            if (freq < 120) vW *= 0.05; // Hard cut low frequencies from vocals

            // Normalize into 3 archetypes
            const tot = dW + vW + eps;
            let dN = dW / tot, vN = vW / tot;
            // The "Other" (Backing & Melody) is simply whatever is not strongly Vocals or Drums
            let oN = Math.max(0, 1.0 - dN - vN);

            // Soft power for smoother masks but with increased contrast (3.0 instead of 2.0)
            const pw = 3.0;
            dN = Math.pow(dN, 1 / pw);
            vN = Math.pow(vN, 1 / pw);
            oN = Math.pow(oN, 1 / pw);

            const tot2 = dN + vN + oN + eps;
            dMask[bin] = dN / tot2;
            vMask[bin] = vN / tot2;
            oMask[bin] = oN / tot2;
        }

        // -- Apply masks to Mid spectrum with stem gains and Phase Locking --
        const outMidR = new Float32Array(N);
        const outMidI = new Float32Array(N);

        for (let bin = 0; bin < halfN; bin++) {
            // Unify into Vocals (vMask), Beats (dMask), Backing (oMask)
            const g = vMask[bin] * gV + dMask[bin] * gD + oMask[bin] * gO;

            // Phase Locking: The original phase is perfectly preserved here because 
            // we are multiplying the complex numbers (mR, mI) by a real scalar (g).
            outMidR[bin] = mR[bin] * g;
            outMidI[bin] = mI[bin] * g;

            if (bin > 0 && bin < halfN - 1) {
                outMidR[N - bin] = outMidR[bin];
                outMidI[N - bin] = -outMidI[bin];
            }
        }

        // -- Apply masks to Side spectrum with Phase Locking --
        const outSideR = new Float32Array(N);
        const outSideI = new Float32Array(N);

        if (hasStereo) {
            for (let bin = 0; bin < halfN; bin++) {
                // Vocals get heavily attenuated in the side channel (ADRess principle)
                const svW = vMask[bin] * 0.05;
                const sdW = dMask[bin] * 0.7; // Drums often have wide cymbals/toms
                const soW = oMask[bin] * 1.0; // Instruments live in the sides
                const sNorm = svW + sdW + soW + eps;
                const g = (svW * gV + sdW * gD + soW * gO) / sNorm;

                // Phase Locking: Preserve original Side signal phase
                outSideR[bin] = sR[bin] * g;
                outSideI[bin] = sI[bin] * g;

                if (bin > 0 && bin < halfN - 1) {
                    outSideR[N - bin] = outSideR[bin];
                    outSideI[N - bin] = -outSideI[bin];
                }
            }
        }

        // ========== PASS 2: ENHANCEMENT PIPELINE ==========
        // Stage 1: Remove spectral anomalies (weird peaks, harsh resonances)
        this.cleanSpectralPeaks(outMidR, outMidI, halfN, N, cleanup);
        if (hasStereo) this.cleanSpectralPeaks(outSideR, outSideI, halfN, N, cleanup);

        // Stage 2: Apply professional mastering EQ curve
        this.applyMasteringEQ(outMidR, outMidI, halfN, N, masterEQ);
        if (hasStereo) this.applyMasteringEQ(outSideR, outSideI, halfN, N, masterEQ);

        // Stage 3: Harmonic exciter + sub-harmonic generator
        this.harmonicEnhance(outMidR, outMidI, halfN, N, exciter);
        if (hasStereo) this.harmonicEnhance(outSideR, outSideI, halfN, N, exciter * 0.5);

        // -- iFFT --
        this.fft(outMidR, outMidI, true);
        if (hasStereo) this.fft(outSideR, outSideI, true);

        // -- Reconstruct L/R from Mid/Side --
        const oL = new Float32Array(N);
        const oR = new Float32Array(N);
        if (hasStereo) {
            for (let i = 0; i < N; i++) {
                oL[i] = outMidR[i] + outSideR[i];
                oR[i] = outMidR[i] - outSideR[i];
            }
        } else {
            oL.set(outMidR);
            oR.set(outMidR);
        }

        // -- Report levels periodically --
        this.frameCnt++;
        if (this.frameCnt % 4 === 0) {
            let eV = 0, eD = 0, eO = 0;
            for (let i = 0; i < halfN; i++) {
                eV += mag[i] * vMask[i];
                eD += mag[i] * dMask[i];
                eO += mag[i] * oMask[i];
            }
            const s = halfN * 0.5;
            this.port.postMessage({
                type: 'levels',
                levels: {
                    vocals: Math.min(1, eV * gV / s),
                    drums: Math.min(1, eD * gD / s),
                    other: Math.min(1, eO * gO / s)
                }
            });
        }

        return { oL, oR };
    }

    // ========== MAIN PROCESS ==========
    process(inputs, outputs, parameters) {
        const input = inputs[0];
        const output = outputs[0];
        if (!input || !input[0] || input[0].length === 0) return true;

        const inL = input[0];
        const inR = input.length > 1 ? input[1] : null;
        const outL = output[0];
        const outR = output.length > 1 ? output[1] : outL;
        const blockSize = inL.length;

        const gV = parameters.gainVocals[0];
        const gD = parameters.gainDrums[0];
        const gO = parameters.gainOther[0];
        const cleanup = parameters.cleanup[0];
        const masterEQ = parameters.masterEQ[0];
        const exciter = parameters.exciter[0];

        for (let i = 0; i < blockSize; i++) {
            // Write input to ring buffer
            this.inL[this.inPtr] = inL[i];
            this.inR[this.inPtr] = inR ? inR[i] : inL[i];
            this.inPtr = (this.inPtr + 1) % this.N;
            this.hopCount++;
            this.totalIn++;

            // Process FFT frame when we have a hop's worth of new samples
            // AND enough total input to fill the window
            if (this.hopCount >= this.hop && this.totalIn >= this.N) {
                this.hopCount = 0;

                // Extract the last N samples from the ring buffer
                const fL = new Float32Array(this.N);
                const fR = new Float32Array(this.N);
                for (let j = 0; j < this.N; j++) {
                    const idx = (this.inPtr + j) % this.N;
                    fL[j] = this.inL[idx];
                    fR[j] = this.inR[idx];
                }

                // Process
                const result = this.processFrame(fL, inR ? fR : null, gV, gD, gO, cleanup, masterEQ, exciter);

                // Overlap-add to output buffer
                const wp = this.outWriteBase;
                for (let j = 0; j < this.N; j++) {
                    const pos = (wp + j) % this.outSize;
                    this.outL[pos] += result.oL[j];
                    this.outR[pos] += result.oR[j];
                    this.outWin[pos] += this.window[j];
                }
                this.outWriteBase = (wp + this.hop) % this.outSize;
            }

            // Output: delayed by N samples (latency = fftSize)
            if (this.totalIn > this.N) {
                const rp = this.outReadPtr;
                const ws = this.outWin[rp];
                if (ws > 0.01) {
                    outL[i] = this.outL[rp] / ws;
                    outR[i] = this.outR[rp] / ws;
                } else {
                    outL[i] = 0;
                    outR[i] = 0;
                }
                // Clear consumed position
                this.outL[rp] = 0;
                this.outR[rp] = 0;
                this.outWin[rp] = 0;
                this.outReadPtr = (rp + 1) % this.outSize;
            } else {
                outL[i] = 0;
                outR[i] = 0;
            }
        }

        return true;
    }
}

registerProcessor('stem-processor', StemProcessor);
