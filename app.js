// ============================================
//  AUDIO STEM STUDIO — SOTA Deep Learning Core
//  Connects to HTDemucs FastAPI Backend
// ============================================

(() => {
    'use strict';

    // ========== DOM REFS ==========
    const uploadZone = document.getElementById('upload-zone');
    const fileInput = document.getElementById('file-input');
    const studio = document.getElementById('studio');
    const trackName = document.getElementById('track-name');
    const trackDetails = document.getElementById('track-details');
    const btnPlay = document.getElementById('btn-play');
    const btnStop = document.getElementById('btn-stop'); // may be null in some UIs
    const btnSkipBack = document.getElementById('btn-skip-back');
    const btnSkipFwd = document.getElementById('btn-skip-fwd');
    const seekBar = document.getElementById('seek-bar');
    const masterVolumeSlider = document.getElementById('master-volume');
    const currentTimeEl = document.getElementById('current-time');
    const totalTimeEl = document.getElementById('total-time');
    const waveformCanvas = document.getElementById('waveform-canvas');
    const spectrumCanvas = document.getElementById('spectrum-canvas');
    const playhead = document.getElementById('playhead');
    const waveformContainer = document.getElementById('waveform-container');
    const btnExport = document.getElementById('btn-export');
    const exportProgress = document.getElementById('export-progress');
    const progressFill = document.getElementById('progress-fill');
    const exportStatus = document.getElementById('export-status');
    const btnNewFile = document.getElementById('btn-new-file');
    const btnInfo = document.getElementById('btn-info');
    const modalOverlay = document.getElementById('modal-overlay');
    const modalClose = document.getElementById('modal-close');

    const wCtx = waveformCanvas.getContext('2d');
    const sCtx = spectrumCanvas.getContext('2d');

    // ========== AUDIO STATE ==========
    let audioCtx = null;
    let originalBuffer = null;
    let isPlaying = false;
    let startTime = 0;
    let pauseOffset = 0;
    let animFrameId = null;

    // Stem state (6 true ML-separated stems from HTDemucs 6s)
    const stems = {
        vocals: { muted: false, solo: false, level: 1.0 },
        drums: { muted: false, solo: false, level: 1.0 },
        bass: { muted: false, solo: false, level: 1.0 },
        guitar: { muted: false, solo: false, level: 1.0 },
        piano: { muted: false, solo: false, level: 1.0 },
        other: { muted: false, solo: false, level: 1.0 }
    };

    // Stems internal buffers (Model outputs 4 stems, we route Bass + Other into the 'Other' UI channel)
    const stemBuffers = { vocals: null, drums: null, bass: null, guitar: null, piano: null, other: null };
    const sourceNodes = { vocals: null, drums: null, bass: null, guitar: null, piano: null, other: null };

    // Gain Nodes — one per stem for independent control
    const gainNodes = { vocals: null, drums: null, bass: null, guitar: null, piano: null, other: null };
    const meterAnalysers = { vocals: null, drums: null, bass: null, guitar: null, piano: null, other: null };

    let masterGain = null;
    let masterAnalyser = null;
    let waveformData = null;

    // Master Controls State
    let playbackSpeed = 1.0;
    let playbackPitch = 0; // in semitones

    const BACKEND_URL = 'http://localhost:8000';

    // ========== UPLOAD ==========
    uploadZone.addEventListener('click', () => fileInput.click());
    fileInput.addEventListener('change', (e) => { if (e.target.files[0]) loadFile(e.target.files[0]); });

    uploadZone.addEventListener('dragover', (e) => {
        e.preventDefault(); uploadZone.classList.add('dragover');
    });
    uploadZone.addEventListener('dragleave', () => uploadZone.classList.remove('dragover'));
    uploadZone.addEventListener('drop', (e) => {
        e.preventDefault(); uploadZone.classList.remove('dragover');
        if (e.dataTransfer.files[0]) loadFile(e.dataTransfer.files[0]);
    });

    btnNewFile.addEventListener('click', () => {
        stopPlayback();
        studio.style.display = 'none';
        uploadZone.style.display = '';
        fileInput.click();
    });

    async function loadFile(file) {
        if (!file.type.startsWith('audio/') && !file.name.match(/\.(mp3|wav|ogg|flac|m4a|aac|webm)$/i)) {
            alert('Please select an audio file');
            return;
        }

        uploadZone.style.display = 'none';
        const processingScreen = document.getElementById('processing-screen');
        const aiProgressFill = document.getElementById('ai-progress-fill');
        const processingStep = document.getElementById('processing-step');
        const processingTitle = document.getElementById('processing-title');
        processingScreen.style.display = 'flex'; // Ensure flex for centering

        const waitingMessages = [
            "Analyzing musical structure...",
            "Separating rhythmic layers...",
            "Extracting the essence of each instrument...",
            "Fine-tuning vocal frequencies...",
            "Decomposing the original mix...",
            "Sculpting each audio track...",
            "Synchronizing harmonic levels...",
            "Almost ready for your studio session..."
        ];

        let msgIndex = 0;
        const msgInterval = setInterval(() => {
            if (processingScreen.style.display !== 'none') {
                msgIndex = (msgIndex + 1) % waitingMessages.length;
                processingTitle.textContent = waitingMessages[msgIndex];
            } else {
                clearInterval(msgInterval);
            }
        }, 3500);

        trackName.textContent = file.name.replace(/\.[^/.]+$/, '');

        try {
            if (!audioCtx) {
                audioCtx = new (window.AudioContext || window.webkitAudioContext)();
            }

            aiProgressFill.style.width = '10%';
            processingStep.textContent = 'Analyzing local audio waveform...';

            const arrayBuf = await file.arrayBuffer();
            originalBuffer = await audioCtx.decodeAudioData(arrayBuf.slice(0));

            const duration = originalBuffer.duration;
            const channels = originalBuffer.numberOfChannels;
            const sampleRate = originalBuffer.sampleRate;
            trackDetails.textContent = `${channels === 1 ? 'Mono' : 'Stereo'} • ${sampleRate}Hz • ${formatTime(duration)} (SOTA Deep Learning Engine)`;
            totalTimeEl.textContent = formatTime(duration);
            drawWaveform();

            aiProgressFill.style.width = '15%';
            processingStep.textContent = 'Uploading track to audio processing engine...';

            const wavBuffer = encodeWAV(originalBuffer);
            const wavBlob = new Blob([wavBuffer], { type: 'audio/wav' });

            const formData = new FormData();
            formData.append('file', wavBlob, trackName.textContent + '.wav');

            // Step 1: Upload file (returns immediately with job_id)
            const uploadRes = await fetch(`${BACKEND_URL}/upload`, {
                method: 'POST',
                body: formData
            });

            if (!uploadRes.ok) {
                let errText = await uploadRes.text();
                throw new Error("Upload Error: " + errText);
            }

            const { job_id: jobId } = await uploadRes.json();

            // Step 2: Connect to SSE for real-time progress
            aiProgressFill.style.width = '20%';
            processingStep.textContent = 'Initializing HTDemucs Fine-Tuned model...';

            const stemData = await new Promise((resolve, reject) => {
                const evtSource = new EventSource(`${BACKEND_URL}/progress/${jobId}`);

                evtSource.onmessage = (event) => {
                    try {
                        const data = JSON.parse(event.data);

                        if (data.status === 'error') {
                            evtSource.close();
                            reject(new Error(data.error || 'Processing failed'));
                            return;
                        }

                        if (data.status === 'done') {
                            evtSource.close();
                            resolve(data);
                            return;
                        }

                        // Live progress update
                        const pct = Math.max(20, Math.min(85, 20 + (data.progress * 0.65)));
                        aiProgressFill.style.width = pct + '%';
                        
                        let stepText = "Decomposing song... " + data.progress + "%";
                        if (data.eta) {
                            stepText += ` • About ${data.eta} remaining`;
                        }
                        processingStep.textContent = stepText;

                    } catch (e) {
                        console.warn('SSE parse error:', e);
                    }
                };

                evtSource.onerror = () => {
                    evtSource.close();
                    reject(new Error('Lost connection to backend'));
                };
            });

            // Step 3: Download the separated stems
            aiProgressFill.style.width = '88%';
            processingStep.textContent = 'Downloading isolated stems...';

            await Promise.all(['vocals', 'drums', 'bass', 'guitar', 'piano', 'other'].map(async (stemName) => {
                const stemRes = await fetch(`${BACKEND_URL}/download/${jobId}/${stemName}.wav`);
                if (!stemRes.ok) throw new Error(`Missing stem: ${stemName}`);
                const stemBuf = await stemRes.arrayBuffer();
                stemBuffers[stemName] = await audioCtx.decodeAudioData(stemBuf);
            }));

            aiProgressFill.style.width = '100%';
            processingStep.textContent = '✓ Done! 6 stems have been separated professionally.';
            clearInterval(msgInterval);
            processingTitle.textContent = "Processing complete";

            buildAudioGraph();
            resetStems();

            await new Promise(resolve => setTimeout(resolve, 800));

            processingScreen.style.display = 'none';
            studio.style.display = '';

        } catch (err) {
            console.error('Error in ML pipeline:', err);
            processingStep.textContent = err.message || 'Error processing file. Is the Python Backend running?';
            aiProgressFill.style.background = 'var(--danger)';
        }
    }

    // ========== WAVEFORM ==========
    function drawWaveform() {
        if (!originalBuffer) return;
        const parent = waveformCanvas.parentElement;
        const W = waveformCanvas.width = parent.clientWidth;
        const H = waveformCanvas.height = parent.clientHeight;

        const data = originalBuffer.getChannelData(0);
        waveformData = data;
        const step = Math.floor(data.length / W);

        wCtx.clearRect(0, 0, W, H);

        const grad = wCtx.createLinearGradient(0, 0, W, 0);
        grad.addColorStop(0, '#5D5096');
        grad.addColorStop(0.5, '#7c6bc4');
        grad.addColorStop(1, '#5D5096');

        wCtx.fillStyle = grad;
        wCtx.globalAlpha = 0.6;

        for (let i = 0; i < W; i++) {
            let min = 1.0, max = -1.0;
            const start = i * step;
            for (let j = 0; j < step; j++) {
                const d = data[start + j] || 0;
                if (d < min) min = d;
                if (d > max) max = d;
            }
            const top = (1 - max) * H / 2;
            const bottom = (1 - min) * H / 2;
            wCtx.fillRect(i, top, 1, bottom - top);
        }
        wCtx.globalAlpha = 1;

        wCtx.strokeStyle = 'rgba(255,255,255,0.1)';
        wCtx.lineWidth = 1;
        wCtx.beginPath();
        wCtx.moveTo(0, H / 2);
        wCtx.lineTo(W, H / 2);
        wCtx.stroke();
    }

    // ========== AUDIO GRAPH ==========
    function buildAudioGraph() {
        if (masterGain) masterGain.disconnect();
        masterGain = audioCtx.createGain();
        masterGain.gain.value = masterVolumeSlider ? masterVolumeSlider.value / 100 : 0.8;
        
        masterAnalyser = audioCtx.createAnalyser();
        masterAnalyser.fftSize = 2048;
        masterAnalyser.smoothingTimeConstant = 0.8;

        ['vocals', 'drums', 'bass', 'guitar', 'piano', 'other'].forEach(name => {
            if (gainNodes[name]) gainNodes[name].disconnect();
            gainNodes[name] = audioCtx.createGain();

            meterAnalysers[name] = audioCtx.createAnalyser();
            meterAnalysers[name].fftSize = 256; // Short FFT for quick RMS levels

            gainNodes[name].connect(meterAnalysers[name]);
            gainNodes[name].connect(masterGain);
        });

        masterGain.connect(masterAnalyser);
        masterAnalyser.connect(audioCtx.destination);
    }

    // ---- Safe helper: kill all active source nodes without triggering onended side-effects ----
    let isStopping = false;
    function killAllSources() {
        isStopping = true;
        const stemNames = ['vocals', 'drums', 'bass', 'guitar', 'piano', 'other'];
        stemNames.forEach(name => {
            if (sourceNodes[name]) {
                sourceNodes[name].onended = null; // detach BEFORE stopping
                try { sourceNodes[name].stop(); } catch (e) { }
                sourceNodes[name].disconnect();
                sourceNodes[name] = null;
            }
        });
        isStopping = false;
    }

    function connectSources() {
        ['vocals', 'drums', 'bass', 'guitar', 'piano', 'other'].forEach(name => {
            if (!stemBuffers[name]) return;
            const src = audioCtx.createBufferSource();
            src.buffer = stemBuffers[name];
            src.playbackRate.value = playbackSpeed;
            if (src.detune) src.detune.value = playbackPitch * 100;
            src.connect(gainNodes[name]);
            sourceNodes[name] = src;

            // Only attach the "track ended" handler to one stem (vocals as reference)
            if (name === 'vocals') {
                src.onended = () => {
                    // Only fire if it ended naturally (not because user paused/sought)
                    if (!isStopping && isPlaying) {
                        isPlaying = false;
                        pauseOffset = 0;
                        if (animFrameId) cancelAnimationFrame(animFrameId);
                        btnPlay.innerHTML = "<i class='bx bx-play'></i>";
                        seekBar.value = 0;
                        playhead.style.left = '0%';
                        currentTimeEl.textContent = '0:00';
                    }
                };
            }
        });
    }

    // Update gain nodes based on stem state
    function updateStemGains() {
        const anySolo = Object.values(stems).some(s => s.solo);
        for (const [name, stem] of Object.entries(stems)) {
            if (!gainNodes[name]) continue;
            let targetVolume;
            if (anySolo) {
                targetVolume = stem.solo ? stem.level : 0;
            } else {
                targetVolume = stem.muted ? 0 : stem.level;
            }
            gainNodes[name].gain.setTargetAtTime(targetVolume, audioCtx.currentTime, 0.05);
        }
    }

    // ========== PLAYBACK ==========
    function startPlayback(offset = 0) {
        if (!originalBuffer) return;
        if (audioCtx.state === 'suspended') audioCtx.resume();
        // Clamp offset to valid range
        offset = Math.max(0, Math.min(offset, originalBuffer.duration - 0.01));
        connectSources();
        ['vocals', 'drums', 'bass', 'guitar', 'piano', 'other'].forEach(name => {
            if (sourceNodes[name]) sourceNodes[name].start(0, offset);
        });
        startTime = audioCtx.currentTime - offset;
        isPlaying = true;
        btnPlay.innerHTML = "<i class='bx bx-pause'></i>";
        updateStemGains();
        updateLoop();
    }

    function stopPlayback() {
        const offset = isPlaying ? (audioCtx.currentTime - startTime) : pauseOffset;
        killAllSources();
        isPlaying = false;
        pauseOffset = 0;
        btnPlay.innerHTML = "<i class='bx bx-play'></i>";
        currentTimeEl.textContent = '0:00';
        seekBar.value = 0;
        playhead.style.left = '0%';
        if (animFrameId) cancelAnimationFrame(animFrameId);
    }

    function togglePlay() {
        if (!originalBuffer) return;
        if (isPlaying) {
            // PAUSE: capture current position, kill sources, stop animation
            pauseOffset = audioCtx.currentTime - startTime;
            if (animFrameId) cancelAnimationFrame(animFrameId);
            killAllSources();
            isPlaying = false;
            btnPlay.innerHTML = "<i class='bx bx-play'></i>";
            // Keep seekbar/playhead at paused position
            updateSeek();
        } else {
            // RESUME from paused position
            startPlayback(pauseOffset);
        }
    }

    btnPlay.addEventListener('click', togglePlay);
    if (btnStop) btnStop.addEventListener('click', stopPlayback);
    btnSkipBack.addEventListener('click', () => {
        if (!originalBuffer) return;
        const cur = isPlaying ? (audioCtx.currentTime - startTime) : pauseOffset;
        const newPos = Math.max(0, cur - 5);
        const wasPlaying = isPlaying;
        if (wasPlaying) {
            if (animFrameId) cancelAnimationFrame(animFrameId);
            killAllSources();
            isPlaying = false;
        }
        pauseOffset = newPos;
        updateSeek();
        if (wasPlaying) startPlayback(newPos);
    });

    btnSkipFwd.addEventListener('click', () => {
        if (!originalBuffer) return;
        const cur = isPlaying ? (audioCtx.currentTime - startTime) : pauseOffset;
        const newPos = Math.min(originalBuffer.duration - 0.1, cur + 5);
        const wasPlaying = isPlaying;
        if (wasPlaying) {
            if (animFrameId) cancelAnimationFrame(animFrameId);
            killAllSources();
            isPlaying = false;
        }
        pauseOffset = newPos;
        updateSeek();
        if (wasPlaying) startPlayback(newPos);
    });

    seekBar.addEventListener('input', () => {
        if (!originalBuffer) return;
        const pos = (seekBar.value / 1000) * originalBuffer.duration;
        const wasPlaying = isPlaying;
        if (wasPlaying) {
            if (animFrameId) cancelAnimationFrame(animFrameId);
            killAllSources();
            isPlaying = false;
        }
        pauseOffset = pos;
        currentTimeEl.textContent = formatTime(pos);
        playhead.style.left = (seekBar.value / 10) + '%';
        if (wasPlaying) startPlayback(pos);
    });

    if (masterVolumeSlider) {
        masterVolumeSlider.addEventListener('input', (e) => {
            if (masterGain) {
                masterGain.gain.setTargetAtTime(e.target.value / 100, audioCtx.currentTime, 0.05);
            }
        });
    }

    waveformContainer.addEventListener('click', (e) => {
        if (!originalBuffer) return;
        const rect = waveformContainer.getBoundingClientRect();
        const ratio = (e.clientX - rect.left) / rect.width;
        const pos = ratio * originalBuffer.duration;
        seekBar.value = ratio * 1000;
        const wasPlaying = isPlaying;
        if (wasPlaying) {
            if (animFrameId) cancelAnimationFrame(animFrameId);
            killAllSources();
            isPlaying = false;
        }
        pauseOffset = pos;
        currentTimeEl.textContent = formatTime(pos);
        playhead.style.left = (ratio * 100) + '%';
        if (wasPlaying) startPlayback(pos);
    });

    document.addEventListener('keydown', (e) => {
        if (e.code === 'Space' && document.activeElement.tagName !== 'INPUT') {
            e.preventDefault();
            togglePlay();
        }
    });

    // ========== UPDATE LOOP ==========
    function updateLoop() {
        if (!isPlaying) return;
        updateSeek();
        drawSpectrum();
        updateLevelMeters();
        animFrameId = requestAnimationFrame(updateLoop);
    }

    function updateSeek() {
        if (!originalBuffer) return;
        const cur = isPlaying ? audioCtx.currentTime - startTime : pauseOffset;
        const ratio = cur / originalBuffer.duration;
        seekBar.value = Math.min(1000, ratio * 1000);
        currentTimeEl.textContent = formatTime(cur);
        playhead.style.left = Math.min(100, ratio * 100) + '%';
    }

    // ========== SPECTRUM ANALYZER ==========
    function drawSpectrum() {
        if (!masterAnalyser) return;
        const parent = spectrumCanvas.parentElement;
        const W = spectrumCanvas.width = parent.clientWidth;
        const H = spectrumCanvas.height = parent.clientHeight;

        const bufLen = masterAnalyser.frequencyBinCount;
        const data = new Uint8Array(bufLen);
        masterAnalyser.getByteFrequencyData(data);

        sCtx.clearRect(0, 0, W, H);

        const barCount = 80;
        const barWidth = W / barCount - 1;

        for (let i = 0; i < barCount; i++) {
            const idx = Math.floor(Math.pow(i / barCount, 1.5) * bufLen);
            const val = data[idx] / 255;
            const barH = val * H;

            const hue = 255 + (i / barCount) * 30; // navy-purple range
            sCtx.fillStyle = `hsla(${hue}, 55%, 55%, ${0.35 + val * 0.65})`;
            sCtx.fillRect(i * (barWidth + 1), H - barH, barWidth, barH);
        }
    }

    // ========== LEVEL METERS ==========
    function updateLevelMeters() {
        ['vocals', 'drums', 'bass', 'guitar', 'piano', 'other'].forEach(name => {
            const analyser = meterAnalysers[name];
            if (!analyser) return;
            const data = new Uint8Array(analyser.fftSize);
            analyser.getByteTimeDomainData(data);

            let sum = 0;
            for (let i = 0; i < data.length; i++) {
                let val = (data[i] - 128) / 128;
                sum += val * val;
            }
            let rms = Math.sqrt(sum / data.length);

            const stem = stems[name];
            // Don't show levels if completely muted visually
            let level = (stem.muted ? 0 : Math.min(1.0, rms * 5.0));

            const fillEl = document.getElementById(`level-${name}`);
            if (fillEl) fillEl.style.width = (level * 100) + '%';
        });
    }

    // ========== STEM CONTROLS ==========
    document.querySelectorAll('.stem-slider').forEach(slider => {
        const stemName = slider.id.replace('gain-', '');
        slider.addEventListener('input', () => {
            const val = slider.value / 100;
            stems[stemName].level = val;
            document.getElementById(`val-${stemName}`).textContent = slider.value + '%';
            updateStemGains();
        });
    });

    document.querySelectorAll('.mute-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            const stemName = btn.dataset.stem;
            const stem = stems[stemName];
            stem.muted = !stem.muted;
            btn.classList.toggle('active', stem.muted);
            btn.closest('.stem-card').classList.toggle('muted', stem.muted);
            btn.innerHTML = stem.muted ? "<i class='bx bx-volume-mute'></i>" : "<i class='bx bx-volume-full'></i>";
            updateStemGains();
        });
    });

    document.querySelectorAll('.solo-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            const stemName = btn.dataset.stem;
            const stem = stems[stemName];
            stem.solo = !stem.solo;
            btn.classList.toggle('active', stem.solo);
            btn.closest('.stem-card').classList.toggle('solo', stem.solo);
            updateStemGains();
        });
    });

    function resetStems() {
        for (const name of Object.keys(stems)) {
            const stem = stems[name];
            stem.level = 1.0;
            stem.muted = false;
            stem.solo = false;
            const slider = document.getElementById(`gain-${name}`);
            if (slider) slider.value = 100;
            const valEl = document.getElementById(`val-${name}`);
            if (valEl) valEl.textContent = '100%';
            const card = document.querySelector(`.stem-card[data-stem="${name}"]`);
            if (card) { card.classList.remove('muted', 'solo'); }
        }
        document.querySelectorAll('.mute-btn').forEach(b => {
            b.classList.remove('active');
            b.innerHTML = "<i class='bx bx-volume-full'></i>";
        });
        document.querySelectorAll('.solo-btn').forEach(b => b.classList.remove('active'));
        updateStemGains();
    }


    // ========== MASTER CONTROLS ==========
    const ctrlSpeed = document.getElementById('playback-speed');
    const valSpeed = document.getElementById('speed-value');
    const ctrlPitch = document.getElementById('playback-pitch');
    const valPitch = document.getElementById('pitch-value');

    ctrlSpeed.addEventListener('input', () => {
        playbackSpeed = parseFloat(ctrlSpeed.value) / 100;
        valSpeed.textContent = playbackSpeed.toFixed(2) + '×';
        ['vocals', 'drums', 'bass', 'guitar', 'piano', 'other'].forEach(n => {
            if (sourceNodes[n]) sourceNodes[n].playbackRate.setValueAtTime(playbackSpeed, audioCtx.currentTime);
        });
    });

    ctrlPitch.addEventListener('input', () => {
        playbackPitch = parseInt(ctrlPitch.value, 10);
        valPitch.textContent = (playbackPitch > 0 ? '+' : '') + playbackPitch + ' st';
        ['vocals', 'drums', 'bass', 'guitar', 'piano', 'other'].forEach(n => {
            if (sourceNodes[n] && sourceNodes[n].detune) {
                sourceNodes[n].detune.setValueAtTime(playbackPitch * 100, audioCtx.currentTime);
            }
        });
    });

    // ========== EXPORT ==========
    btnExport.addEventListener('click', async () => {
        if (!stemBuffers.vocals) return;
        btnExport.disabled = true;
        exportProgress.style.display = '';
        progressFill.style.width = '0%';
        exportStatus.textContent = 'Initializing offline renderer...';

        try {
            const offlineCtx = new OfflineAudioContext(
                2,
                stemBuffers.vocals.length,
                stemBuffers.vocals.sampleRate
            );

            progressFill.style.width = '20%';
            exportStatus.textContent = 'Mixing deep learning stems...';

            const offMaster = offlineCtx.createGain();

            const anySolo = Object.values(stems).some(s => s.solo);

            ['vocals', 'drums', 'bass', 'guitar', 'piano', 'other'].forEach(name => {
                if (!stemBuffers[name]) return;
                const src = offlineCtx.createBufferSource();
                src.buffer = stemBuffers[name];

                const stem = stems[name];

                let effectiveGain = anySolo ? (stem.solo ? stem.level : 0) : (stem.muted ? 0 : stem.level);

                const offGain = offlineCtx.createGain();
                offGain.gain.value = effectiveGain;

                src.connect(offGain);
                offGain.connect(offMaster);
                src.start(0);
            });

            offMaster.connect(offlineCtx.destination);

            progressFill.style.width = '40%';
            exportStatus.textContent = 'Rendering audio...';

            const renderedBuffer = await offlineCtx.startRendering();

            progressFill.style.width = '70%';
            exportStatus.textContent = 'Encoding WAV...';

            const wav = encodeWAV(renderedBuffer);
            const blob = new Blob([wav], { type: 'audio/wav' });
            const url = URL.createObjectURL(blob);

            progressFill.style.width = '100%';
            exportStatus.textContent = 'Done! Downloading...';

            const a = document.createElement('a');
            a.href = url;
            a.download = (trackName.textContent || 'processed') + '_stems.wav';
            a.click();
            URL.revokeObjectURL(url);

            setTimeout(() => {
                exportProgress.style.display = 'none';
                btnExport.disabled = false;
            }, 2000);
        } catch (err) {
            console.error('Export error:', err);
            exportStatus.textContent = 'Export failed: ' + err.message;
            btnExport.disabled = false;
        }
    });

    function encodeWAV(buffer) {
        const numChannels = buffer.numberOfChannels;
        const sampleRate = buffer.sampleRate;
        const length = buffer.length;
        const bytesPerSample = 2;
        const blockAlign = numChannels * bytesPerSample;
        const byteRate = sampleRate * blockAlign;
        const dataSize = length * blockAlign;
        const headerSize = 44;
        const totalSize = headerSize + dataSize;

        const arrayBuffer = new ArrayBuffer(totalSize);
        const view = new DataView(arrayBuffer);

        writeString(view, 0, 'RIFF');
        view.setUint32(4, totalSize - 8, true);
        writeString(view, 8, 'WAVE');
        writeString(view, 12, 'fmt ');
        view.setUint32(16, 16, true);
        view.setUint16(20, 1, true);
        view.setUint16(22, numChannels, true);
        view.setUint32(24, sampleRate, true);
        view.setUint32(28, byteRate, true);
        view.setUint16(32, blockAlign, true);
        view.setUint16(34, 16, true);
        writeString(view, 36, 'data');
        view.setUint32(40, dataSize, true);

        const channels = [];
        for (let i = 0; i < numChannels; i++) {
            channels.push(buffer.getChannelData(i));
        }

        let offset = 44;
        for (let i = 0; i < length; i++) {
            for (let ch = 0; ch < numChannels; ch++) {
                let sample = channels[ch][i];
                sample = Math.max(-1, Math.min(1, sample));
                sample = sample < 0 ? sample * 0x8000 : sample * 0x7FFF;
                view.setInt16(offset, sample, true);
                offset += 2;
            }
        }

        return arrayBuffer;
    }

    function writeString(view, offset, str) {
        for (let i = 0; i < str.length; i++) {
            view.setUint8(offset + i, str.charCodeAt(i));
        }
    }

    // ========== MODAL ==========
    btnInfo.addEventListener('click', () => { modalOverlay.style.display = ''; });
    modalClose.addEventListener('click', () => { modalOverlay.style.display = 'none'; });
    modalOverlay.addEventListener('click', (e) => {
        if (e.target === modalOverlay) modalOverlay.style.display = 'none';
    });

    // ========== UTILS ==========
    function formatTime(s) {
        if (!s || isNaN(s)) return '0:00';
        const m = Math.floor(s / 60);
        const sec = Math.floor(s % 60);
        return `${m}:${sec.toString().padStart(2, '0')}`;
    }

    window.addEventListener('resize', () => {
        if (originalBuffer) drawWaveform();
    });

})();
