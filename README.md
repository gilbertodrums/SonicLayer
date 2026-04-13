# SonicLayers

**SonicLayers** is an AI-powered audio studio that deconstructs any track into 6 precise stems (Vocals, Drums, Bass, Guitar, Piano, and more). Built with FastAPI and Meta’s HTDemucs, it offers real-time mixing, pitch-shifting, and high-fidelity exports through a premium web experience. Perfect for producers, DJs, and music analysts.

## Features
- **6-Stem Separation:** Isolate vocals, drums, bass, guitar, piano, and other elements.
- **SOTA Engine:** Powered by Meta's HTDemucs 6-source model.
- **Interactive Mixer:** Adjust volume, mute, or solo tracks in real-time.
- **Pitch & Speed Control:** Modify playback speed and pitch without quality loss.
- **Visualizers:** Real-time waveform and spectrum analysis.
- **Export:** Save your custom mix as a high-quality WAV file.

## Tech Stack
- **Frontend:** HTML5, CSS3, JavaScript (Vanilla)
- **Backend:** Python, FastAPI, Uvicorn
- **AI Engine:** Demucs (HTDemucs 6s)

## Getting Started
1. Clone the repository.
2. Install dependencies: `pip install fastapi uvicorn demucs`.
3. Run the server: `python server.py`.
4. Open your browser at `http://localhost:8000`.
