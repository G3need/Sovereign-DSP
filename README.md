<h1 align="center">🎛 Sovereign-DSP: Autonomous Raw-to-Master Processing Suite</h1>

<p align="center">
  <b>High-Precision Phase-Linear Audio Processing, Multiband M/S Correlation & Perceptual Loudness Engine</b><br>
  <i>Powered by the AI2Grammy Mastering Core</i>
</p>

**Quickstart guide:** A written parameter reference, three run paths and ready presets for this engine, plus a real before/after master, are in the [Sovereign-DSP Quickstart Pack](https://geneed.gumroad.com/l/rglajb).

<p align="center">
  <img src="https://img.shields.io/badge/VERSION-61.0--SOVEREIGN-gold?style=for-the-badge&logo=python" alt="Version 61.0"/>
  <img src="https://img.shields.io/badge/AUDIO_DSP-PHASE--LINEAR-blue?style=for-the-badge&logo=soundwave" alt="DSP"/>
  <img src="https://img.shields.io/badge/LOUDNESS-ITU--R_BS.1770--4-green?style=for-the-badge" alt="Compliance"/>
  <img src="https://img.shields.io/badge/LICENSE-MIT-purple?style=for-the-badge" alt="License"/>
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/G3need/Sovereign-DSP/blob/main/Sovereign_DSP_Colab_Launcher.ipynb">
    <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab" height="32"/>
  </a>
</p>

---

## 📋 Executive Overview

**Sovereign-DSP** is a state-of-the-art, high-performance Python signal processing library designed for autonomous audio mastering, high-frequency bandwidth extension, and phase-coherence restoration. Built specifically to process dense electronic, trance, and orchestral mixes, Sovereign-DSP solves digital aliasing, low-end phase smear, and inter-sample peak distortion using pure mathematical principles and industry-standard DSP algorithms.

---

## 🏗 Signal Processing Architecture

The engine uses a **Hybrid Modular DSP Pipeline (`sovereign_dsp.py`)**, enforcing strict floating-point determinism and phase alignment across every frequency band.

```mermaid
graph TD
    Raw[Raw Audio File] --> Import[Audio Loader & Floating-Point Cast]
    Import --> Phase[Multiband M/S Phase Alignment]
    Phase --> BWE[Harmonic Exciter & Bandwidth Extension]
    BWE --> Comp[Adaptive Dynamic Range & Crest Factor Control]
    Comp --> Spatial[Stereo Haas & Mid/Side Field Balancing]
    Spatial --> Tape[Asymmetric Master Tape Saturation]
    Tape --> Limiter[True Peak Limiter & Post-Master LUFS Lock]
    Limiter --> Dither[AES-17 Full-Spectrum Dither]
    Dither --> Master[Export 24-bit FLAC / OGG Master]
```

---

## 🛡 Core DSP Innovations

### 🎛 I. Multiband Mid/Side Phase Correlation
* **Mid/Side Decomposition:** Splits raw stereo audio into sum (Mid) and difference (Side) components.
* **Low-End Mono Lock:** Preserves 100% phase-coherence below 600 Hz to prevent low-end cancellation and club system punch degradation.
* **High-Frequency Spatialization:** Applies frequency-guarded Haas micro-delays to high frequencies (above 6 kHz) for maximum stereo width without comb-filtering transients.

### 🌊 II. Bandwidth Extension (BWE) & Harmonic Excitation
* **Donor-Synthesized Air Band:** Generates organic, high-frequency harmonics (14 kHz – 22 kHz) using non-linear `tanh` excitation and 4th-order Linkwitz-Riley crossover filtering.
* **Dynamic Envelope Matching:** Matches high-frequency RMS energy dynamically to natural acoustic decay profiles, eliminating digital harshness and brickwall cutoff cliffs.

### 🔊 III. Perceptual Loudness & True Peak Control
* **ITU-R BS.1770-4 Standard:** Integrated EBU R128 loudness measurement targeting commercial radio/streaming standards (-9.0 to -8.0 LUFS).
* **Inter-Sample Peak Guard:** Precision true peak ceiling enforcement (-0.50 dBTP) preventing clipping during lossy AAC/MP3/OGG transcoding on streaming platforms (Spotify, Apple Music).

### ⚡ IV. Deterministic Execution Architecture
* **Cross-Platform Reproducibility:** Enforces single-threaded BLAS/MKL execution and explicit PRNG seeds (`AI2G_SEED`) to ensure bit-identical PCM output across Linux, Windows, and macOS systems.

---

## 💻 Dependencies & Stack

* **Language:** Python 3.10+
* **DSP & Math Libraries:** `scipy`, `numpy`, `librosa`, `soundfile`
* **Loudness Standards:** `pyloudnorm` (EBU R128 / ITU-R BS.1770-4)
* **Audio Processing Engine:** Spotify `pedalboard` (High-performance C++ audio plugins)

---

## Determinism receipt (2026-11-16)

Same input, same flags, two independent runs on the pinned environment:
both FLAC masters hash to the same SHA-256

    7ba36322b828941d5361e14abfc102cd07328d5a3917f4a12a046391bcbb525b

Input test tone (180 s stereo) SHA-256

    5197024de41b83a8e645a74fc61b9b74f47367a7dabd0bd6205c2e3e8f7ed82a

X-Ray report text identical across both runs (diff empty); telemetry JSON
461 fields, 0 differences. Scope: this proof is for one machine, fixed
library versions and the same flag set; it does not claim cross-platform
byte identity. Full report: receipts/2026-11-16_bit_identical/.

---

## 🚀 Quickstart

### 1. Installation

```bash
git clone https://github.com/G3need/Sovereign-DSP.git
cd Sovereign-DSP

# Install core dependencies via requirements.txt
pip install -r requirements.txt
```

### 2. Verify Pipeline Compilation

```bash
python -m py_compile sovereign_dsp.py
```

---

<p align="center">
  <b>Architect & Lead Engineer:</b> Ahmed Geneed<br/>
  <b>Sovereign Audio Engineering Suite (2026)</b>
</p>
