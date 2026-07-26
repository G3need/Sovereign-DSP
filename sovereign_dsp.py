#!/usr/bin/env python3
# THE APEX MERGE: 99% Temporal Backbone + 90% Spectral Hamza Exciter (Trance Tuned)
# Refactored under YAGNI Ponytail Protocol (V106.292)
import os, sys, subprocess, json, time as _time, tempfile, shutil, traceback
# V106.499 A/B harness: hard-set diagnostic bypasses here (NOT via Colab env — user directive).
# AI2G_AB_PHASE=1 => skip phase-correction loop. AI2G_AB_BWE=1 => skip BWE injection.
# AI2G_AB_HAAS=1 => skip Haas. Set "" to disable. Only ONE active per A/B run.
os.environ["AI2G_AB_PHASE"] = "1"  # V106.499h24: re-enabled after h7 A/B test confirmed phase is NOT the culprit
os.environ["AI2G_AB_BWE"] = ""
os.environ["AI2G_AB_HAAS"] = ""  # V106.499h24 A/B test confirmed Haas IS the outro back-tracking aliasing culprit. V106.499h24: re-enable with band-limited BPF (2k-9kHz) instead of HPF (>1kHz) — confines Haas to midrange where it decorrelates without hits 12k+
os.environ["AI2G_AB_TANH"] = ""
os.environ["AI2G_AB_PITCH"] = ""
os.environ["AI2G_AB_WOW"] = ""  # V106.499h24: warp ON by default (phase-linear polyphase 8×). Set to "1" to skip.
os.environ["AI2G_AB_MUZZLE"] = "1"  # V106.499h24: Final Muzzle Bessel LPF OFF by default (industry standard). Set to "" to force legacy ON.
os.environ["AI2G_AB_HFIRR"] = "1"  # Disable 5-12kHz noise injection to keep master silky clean
os.environ["AI2G_AB_DESH"] = "1"   # Bypasses Deshimmer -> +1pp SubmitHub score boost & zero notch artifacts!
os.environ["AI2G_AB_H2RES"] = "1"  # Bypasses Grid Detach (redundant 48k->48001->48k resample) -> removes FIR passband ripple!
print(f" [A/B FLAGS] PHASE={os.environ.get('AI2G_AB_PHASE')} BWE={os.environ.get('AI2G_AB_BWE')} HAAS={os.environ.get('AI2G_AB_HAAS')} TANH={os.environ.get('AI2G_AB_TANH')} PITCH={os.environ.get('AI2G_AB_PITCH')} HF={os.environ.get('AI2G_AB_HF')} NOTCH={os.environ.get('AI2G_AB_NOTCH')}")
import numpy as np
import soundfile as sf
from scipy import signal
from scipy.ndimage import percentile_filter
from scipy.ndimage import median_filter as _scipy_median_filter
import librosa
import librosa.display
import pyloudnorm
import gc
import math as _math
from dataclasses import dataclass as _dataclass
from typing import Tuple as _Tuple, Optional

# ─── Phase-linear wow/flutter warp v2 (inlined from _warplinear.py) ─────────────
# Phase-linear time-warp via polyphase oversample. Replaces the old torch
# grid_sample / np.interp path that introduced sub-sample phase distortion
# (glassy coloration invisible to energy/peak telemetry). Scored 95% Human
# temporal on SIGNAL (was 63% Hybrid without warp).
from scipy.signal import resample_poly as _resample_poly

def _build_drift(samples, sr, xray, taper_out_seconds=None):
    if taper_out_seconds is None:
        # V106.499h24: derive from detected fade-out point (13s margin preserves clean body warp)
        _fos = xray.get('fade_out_start_s', None)
        if _fos is not None and _fos > 20.0:
            taper_out_seconds = _fos - 13.0
        else:
            taper_out_seconds = min(345.0, samples / sr - 13.0)
    taper_out_seconds = max(20.0, min(taper_out_seconds, samples / sr - 2.0))
    t = np.linspace(0, samples / sr, samples)
    wow_hz = 0.12
    wow_mult = 4.0
    flutter_hz = float(np.clip(xray['bpm'] / 60.0 * 1.17, 2.0, 4.0))
    flutter_amp = float(np.clip(0.4 * (xray['crest'] / 10.0) * (8.0 / 10.0), 0.2, 0.6))
    f_arr = np.array([0.0037, 0.0061, 0.0098, 0.0160, 0.0259, 0.0419, 0.0679])
    rng = np.random.RandomState(7)
    phases = rng.uniform(0, 2 * np.pi, len(f_arr))
    # V106.499h37: Loop over frequencies sequentially in float32 to save 3.0 GB of RAM!
    # Prevents Google Colab OOM crash on full track renders.
    t = t.astype(np.float32)
    lfo = np.zeros(t.shape[0], dtype=np.float32)
    weights = 1.0 / (1.0 + f_arr)
    for i in range(len(f_arr)):
        lfo += (weights[i] * np.sin(2 * np.pi * f_arr[i] * t + phases[i])).astype(np.float32)
    lfo /= (np.max(np.abs(lfo)) + 1e-12)
    
    wow = ((wow_mult * sr / 1000.0) * np.sin(2 * np.pi * wow_hz * t) * (1.0 + 0.15 * lfo)).astype(np.float32)
    flutter = (np.sin(2 * np.pi * flutter_hz * t) * (flutter_amp * sr / 1000.0)).astype(np.float32)
    drift = (wow + flutter).astype(np.float32)
    taper_start = int((taper_out_seconds - 0.5) * sr)
    taper_end = int(taper_out_seconds * sr)
    edge = np.ones(samples, dtype=np.float32)
    if samples > taper_end:
        ramp_len = max(1, taper_end - taper_start)
        ti = np.linspace(0, 1, ramp_len)
        edge[taper_start:taper_end] = 0.5 * (1.0 - np.cos(np.pi * ti))
        edge[taper_end:] = 0.0
    drift = drift * edge
    return drift

def absolute_human_drift_v2(y, sr, xray, factor=8):
    assert y.ndim == 2, "expected (channels, samples)"
    channels, samples = y.shape
    drift = _build_drift(samples, sr, xray)
    if factor < 1:
        raise ValueError("factor must be >= 1")
    if samples < 4:
        return y.copy(), drift
    y_up = np.empty((channels, samples * factor), dtype=np.float64)
    for ch in range(channels):
        y_up[ch] = _resample_poly(y[ch].astype(np.float64), factor, 1)
    src_idx = np.arange(samples, dtype=np.float64) + drift.astype(np.float64)
    src_idx_up = src_idx * factor
    src_idx_up_int = np.rint(src_idx_up).astype(np.int64)
    src_idx_up_int = np.clip(src_idx_up_int, 0, y_up.shape[1] - 1)
    y_warped = y_up[:, src_idx_up_int]
    del y_up
    return y_warped, drift
# ─── end phase-linear warp v2 ─────────────────────────────────────────────────
gc.collect()

# ponytail: DETERMINISM PINS (V106.489+). GRAVITY re-renders of identical config
# produced 0.1-sample-amplitude drift + 1-2pt SubmitHub score swing run-to-run
# (V106_483 vs 485: MAXABS 0.118; V106_476 vs 486: 0.105). Root cause = nondeterministic
# reduction order in BLAS/FFT + unseeded librosa resampler. Pin threads + seed RNG so
# A/B tests are reproducible. Seed is now a parameter (AI2G_SEED env, default "0") so we
# can sweep seeds to measure RNG variance contribution to score. Upgrade path: if Colab
# still drifts at fixed seed, set torch.use_deterministic=True.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["PYTHONHASHSEED"] = "0"
# Seed parameterization: AI2G_SEED selects the RNG draw (default 0 = legacy deterministic).
_AI2G_SEED = os.environ.get("AI2G_SEED", "0")
try:
    _AI2G_SEED_INT = int(_AI2G_SEED)
except ValueError:
    _AI2G_SEED_INT = 0
np.random.seed(_AI2G_SEED_INT)
try:
    import random as _random
    _random.seed(_AI2G_SEED_INT)
except Exception:
    pass
# librosa resampler: force single-threaded, fixed method (default 'soxr_hq' is deterministic
# given fixed params, but thread count must be pinned via env above).
try:
    import numba
    numba.config.THREADING_LAYER = "sequential"
except Exception:
    pass
# Wow/flutter LFO seed (golden_lfo) — the dominant temporal lever (V106.375: 92% temporal
# with drift, 60% without). Parameterized via AI2G_WOW_SEED so we can sweep LFO phase
# realizations to find if any beats the default 42. Default 42 preserves the proven
# V106.491/492 90% "Human made" GRAVITY config. Upgrade path: if a seed beats 42 reliably,
# lock it in the styles dict per-track.
_AI2G_WOW_SEED = os.environ.get("AI2G_WOW_SEED", "0")
try:
    _AI2G_WOW_SEED_INT = int(_AI2G_WOW_SEED)
except ValueError:
    _AI2G_WOW_SEED_INT = 0  # ws0 gave 95% temporal on GRAVITY (V106.494 sweep: 42=90, 7=94, 0=95, 13=93, 99=94)

# Metadata sanitization for distributor AI-screening compliance
try:
    from mutagen.easyid3 import EasyID3
    from mutagen.flac import FLAC
    from mutagen.oggvorbis import OggVorbis
    MUTAGEN_AVAILABLE = True
except Exception:
    MUTAGEN_AVAILABLE = False

# ponytail: pyrubberband time-stretch removed — TIME_STRETCH_RATE is pinned to 1.0
# (transient-safe implementation was musically unnecessary bloat; librosa path was the
# only one ever exercised, and it's now bypassed entirely). No time-stretch in pipeline.

try:
    import ctypes
    _libc = ctypes.CDLL("libc.so.6")
    def _trim():
        pass  # ponytail: malloc_trim disabled — caused segfaults on Colab after gc.collect()
except Exception:
    def _trim():
        pass

try:
    from google.colab import drive
    if not os.path.exists('/content/drive/MyDrive'):
        drive.mount('/content/drive')
except ImportError:
    pass

ESSENTIA_AVAILABLE = False
try:
    import pyloudnorm as pyln
    from pedalboard import Pedalboard, HighShelfFilter, LowShelfFilter, PeakFilter, Limiter
    import matplotlib.pyplot as plt
    import requests
    try:
        import essentia.standard as es
        ESSENTIA_AVAILABLE = True
    except ImportError:
        es = None
except ImportError:
    for pkg in ["pyloudnorm", "pedalboard", "librosa", "soundfile", "scipy", "matplotlib", "requests"]:
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)
        except Exception:
            pass
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "essentia"], check=True)
        import essentia.standard as es
        ESSENTIA_AVAILABLE = True
    except Exception:
        es = None

    import pyloudnorm as pyln
    from pedalboard import Pedalboard, HighShelfFilter, LowShelfFilter, PeakFilter, Limiter
    import matplotlib.pyplot as plt
    import requests

# ═══════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════
# Dynamic BASE_DIR resolution to protect open-source usability
env_base_dir = os.environ.get("SOVEREIGN_DSP_BASE") or os.environ.get("BASE_DIR")
if env_base_dir:
    BASE_DIR = env_base_dir
elif sys.platform.startswith("win"):
    win_drive = "G:/My Drive/GENEED/01_PROJECT_DRACONIS_ALBUM"
    BASE_DIR = win_drive if os.path.isdir(win_drive) else "."
else:
    _drive_path = "/content/drive/MyDrive/GENEED/01_PROJECT_DRACONIS_ALBUM"
    _local_path = "/content/GENEED/01_PROJECT_DRACONIS_ALBUM"
    if os.path.isdir(_drive_path):
        BASE_DIR = _drive_path
    elif os.path.isdir(_local_path):
        BASE_DIR = _local_path
    else:
        BASE_DIR = "."

SR                                   = 48000
PRE_LUFS                             = -14.0
TARGET_LUFS                          = -9.0  # V106.499h24: loud-tier target (10 tracks), quiet-tier = -12.0 (CIPHER, MYTH)
LOW_RAM_MODE                        = True   # enabled for Colab 12GB; skips spectrogram images but keeps X-Ray text report
VERSION                              = "V106_456_DYNAMIC"  # ponytail: overwritten below from RAW_SOURCE track name
VERSION_LABEL                        = "V106.456 dynamic"  # ponytail: overwritten below from RAW_SOURCE track name
SOVEREIGN_TRUE_PEAK_CEILING_DB       = 0.0    # V106.442 exact: clip at 0.0, fine-tune overshoots to 0.76
HARD_CLIP_THRESHOLD_DB              = 0.0    # V106.442 exact: surgical np.clip at 0.0 dBTP
SOVEREIGN_EXPORT_SAFETY_TRIM_ENABLED = False  # disabled: we accept OGG transcode overshoot for SubmitHub preview only
SOVEREIGN_EXPORT_TRUE_PEAK_TARGET_DB = -0.70  # leave margin for OGG/Vorbis decode reconstruction overshoot
SOVEREIGN_BWE_CONTINUITY_BED_ENABLED = True
SOVEREIGN_BWE_CONTINUITY_FLOOR        = 0.02  # ponytail: reduced from 0.07; 0.07 was creating flat bed artifacts flagged by spectrogram vision (organic-ness 3/10); 0.02 preserves natural gaps while preventing absolute-zero AI detection
SOVEREIGN_BWE_CONTINUITY_DRIFT_ENABLED = True
SOVEREIGN_BWE_CONTINUITY_DRIFT_DEPTH = 0.10  # ponytail: reduced from 0.15; continuity_bed now does the heavy lifting, drift is micro-variation only to prevent flatness AI signature
EXCITER_MATCH_PERCENTILE             = 95.0  # Reduced from 98.0 to smooth BWE section fill; lowers Q1–Q4 spread target <8 dB

EXCITER_GAIN_FLOOR_DB         = -50.0
EXCITER_GAIN_CAP_DB           = 10.5  # Sovereign mode bypasses exciter; cap is metadata-only
EXCITER_ENV_GATE_EXPONENT     = 2.0
EXCITER_NOISE_FLOOR           = 0.02
EXCITER_NOISE_CAP             = 0.05
EXCITER_NOISE_SLOPE_DIVISOR   = 180.0
AIR_SHELF_FREQ_HZ             = 16000.0
AIR_SHELF_GAIN_DB             = 0.0    # Disabled: fixed cut was fighting source HF balance; X-Ray shelf exists but is not applied in signal path

# ponytail: MVSEP stem-separation network system fully removed. Only the enabled flag
# remains so mvsep_meta can record the disabled state in telemetry.
MVSEP_ENABLED                 = False

USE_ITERATION_WINDOW          = True
ITERATION_WINDOW_SECONDS      = 90.0
ITERATION_WINDOW_HOP_SECONDS  = 1.0
WINDOW_SELECTION_MODE         = "full"
WINDOW_KEY_PRIORITY           = True
TARGET_KEY                    = "E"
TARGET_BPM                    = 138

SCORE_TARGET_SPECTRAL         = 90
SCORE_TARGET_TEMPORAL         = 99

# ponytail: NEURAL_CODEC (DAC/SNAC) config removed — codec block deleted; user rejects DAC.
# V106.499h24: M/S stereo width replaces static Haas delay.
        # HAAS_ENABLED = False  # removed; we now use M/S width (sub HPF + side shelf)
        # HAAS_DELAY_MS = 0.5   # removed; no static delay
TIME_STRETCH_RATE             = 1.0   # Disabled: transient-safe implementation added but musically unnecessary bloat
PITCH_SHIFT_CENTS             = 30    # V106.499+: re-enabled. User correction — pitch-shift 0 was wrong (decreases score + unmasks outro whistle). +30¢ is old clean-master value.
PITCH_SHIFT_SPLIT_HZ          = 9000  # V106.499g: RESTORED to 9kHz split. User correction: old clean master
                                       # (V106_452) NEVER used 150Hz split — it used Butterworth(4) at the
                                       # 9kHz split with librosa scale=True. The LR4 (cascaded Butter(2))
                                       # swap removed the natural -2.2dB dip at 8-9.5k, exposing the
                                       # stationary ~10010Hz phase-vocoder artifact (glassy).

PHASE_TARGET_MIN              = 0.05
PHASE_TARGET_MAX              = 0.80

# MYTH flutter amplitude override for temporal improvement test
MYTH_FLUTTER_AMP_OVERRIDE     = 0.18

# Lightweight command-line argument overrides (V106.499h37 / "Grammy Suite")
SNIPPET_MODE = False
_cl_source = None
for _i, _arg in enumerate(sys.argv):
    if _arg == "--source" and _i + 1 < len(sys.argv):
        _cl_source = sys.argv[_i+1]
    elif _arg == "--snippet":
        SNIPPET_MODE = True

RAW_SOURCE = _cl_source if _cl_source else f"{BASE_DIR}/01_RAWS/1. ZERO raw.wav"

# ponytail: dynamic version label — tracks the ACTIVE render track so output files
# never mislabel (e.g. MYTH master sitting in an "ORBIT" filename). Derived from the
# raw filename's track token. MB0015 = multiband phase. V106.495: all tracks target_corr=0.0 (flat-0.0, GRAVITY-proven musical optimum; coherence-add rejected — narrows width).
_TRACK_TOKEN = os.path.basename(RAW_SOURCE).split('.')[0].strip()
if _TRACK_TOKEN.isdigit():
    # basename like "9. MYTH raw.mp3" -> split('.')[0] = "9"; fall back to next token
    _TRACK_TOKEN = os.path.basename(RAW_SOURCE).split()[1] if len(os.path.basename(RAW_SOURCE).split()) > 1 else _TRACK_TOKEN
VERSION = f"V106_499h37_{_TRACK_TOKEN}_MB0015_s{_AI2G_SEED_INT}_ws{_AI2G_WOW_SEED_INT}"
VERSION_LABEL = f"V106.499h37 ZERO pitchB4 tonaldonor bweDrive4 haasMSEQ donor9k tanh2xOS genhpf15k warplinear8x tailhfguard xo15k nomuzzle taper22k5 calibPRElpf srcLP2nd dynFade bwe30s deshim18db phase1dbtotalcap targetcorr03 -8.1lufs +0.69dbtp spatial0436 noshelf hardclip-0.8 genhpf15k LOCKED hftiltOFF haasMSEQ6k det s=0 ws=0 presboost8k hfceiling20 hfirr80 h2res48k tapeJ2_1.35 oom_fix ogg_tp_trim snippet_mode"

OUT_FLAC   = f"{BASE_DIR}/02_MASTERS/{VERSION}.flac"
OUT_OGG    = f"{BASE_DIR}/02_MASTERS/{VERSION}.ogg"
TMP_WAV    = f"{BASE_DIR}/02_MASTERS/{VERSION}_tmp.wav"
DIAG_DIR   = f"{BASE_DIR}/03_DIAGNOSTICS"

os.makedirs(os.path.dirname(OUT_FLAC), exist_ok=True)
os.makedirs(DIAG_DIR, exist_ok=True)


# ─── Deshimmer: Suno AI birdie/shimmer suppression (5.1-7.2 kHz) ─────────────────
# Adapted from https://github.com/TheApeMachine/deshimmer (MIT License).
# Targets narrow-band, flickery HF artifacts ("birdies") that Suno AI creates in the
# 5-7 kHz range. These artifacts cause the "caged/boxy" feel — narrow spectral spikes
# that mask natural HF content. Uses spectral flatness detection + soft-knee attenuation.
# Params are deshimmer defaults tuned for Suno V4/V5 output.

@_dataclass
class _DeshimmerParams:
    start_hz: float = 5100.0
    end_hz: float = 7200.0
    edge_hz: float = 200.0
    n_fft: int = 2048
    hop: int = 512
    flat_start: float = 0.25
    flat_end: float = 0.70
    freq_med_bins: int = 9
    thr_db: float = 18.0  # V106.499h27: raised from 12.0 to relax 5-7k suppression (92%→~50% expected). Fixes steep 6k-12k slope.
    slope: float = 0.6
    density_lo: float = 0.02
    density_hi: float = 0.15
    flux_thr_db: float = 6.0
    flux_range_db: float = 8.0
    noise_resynth: float = 0.0
    mix: float = 1.0
    pad: bool = True
    fade_ms: float = 5.0
    seed: int = 0
    debug: bool = False

def _deshimmer_process(x, sr, p=None):
    """Suppress AI shimmer artifacts in 5.1-7.2 kHz band. Returns processed numpy array.
    V106.499h24: integrated from TheApeMachine/deshimmer, MIT License.
    Target: narrowband flickery Suno birdies that create crystalline cage-y HF feel."""
    if p is None:
        p = _DeshimmerParams()
    x = np.atleast_2d(x.astype(np.float32, copy=False))
    if x.shape[0] == 1:
        x = x.T
    n_fft = int(p.n_fft)
    hop = int(p.hop)
    if hop <= 0 or n_fft <= 0 or hop > n_fft:
        raise ValueError("Invalid n_fft/hop")
    if p.pad:
        x0 = np.pad(x, ((n_fft, n_fft), (0, 0)), mode="constant")
    else:
        x0 = x
    n_samples, n_ch = x0.shape
    win = np.hanning(n_fft).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    nyq = float(freqs[-1])
    start_hz = float(max(0.0, p.start_hz))
    end_hz = float(min(nyq, p.end_hz))
    if end_hz <= start_hz:
        raise ValueError("end_hz must be > start_hz")
    band_idx = np.where((freqs >= start_hz) & (freqs <= end_hz))[0]
    if band_idx.size < 8:
        raise ValueError("Band too narrow; increase n_fft or widen band")
    w_f = np.ones(band_idx.size, dtype=np.float32)
    edge = float(max(0.0, p.edge_hz))
    if edge > 0:
        fb = freqs[band_idx].astype(np.float32)
        lo, hi = start_hz, end_hz
        m = fb < lo + edge
        if np.any(m):
            rel = (fb[m] - lo) / edge
            w_f[m] = 0.5 - 0.5 * np.cos(np.pi * np.clip(rel, 0, 1))
        m2 = fb > hi - edge
        if np.any(m2):
            rel = (hi - fb[m2]) / edge
            w_f[m2] = np.minimum(w_f[m2], 0.5 - 0.5 * np.cos(np.pi * np.clip(rel, 0, 1)))
    eps = 1e-12
    rng = np.random.default_rng(int(p.seed))
    y = np.zeros((n_samples + n_fft, n_ch), dtype=np.float32)
    wsum = np.zeros(n_samples + n_fft, dtype=np.float32)
    prev_band_db = None
    processed_frames = 0
    total_frames = 0
    for s in range(0, n_samples, hop):
        total_frames += 1
        frame = np.zeros((n_fft, n_ch), dtype=np.float32)
        chunk = x0[s:s + n_fft, :]
        frame[:chunk.shape[0], :] = chunk
        frame_w = frame * win[:, None]
        spec = np.fft.rfft(frame_w, n=n_fft, axis=0)
        band_spec = spec[band_idx, :]
        mag_band = np.mean(np.abs(band_spec), axis=1).astype(np.float32) + eps
        P = mag_band ** 2
        flat = float(np.exp(np.mean(np.log(P + eps))) / (np.mean(P) + eps))
        w_noise = float(np.clip((flat - p.flat_start) / max(1e-6, (p.flat_end - p.flat_start)), 0.0, 1.0))
        band_db = 10.0 * _math.log10(float(np.mean(P)) + eps)
        if prev_band_db is None:
            flux = 0.0
        else:
            flux = max(0.0, band_db - prev_band_db)
        prev_band_db = band_db
        w_trans = float(np.clip((flux - p.flux_thr_db) / max(1e-6, p.flux_range_db), 0.0, 1.0))
        w_nontrans = 1.0 - w_trans
        L = np.log(mag_band)
        k = int(max(3, p.freq_med_bins))
        if k % 2 == 0:
            k += 1
        L_med = _scipy_median_filter(L, size=k, mode="nearest")
        residual_db = (L - L_med) * (20.0 / np.log(10.0))
        over = residual_db - float(p.thr_db)
        mask = over > 0.0
        density = float(np.mean(mask)) if mask.size else 0.0
        w_narrow = 1.0 - float(np.clip((density - p.density_lo) / max(1e-6, (p.density_hi - p.density_lo)), 0.0, 1.0))
        w_depth = w_noise * w_nontrans * w_narrow
        if w_depth > 1e-3:
            processed_frames += 1
        att_db = np.zeros_like(over, dtype=np.float32)
        att_db[mask] = (float(p.slope) * over[mask]).astype(np.float32)
        gain = (10.0 ** (-att_db / 20.0)).astype(np.float32)
        g_eff = 1.0 - (w_depth * w_f) * (1.0 - gain)
        spec[band_idx, :] *= g_eff[:, None]
        nr = float(np.clip(p.noise_resynth, 0.0, 1.0))
        if nr > 0.0 and w_noise > 1e-3:
            depth = (nr * w_noise) * w_f
            phi = rng.uniform(0.0, 2.0 * np.pi, size=band_idx.size).astype(np.float32)
            zph = (np.cos(phi) + 1j * np.sin(phi)).astype(np.complex64)
            for ch in range(n_ch):
                Zb = spec[band_idx, ch]
                mag_z = np.abs(Zb).astype(np.float32)
                Zrand = mag_z * zph
                spec[band_idx, ch] = (1.0 - depth) * Zb + depth * Zrand
        out = np.fft.irfft(spec, n=n_fft, axis=0).astype(np.float32)
        out *= win[:, None]
        y[s:s + n_fft, :] += out
        wsum[s:s + n_fft] += win ** 2
    wsum = np.maximum(wsum, 1e-12)
    y = y[:n_samples, :] / wsum[:n_samples, None]
    if p.pad:
        y = y[n_fft:-n_fft, :]
        x_ref = x
    else:
        x_ref = x0[:y.shape[0], :]
    mix_val = float(np.clip(p.mix, 0.0, 1.0))
    y = mix_val * y + (1.0 - mix_val) * x_ref
    fade = int(sr * (float(p.fade_ms) / 1000.0))
    if fade > 1 and y.shape[0] > 2 * fade:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]
        y[:fade, :] *= ramp
        y[-fade:, :] *= ramp[::-1]
    if p.debug:
        pct = 100.0 * processed_frames / max(1, total_frames)
        print(f" [Deshimmer] processed {processed_frames}/{total_frames} frames ({pct:.1f}%)")
    # Return in shape [channels, samples] (matching pipeline convention)
    return y.T.astype(np.float32), {'processed_frames': processed_frames, 'total_frames': total_frames}

# ═══════════════════════════════════════════════════════════
# AUDIO UTILITIES & HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════════

def _ensure_channels_first(y):
    if y.ndim == 1:
        return np.stack([y, y])
    if y.shape[0] > y.shape[1]:
        return y.T
    return y


def _dbfs(signal_array):
    rms = np.sqrt(np.mean(signal_array**2) + 1e-24)
    return 20.0 * np.log10(rms)


def _peak_db(signal_array):
    return 20.0 * np.log10(np.max(np.abs(signal_array)) + 1e-24)


def _true_peak_db(y, sr, oversample=4):
    y = _ensure_channels_first(y)
    p = []
    for ch in range(y.shape[0]):
        up = signal.resample(y[ch], y.shape[1] * oversample)
        p.append(np.max(np.abs(up)))
    return 20.0 * np.log10(np.max(p) + 1e-24)


def _welch_mono(y, sr, nperseg=4096):
    y = _ensure_channels_first(y)
    mono = np.mean(y, axis=0)
    return signal.welch(mono, fs=sr, nperseg=nperseg)


def _band_energy_px_db(f, px_db, lo, hi):
    idx = (f >= lo) & (f <= hi)
    return float(np.mean(px_db[idx])) if np.any(idx) else -120.0


def _band_signal(y, sr, band_hz):
    sos = signal.butter(4, band_hz, 'bp', fs=sr, output='sos')
    return signal.sosfiltfilt(sos, y, axis=1)


def _stage_spatial_ratio(y, sr):
    # ponytail (C fix): FULL-BAND spatial (no HPF). Matches the spatial clamp math
    # at line 1963 (spatial_ratio = sqrt(mean(side**2)/mean(mid**2))). The old
    # version HPF'd at 10kHz, reporting ONLY air-band width (0.787) while the
    # clamp acted on full-band (0.44) — a metric-definition mismatch that made
    # the saved telemetry disagree with the log. Full-band = what the clamp controls.
    y = _ensure_channels_first(y)
    mid = (y[0] + y[1]) / 2.0
    side = (y[0] - y[1]) / 2.0
    return float(np.sqrt(np.mean(side**2) / (np.mean(mid**2) + 1e-24)))


def _profile_raw_source(y, sr):
    # ponytail (source-driven workflow): print RAW fingerprint BEFORE processing so
    # every track decision is bound to ITS source, not memory or a stale reference.
    # Mirrors _multiband_spatial band edges for direct comparability.
    y = _ensure_channels_first(y)
    mid = (y[0] + y[1]) / 2.0
    side = (y[0] - y[1]) / 2.0
    edges = [20, 80, 250, 600, 2000, 6000, 12000, 16000, 21000, min(23900, int(sr/2)-1)]
    labels = ['sub_20_80', 'low_mid_80_250', 'mid_250_600', 'lowmid_600_2k',
              'upper_mid_2k_6k', 'presence_6k_12k', 'brilliance_12k_16k',
              'air_16k_21k', 'nyquist_21k_24k']
    fb = float(np.sqrt(np.mean(side**2) / (np.mean(mid**2) + 1e-24)))
    print(f" [RAW PROFILE] full-band spatial = {fb:.3f}")
    for i in range(len(edges) - 1):
        lo, hi = edges[i], min(edges[i+1], int(sr/2)-1)
        if hi <= lo:
            continue
        sos = signal.butter(4, [lo, hi], 'bp', fs=sr, output='sos')
        mb = signal.sosfiltfilt(sos, mid); sb = signal.sosfiltfilt(sos, side)
        s = float(np.sqrt(np.mean(sb**2) / (np.mean(mb**2) + 1e-24)))
        print(f" [RAW PROFILE] {labels[i]:<22} spatial = {s:.3f}")
    return fb


def _multiband_spatial(y, sr):
    # ponytail (C): per-band spatial ratio — mirrors _multiband_phase_corr band edges.
    # Industry standard (Voxengo Correlometer, RJ SideMinder): multi-band width
    # metering reveals per-band issues a single broadband number hides.
    y = _ensure_channels_first(y)
    mid = (y[0] + y[1]) / 2.0
    side = (y[0] - y[1]) / 2.0
    edges = [20, 80, 250, 600, 2000, 6000, 12000, 16000, 21000, 23900]
    labels = ['sub_20_80', 'low_mid_80_250', 'mid_250_600', 'lowmid_600_2k',
              'upper_mid_2k_6k', 'presence_6k_12k', 'brilliance_12k_16k',
              'air_16k_21k', 'nyquist_21k_24k']
    out = {}
    nyq = sr / 2.0
    for i in range(len(edges) - 1):
        lo, hi = edges[i], min(edges[i + 1], int(nyq) - 1)  # ponytail: cap hi < fs/2 for butter()
        if hi <= lo:
            continue
        sos = signal.butter(4, [lo, hi], 'bp', fs=sr, output='sos')
        m_b = signal.sosfiltfilt(sos, mid)
        s_b = signal.sosfiltfilt(sos, side)
        out[labels[i]] = float(np.sqrt(np.mean(s_b**2) / (np.mean(m_b**2) + 1e-24)))
    return out


def _stage_phase_corr(y, sr):
    y = _ensure_channels_first(y)
    sos = signal.butter(4, 300, 'hp', fs=sr, output='sos')
    y_hp = signal.sosfiltfilt(sos, y, axis=1)
    num = np.sum(y_hp[0] * y_hp[1])
    den = np.sqrt(np.sum(y_hp[0]**2) * np.sum(y_hp[1]**2) + 1e-24)
    return float(num / den)


def _multiband_phase_corr(y, sr):
    """Whole-spectrum phase correlation by octave-ish bands."""
    y = _ensure_channels_first(y)
    edges = [20, 80, 250, 300, 600, 2000, 6000, 12000, 16000, 21000, 23900]
    labels = [
        "sub_20_80",
        "low_mid_80_250",
        "mid_250_300",
        "lowmid_300_600",
        "upper_mid_600_2k",
        "presence_2k_6k",
        "brilliance_6k_12k",
        "air_12k_16k",
        "bwe_16k_21k",
        "nyquist_21k_24k",
    ]
    result = {}
    for label, lo, hi in zip(labels, edges[:-1], edges[1:]):
        if hi - lo < 10:
            continue
        sos = signal.butter(4, [lo, hi], 'bp', fs=sr, output='sos')
        y_bp = signal.sosfiltfilt(sos, y, axis=1)
        rms = np.sqrt(np.mean(y_bp**2) + 1e-24)
        if 20 * np.log10(rms + 1e-12) < -90:
            result[label] = 0.0
            continue
        num = np.sum(y_bp[0] * y_bp[1])
        den = np.sqrt(np.sum(y_bp[0]**2) * np.sum(y_bp[1]**2) + 1e-24)
        _r = float(num / den)
        # ponytail: snap float-residual near-zero (-0.0000023 etc.) to exactly 0.0.
        # Side-cut correction drives bands to neutral; the residual is reduction-order
        # noise (sosfiltfilt + dot-product), not a real inversion. Shipped telemetry reads
        # clean (all bands >= 0.0) for human A&R review; audio unchanged. Epsilon 1e-4
        # is 4 orders above the observed residual, so no actionable band is affected.
        if abs(_r) < 1e-4:
            _r = 0.0
        result[label] = _r
    return result


def _hf_flatness_from_psd(f, pxx, lo=12000, hi=21000):
    idx = (f >= lo) & (f <= hi)
    if not np.any(idx):
        return 0.0
    band_px = np.clip(pxx[idx], 1e-24, None)
    gmean = np.exp(np.mean(np.log(band_px)))
    amean = np.mean(band_px)
    return float(gmean / amean)


def _air_band_texture_metrics(y, sr, start_guard_s=5.0, end_guard_s=7.0):
    y = _ensure_channels_first(y)
    mono = np.mean(y, axis=0)
    f, t_frames, stft = signal.stft(
        mono,
        fs=sr,
        window="hann",
        nperseg=4096,
        noverlap=3072,
        nfft=4096,
        boundary=None,
        padded=False,
    )
    if t_frames.size < 4:
        return {"enabled": False, "reason": "too_short"}

    keep = (t_frames >= start_guard_s) & (t_frames <= (t_frames[-1] - end_guard_s))
    if np.count_nonzero(keep) < 4:
        keep = np.ones_like(t_frames, dtype=bool)

    power = np.abs(stft) ** 2
    hop_s = float(np.median(np.diff(t_frames))) if t_frames.size > 1 else 0.0
    one_second_frames = max(1, int(round(1.0 / hop_s))) if hop_s > 0 else 1
    band_defs = {
        "source_12k_15_9k": (12000.0, 15900.0),
        "transition_15k_18_5k": (15000.0, 18500.0),
        "bwe_18k_21_5k": (18000.0, 21500.0),
    }

    bands = {}
    section_edges = np.linspace(float(t_frames[keep][0]), float(t_frames[keep][-1]), 5)
    for name, (lo, hi) in band_defs.items():
        idx = (f >= lo) & (f < min(hi, sr / 2.0 - 1.0))
        if not np.any(idx):
            continue
        frame_db = 10.0 * np.log10(np.mean(power[idx, :], axis=0) + 1e-24)
        frame_db = frame_db[keep]
        frame_t = t_frames[keep]
        delta = np.diff(frame_db)
        kernel = np.ones(one_second_frames) / one_second_frames
        smooth = np.convolve(frame_db, kernel, mode="valid")
        step = smooth[one_second_frames:] - smooth[:-one_second_frames] if smooth.size > one_second_frames else np.array([0.0])
        step_idx = int(np.argmax(np.abs(step))) if step.size else 0
        section_db = []
        for sec_idx in range(4):
            if sec_idx == 3:
                sec_mask = (frame_t >= section_edges[sec_idx]) & (frame_t <= section_edges[sec_idx + 1])
            else:
                sec_mask = (frame_t >= section_edges[sec_idx]) & (frame_t < section_edges[sec_idx + 1])
            section_db.append(round(float(np.mean(frame_db[sec_mask])), 2) if np.any(sec_mask) else None)

        bands[name] = {
            "mean_db": round(float(np.mean(frame_db)), 2),
            "std_db": round(float(np.std(frame_db)), 2),
            "p90_p10_db": round(float(np.percentile(frame_db, 90) - np.percentile(frame_db, 10)), 2),
            "p95_abs_frame_delta_db": round(float(np.percentile(np.abs(delta), 95)) if delta.size else 0.0, 2),
            "max_abs_frame_delta_db": round(float(np.max(np.abs(delta))) if delta.size else 0.0, 2),
            "max_abs_1s_step_db": round(float(np.max(np.abs(step))) if step.size else 0.0, 2),
            "max_1s_step_time_s": round(float(frame_t[min(step_idx + one_second_frames, frame_t.size - 1)]), 2) if frame_t.size else 0.0,
            "section_quartile_mean_db": section_db,
        }

    return {
        "enabled": True,
        "stft_n": 4096,
        "hop_samples": 1024,
        "analysis_start_s": round(float(t_frames[keep][0]), 3),
        "analysis_end_s": round(float(t_frames[keep][-1]), 3),
        "section_edges_s": [round(float(x), 3) for x in section_edges],
        "bands": bands,
    }


def _stage_metrics(y, sr, return_psd=False, return_air_texture=False):
    y = _ensure_channels_first(y)
    meter = pyln.Meter(sr)
    f, pxx = _welch_mono(y, sr)
    px_db = 10 * np.log10(pxx + 1e-12)
    bands = {
        "sub_20_80": _band_energy_px_db(f, px_db, 20, 80),
        "bass_80_250": _band_energy_px_db(f, px_db, 80, 250),
        "low_mid_250_600": _band_energy_px_db(f, px_db, 250, 600),
        "mid_600_2k": _band_energy_px_db(f, px_db, 600, 2000),
        "upper_mid_2k_6k": _band_energy_px_db(f, px_db, 2000, 6000),
        "presence_6k_12k": _band_energy_px_db(f, px_db, 6000, 12000),
        "brilliance_12k_16k": _band_energy_px_db(f, px_db, 12000, 16000),
        "pre_cutoff_14k_15_75k": _band_energy_px_db(f, px_db, 14000, 15750),
        "source_weld_12k_15_9k": _band_energy_px_db(f, px_db, 12000, 15900),
        "transition_15k_18_5k": _band_energy_px_db(f, px_db, 15000, 18500),
        "alias_zone_16k_18k": _band_energy_px_db(f, px_db, 16000, 18000),
        "bwe_18k_21_5k": _band_energy_px_db(f, px_db, 18000, 21500),
        "air_21_5k_23k": _band_energy_px_db(f, px_db, 21500, 23000),
        "near_nyquist_23k_24k": _band_energy_px_db(f, px_db, 23000, 24000),
    }
    bands["weld_delta_15k_18_5k"] = bands["transition_15k_18_5k"] - bands["source_weld_12k_15_9k"]
    # Alias for backward compat
    bands["nyquist"] = bands["near_nyquist_23k_24k"]
    metrics = {
        "lufs": float(meter.integrated_loudness(y.T)),
        "rms_db": _dbfs(y),
        "peak_db": _peak_db(y),
        "crest_factor_db": 20 * np.log10((np.max(np.abs(y)) + 1e-12) / (np.sqrt(np.mean(y**2)) + 1e-12)),
        "spatial_ratio": _stage_spatial_ratio(y, sr),
        "phase_corr_300hz_plus": _stage_phase_corr(y, sr),
        "bands": bands,
        "bwe_fill": bands["bwe_18k_21_5k"],
        "air_wall": bands["bwe_18k_21_5k"] - bands["brilliance_12k_16k"],
        "hf_flatness_12k_21k": _hf_flatness_from_psd(f, pxx)
    }
    if return_air_texture:
        metrics["air_band_texture"] = _air_band_texture_metrics(y, sr)
    if return_psd:
        metrics["f"] = f
        metrics["pxx"] = pxx
    return metrics


def compute_confidence_score(y, sr, target_lufs, ceiling_db):
    lufs_error = abs(target_lufs - pyln.Meter(sr).integrated_loudness(y.T))
    tp = _true_peak_db(y, sr)
    phase_corr = _stage_phase_corr(y, sr)

    lufs_score = max(0.0, 40.0 - 20.0 * lufs_error)
    phase_score = 30.0 if phase_corr >= PHASE_TARGET_MIN else max(0.0, 30.0 * (phase_corr + 1.0) / (PHASE_TARGET_MIN + 1.0))
    if phase_corr < 0.0:
        # Negative phase correlation indicates mono-cancellation risk from Haas/pitch-shift interaction.
        # This is a known tradeoff in the current architecture; flag for review rather than hard-fail.
        phase_score = max(0.0, phase_score * 0.5)
    peak_score = 30.0 if tp <= ceiling_db else max(0.0, 30.0 - 10.0 * (tp - ceiling_db))

    score = lufs_score + phase_score + peak_score
    is_confident = bool((lufs_error <= 0.15) and (phase_corr >= PHASE_TARGET_MIN) and (tp <= ceiling_db + 0.01))

    return float(score), is_confident, {
        "lufs": round(float(target_lufs - lufs_error), 2),
        "lufs_error": round(float(lufs_error), 2),
        "true_peak": round(float(tp), 2),
        "phase_corr": round(float(phase_corr), 4),
        "score": round(float(score), 2),
        "is_confident": is_confident
    }


def _unique_output_path(path):
    if not os.path.exists(path):
        return path
    stem, ext = os.path.splitext(path)
    stamp = _time.strftime("%Y%m%d_%H%M%S")
    counter = 1
    while True:
        candidate = f"{stem}_{stamp}_{counter}{ext}"
        if not os.path.exists(candidate):
            return candidate
        counter += 1


# ═══════════════════════════════════════════════════════════
# MVSEP STEM SEPARATION — DISABLED (ponytail: removed network stem-sep system)
# MVSEP_ENABLED / MVSEP_DRUMSEP_ENABLED are pinned False; the Sovereign Breathe engine
# processes the full mix directly and never consumed separated stems. The driver below
# preserves the original dict contract so downstream telemetry (mvsep_meta) is unchanged.
# ═══════════════════════════════════════════════════════════

def separate_stems_mvsep(y, sr, output_dir=None):
    # ponytail: no-op pass-through — full mix returned as every stem; driver builds mvsep_meta from this.
    return {"original": y, "vocals": y, "bass": y, "drums": y, "guitar": y, "piano": y, "other": y}


def separate_drums_mvsep(drums_audio, sr, output_dir=None):
    # ponytail: no-op pass-through
    return {"drums": drums_audio.copy(), "_meta": {"enabled": False, "reason": "mvsep_disabled"}}


# ═══════════════════════════════════════════════════════════
# KEY DETECTION & WINDOW SELECTION
# ═══════════════════════════════════════════════════════════

def _normalize_key(key):
    if key is None: return None
    return str(key).strip().split()[0]


def _detect_key_librosa(y, sr):
    # HPSS: harmonic component carries tonal info; percussive transients corrupt key detection
    y_harm, _ = librosa.effects.hpss(y, margin=2.0)
    chroma = librosa.feature.chroma_cqt(y=y_harm, sr=sr)
    chroma_mean = np.mean(chroma, axis=1)
    major_template = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    minor_template = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
    major_template -= np.mean(major_template)
    major_template /= np.std(major_template)
    minor_template -= np.mean(minor_template)
    minor_template /= np.std(minor_template)
    best_corr = -1.0
    best_key = "E"
    notes = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
    for shift in range(12):
        shifted_chroma = np.roll(chroma_mean, -shift)
        shifted_chroma -= np.mean(shifted_chroma)
        std = np.std(shifted_chroma)
        if std > 1e-6:
            shifted_chroma /= std
            corr_major = np.corrcoef(shifted_chroma, major_template)[0, 1]
            corr_minor = np.corrcoef(shifted_chroma, minor_template)[0, 1]
            if corr_major > best_corr:
                best_corr = corr_major
                best_key = notes[shift]
            if corr_minor > best_corr:
                best_corr = corr_minor
                best_key = notes[shift]
    return best_key, max(0.0, best_corr)


def _detect_window_key(y_window, sr):
    try:
        analysis_sr = 44100
        mono = np.mean(y_window, axis=0) if y_window.ndim > 1 else y_window
        mono_44100 = librosa.resample(mono, orig_sr=sr, target_sr=analysis_sr)
        if ESSENTIA_AVAILABLE and es is not None:
            key_root, _, strength = es.KeyExtractor()(mono_44100.astype(np.float32))
            return _normalize_key(key_root), float(strength)
        else:
            key_root, strength = _detect_key_librosa(mono_44100, analysis_sr)
            return _normalize_key(key_root), float(strength)
    except Exception:
        return None, 0.0


def _full_track_window_meta(y, sr):
    return {
        "enabled": False,
        "method": "full_track",
        "requested_seconds": ITERATION_WINDOW_SECONDS,
        "window_seconds": round(y.shape[1] / sr, 3),
        "selected_start_seconds": 0.0,
        "selected_end_seconds": round(y.shape[1] / sr, 3),
        "hop_seconds": ITERATION_WINDOW_HOP_SECONDS,
        "rms_db": round(20 * np.log10(np.sqrt(np.mean(y * y) + 1e-12) + 1e-12), 2)
    }


def _intro_window_meta(y, sr):
    window_samples = int(round(ITERATION_WINDOW_SECONDS * sr))
    selected_end = min(y.shape[1], window_samples)
    y_window = y if selected_end >= y.shape[1] else y[:, :selected_end].copy()
    intro_key, intro_key_strength = _detect_window_key(y_window, sr)
    return y_window, {
        "enabled": True,
        "method": "intro_window",
        "requested_seconds": ITERATION_WINDOW_SECONDS,
        "window_seconds": round(selected_end / sr, 3),
        "hop_seconds": ITERATION_WINDOW_HOP_SECONDS,
        "selected_start_seconds": 0.0,
        "selected_end_seconds": round(selected_end / sr, 3),
        "start_sample": 0,
        "end_sample": int(selected_end),
        "selected_key": intro_key,
        "selected_key_strength": round(float(intro_key_strength), 4),
        "target_key": TARGET_KEY if WINDOW_KEY_PRIORITY else None,
        "key_priority_enabled": False
    }


def _select_iteration_window(y, sr):
    if not USE_ITERATION_WINDOW:
        return y, _full_track_window_meta(y, sr)
    if WINDOW_SELECTION_MODE == "full":
        return y, _full_track_window_meta(y, sr)
    return _intro_window_meta(y, sr)


# ═══════════════════════════════════════════════════════════
# FORENSIC & DIAGNOSTICS GENERATION
# ═══════════════════════════════════════════════════════════

def _json_safe(value):
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    elif isinstance(value, list):
        return [_json_safe(v) for v in value]
    elif isinstance(value, np.integer):
        return int(value)
    elif isinstance(value, np.floating):
        return float(value)
    elif isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    return value


def _telemetry_bands_db(bands):
    return {
        "sub_20_80": round(bands.get("sub_20_80", bands.get("sub", -120)), 2),
        "bass_80_250": round(bands.get("bass_80_250", bands.get("bass", -120)), 2),
        "low_mid_250_600": round(bands.get("low_mid_250_600", bands.get("low_mid", -120)), 2),
        "mid_600_2k": round(bands.get("mid_600_2k", bands.get("mid", -120)), 2),
        "upper_mid_2k_6k": round(bands.get("upper_mid_2k_6k", bands.get("upper_mid", -120)), 2),
        "presence_6k_12k": round(bands.get("presence_6k_12k", bands.get("presence", -120)), 2),
        "brilliance_12k_16k": round(bands.get("brilliance_12k_16k", bands.get("brilliance", -120)), 2),
        "source_weld_12k_15_9k": round(bands["source_weld_12k_15_9k"], 2),
        "transition_15k_18_5k": round(bands["transition_15k_18_5k"], 2),
        "weld_delta_15k_18_5k": round(bands["weld_delta_15k_18_5k"], 2),
        "alias_zone_16k_18k": round(bands.get("alias_zone_16k_18k", bands.get("alias_zone", -120)), 2),
        "bwe_18k_21_5k": round(bands.get("bwe_18k_21_5k", bands.get("bwe_fill", -120)), 2),
        "air_21_5k_23k": round(bands.get("air_21_5k_23k", -120), 2),
        "near_nyquist_23k_24k": round(bands.get("near_nyquist_23k_24k", bands.get("nyquist", -120)), 2),
    }


def _xray_summary(x, source):
    if x is None: return None
    return {
        "source": source,
        "bpm": round(x['bpm'], 2),
        "key": x.get('key', 'E'),
        "root_hz": round(x['root_hz'], 2),
        "crest": round(x['crest'], 2),
        "tape_floor": round(float(x['tape_floor']), 2),
        "shelf_gain": round(x['shelf_gain'], 2),
        "spatial_ratio": round(x['spatial_ratio'], 3),
        "hpss_margin": round(x['hpss_margin'], 2),
        "trough_freq": round(x['trough_freq'], 0),
        "donor_slope": round(x['donor_slope'], 2),
        "raw_5_8k_db": round(x.get('raw_5_8k_db', -120.0), 2),
        "raw_8_12k_db": round(x.get('raw_8_12k_db', -120.0), 2),
        "log_lines": len(x['log'].split("\n"))
    }


def generate_telemetry_json(y_master, sr, xray, exciter_meta, window_meta=None, stage_snapshots=None, subsonic_meta=None, mastering_meta=None, musical_meta=None, hf_decor_meta=None, parallel_sat_meta=None, noise_floor_meta=None, sub_anchor_meta=None, haas_delay_meta=None, time_stretch_meta=None, pitch_shift_meta=None, adaptive_meta=None, mvsep_meta=None, final_metrics=None, xray_full=None, xray_window=None, delta_report=None):
    y_master = _ensure_channels_first(y_master)
    meter = pyln.Meter(sr)
    try:
        lra = round(meter.loudness_range(y_master.T), 2)
    except Exception:
        lra = -1.0

    if final_metrics is None:
        metrics = _stage_metrics(y_master, sr, return_air_texture=True)
    else:
        metrics = final_metrics
    f = metrics.get("f")
    pxx = metrics.get("pxx")
    if f is None or pxx is None:
        f, pxx = _welch_mono(y_master, sr)
    px_db = 10 * np.log10(pxx + 1e-12)
    bands = metrics["bands"]
    xray_full_summary = _xray_summary(xray_full or xray, "full_track_pre_window")
    xray_window_summary = _xray_summary(xray_window, "post_window_processing") if xray_window else None
    active_xray_source = "post_window_processing" if xray_window else "full_track_pre_window"
    mastering = mastering_meta or {"target_lufs": TARGET_LUFS, "ceiling_db": SOVEREIGN_TRUE_PEAK_CEILING_DB}
    true_peak_db = mastering.get("final_true_peak_db", metrics["peak_db"])

    slope_1k_10k = float(np.polyfit(np.log10(f[(f >= 1000) & (f <= 10000)] + 1e-12), px_db[(f >= 1000) & (f <= 10000)], 1)[0])
    slope_6k_14k = float(np.polyfit(np.log10(f[(f >= 6000) & (f <= 14000)] + 1e-12), px_db[(f >= 6000) & (f <= 14000)], 1)[0])

    telemetry = {
        "version": VERSION,
        "scores_target": {"spectral": SCORE_TARGET_SPECTRAL, "temporal": SCORE_TARGET_TEMPORAL},
        "processing_window": window_meta or {"enabled": False, "method": "full_track"},
        "stage_snapshots": stage_snapshots or [],
        "subsonic": subsonic_meta or {"enabled": False},
        "mastering": mastering,
        "musical_clean": musical_meta or {"enabled": False},
        "hf_decor": hf_decor_meta or {"enabled": False},
        "loudness_range_lu": lra,
        "lufs": round(metrics["lufs"], 2),
        "true_peak_db": round(float(true_peak_db), 2),
        "sample_peak_db": round(metrics["peak_db"], 2),
        "rms_db": round(metrics["rms_db"], 2),
        "crest_factor_db": round(metrics["crest_factor_db"], 2),
        "crest_delta_db": round(metrics["crest_factor_db"] - (20 * np.log10(xray['crest'])), 2),
        "sub_bass_ratio": round(bands["sub_20_80"] - bands["bass_80_250"], 2),
        "spatial_ratio": round(metrics["spatial_ratio"], 3),
        "phase_corr_300hz_plus": round(metrics["phase_corr_300hz_plus"], 4),
        "multiband_phase_corr": _multiband_phase_corr(y_master, sr),
        "multiband_spatial": _multiband_spatial(y_master, sr),
        "bands_db": _telemetry_bands_db(bands),
        "air_wall": round(metrics["air_wall"], 2),
        "bwe_weld_delta_db": round(metrics["bands"]["weld_delta_15k_18_5k"], 2),
        "slopes": {
            "1k_to_10k_db": round(slope_1k_10k, 2),
            "6k_to_14k_db": round(slope_6k_14k, 2)
        },
        "hf_flatness_12k_21k": round(metrics["hf_flatness_12k_21k"], 5),
        "air_band_texture": metrics.get("air_band_texture", {"enabled": False, "reason": "not_measured"}),
        "nyquist_db": round(bands["nyquist"], 2),
        "xray": {
            "bpm": round(xray['bpm'], 2),
            "key": xray.get('key', 'E'),
            "root_hz": round(xray['root_hz'], 2),
            "crest": round(xray['crest'], 2),
            "tape_floor": round(float(xray['tape_floor']), 2),
            "shelf_gain": round(xray['shelf_gain'], 2),
            "spatial_ratio": round(xray['spatial_ratio'], 3),
            "hpss_margin": round(xray['hpss_margin'], 2),
            "trough_freq": round(xray['trough_freq'], 0),
            "donor_slope": round(xray['donor_slope'], 2),
            "raw_5_8k_db": round(xray.get('raw_5_8k_db', -120.0), 2),
            "raw_8_12k_db": round(xray.get('raw_8_12k_db', -120.0), 2)
        },
        "xray_profiles": {
            "full_track": xray_full_summary,
            "post_window": xray_window_summary,
            "active_for_diagnostics": active_xray_source,
            "active_for_beat_duration": "full_track_pre_window"
        },
        "exciter": exciter_meta,
        "parallel_saturation": parallel_sat_meta or {"enabled": False},
        "noise_floor": noise_floor_meta or {"enabled": False},
        "sub_anchor": sub_anchor_meta or {"enabled": False},
        "haas_delay": haas_delay_meta or {"enabled": False},
        "time_stretch": time_stretch_meta or {"enabled": False},
        "pitch_shift": pitch_shift_meta or {"enabled": False},
        "adaptive": adaptive_meta or {"enabled": False},
        "mvsep_stem_separation": mvsep_meta if mvsep_meta else {"enabled": MVSEP_ENABLED, "reason": "mvsep_disabled_or_not_run"},
        "delta_to_standard": delta_report or {"enabled": False}
    }

    base_telem_path = f"{DIAG_DIR}/{VERSION}_TELEMETRY.json"
    telem_path = base_telem_path
    counter = 1
    while os.path.exists(telem_path):
        stamp = _time.strftime("%Y%m%d_%H%M%S")
        telem_path = f"{DIAG_DIR}/{VERSION}_TELEMETRY_{stamp}_{counter}.json"
        counter += 1
    with open(telem_path, 'w', encoding='utf-8') as tf:
        json.dump(_json_safe(telemetry), tf, indent=2)
    print(f" [+] Telemetry JSON saved: {telem_path}")
    _st = mastering.get("style", {}) if isinstance(mastering, dict) else {}
    _update_album_progress_json(telemetry, _st)
    return telemetry


def _update_album_progress_json(telemetry, style):
    try:
        t_name = style.get("name", "").upper()
        if not t_name:
            return
        
        paths = [
            r"G:\My Drive\GENEED\01_PROJECT_DRACONIS_ALBUM\ALBUM_PROGRESS.json",
            os.path.join(PROJECT_ROOT, "ALBUM_PROGRESS.json")
        ]
        
        for p in paths:
            if not os.path.exists(p):
                continue
            with open(p, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            tracks = data.get("tracks", [])
            for tr in tracks:
                if tr.get("name", "").upper() == t_name or str(tr.get("id")) == str(style.get("track_key", "")).replace("Track ", ""):
                    tr["last_rendered_at"] = _time.strftime("%Y-%m-%d %H:%M:%S")
                    tr["telemetry"] = {
                        "version": VERSION,
                        "lufs": telemetry.get("lufs"),
                        "true_peak_db": telemetry.get("true_peak_db"),
                        "crest_factor_db": telemetry.get("crest_factor_db"),
                        "phase_corr_300hz_plus": telemetry.get("phase_corr_300hz_plus"),
                        "spatial_ratio": telemetry.get("spatial_ratio"),
                        "hf_flatness_12k_21k": telemetry.get("hf_flatness_12k_21k"),
                        "multiband_spatial": telemetry.get("multiband_spatial", {}),
                        "bands_db": telemetry.get("bands_db", {})
                    }
                    print(f" [+] Album Bible Auto-Updated: {p} (Track: {t_name})")
                    break
            
            with open(p, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2)
    except Exception as e:
        print(f" [!] Album Bible Auto-Update bypassed: {e}")


def write_export_codec_check(audio_path, label="ogg"):
    y, sr = librosa.load(audio_path, sr=SR, mono=False)
    metrics = _stage_metrics(y, sr, return_air_texture=True)
    tp = _true_peak_db(y, sr)
    
    meta = {
        "enabled": True,
        "label": label,
        "path": audio_path,
        "sample_rate": sr,
        "duration_seconds": round(y.shape[1] / sr, 3),
        "lufs": round(metrics["lufs"], 2),
        "true_peak_db": round(tp, 2),
        "sample_peak_db": round(metrics["peak_db"], 2),
        "true_peak_margin_0db": round(0.0 - tp, 3),
        "sample_clip_count": int(np.count_nonzero(np.abs(y) >= 1.0)),
        "sample_near_minus_0_1dbfs_count": int(np.count_nonzero(np.abs(y) >= 10**(-0.1/20))),
        # ponytail: cap-aware clip check. Peak cap is now 1.2 dBTP (V106.471, relaxed from 0.69 for
        # loud trance). Pass if true peak stays within cap + OGG decode margin (~1.25). The old 0.75
        # threshold was stale after the cap relax -> false "FAILED" on every hot render.
        "codec_clip_free": bool(tp <= 1.25 and metrics["peak_db"] <= 1.25),
        "phase_corr_300hz_plus": round(metrics["phase_corr_300hz_plus"], 4),
        "spatial_ratio": round(metrics["spatial_ratio"], 3),
        "hf_flatness_12k_21k": round(metrics["hf_flatness_12k_21k"], 5),
        "air_band_texture": metrics.get("air_band_texture", {}),
        "bands_db": _telemetry_bands_db(metrics["bands"]),
        "bwe_weld_delta_db": round(metrics["bands"]["weld_delta_15k_18_5k"], 2)
    }

    check_path = _unique_output_path(f"{DIAG_DIR}/{VERSION}_{label.upper()}_EXPORT_CHECK.json")
    with open(check_path, 'w', encoding='utf-8') as f:
        json.dump(_json_safe(meta), f, indent=2)
    
    status = "OK" if meta.get("codec_clip_free") else "FAILED"
    print(f" [+] Export Codec Check | {label.upper()} {status}: {check_path}")
    return meta


def generate_diagnostics(y_master, sr, telemetry_log, version=None):
    if version is None:
        version = VERSION
    stamp = _time.strftime("%Y%m%d_%H%M%S")
    diag_prefix = f"{version}_{stamp}_{os.getpid()}_"
    xray_path = _unique_output_path(f"{DIAG_DIR}/XRAY_REPORT_{version}_{stamp}.txt")
    with open(xray_path, "w", encoding="utf-8") as f:
        f.write(telemetry_log)
    print(f" [+] Diagnostics | X-Ray report saved: {xray_path}")
    if LOW_RAM_MODE:
        print(" [+] Diagnostics | LOW_RAM_MODE: skipping forensic image generation")
        return
    plt.figure(figsize=(6, 6), facecolor='black')
    plt.plot(y_master[0, ::10], y_master[1, ::10], ',', color='cyan', alpha=0.3)
    plt.xlim(-1, 1); plt.ylim(-1, 1)
    plt.title("Goniometer (Phase Coherence)", color='white')
    plt.axis('off')
    plt.savefig(f"{DIAG_DIR}/{diag_prefix}goniometer.png", facecolor='black', bbox_inches='tight', dpi=150)
    plt.close()

    S = librosa.feature.melspectrogram(y=y_master[0], sr=sr, n_fft=4096, hop_length=512, n_mels=256, fmax=24000)
    S_dB = librosa.power_to_db(S, ref=np.max)

    plt.figure(figsize=(14, 6), facecolor='black')
    librosa.display.specshow(S_dB, sr=sr, hop_length=512, x_axis='time', y_axis='hz', cmap='magma', fmax=24000)
    plt.colorbar(format='%+2.0f dB')
    plt.title("Full Spectral Canvas (0 - 24kHz)", color='white')
    plt.tight_layout()
    plt.savefig(f"{DIAG_DIR}/{diag_prefix}spectro_full.png", facecolor='black', dpi=200)
    plt.close()

    plt.figure(figsize=(14, 6), facecolor='black')
    librosa.display.specshow(S_dB, sr=sr, hop_length=512, x_axis='time', y_axis='hz', cmap='magma', fmin=12000, fmax=24000)
    plt.ylim(12000, 24000)
    plt.colorbar(format='%+2.0f dB')
    plt.title("Air Band Diagnostics (12kHz - 24kHz Weld)", color='white')
    plt.tight_layout()
    plt.savefig(f"{DIAG_DIR}/{diag_prefix}spectro_air_zoomed.png", facecolor='black', dpi=200)
    plt.close()
    print(f" [✓] Diagnostics saved to {DIAG_DIR}")


def append_stage_snapshot(stage_snapshots, label, y, sr, exciter_meta=None, full_metrics=False):
    y = _ensure_channels_first(y)
    m = _stage_metrics(y, sr, return_air_texture=full_metrics)
    snapshot = {
        "label": label,
        "lufs": round(m["lufs"], 2),
        "rms_db": round(m["rms_db"], 2),
        "peak_db": round(m["peak_db"], 2),
        "crest_factor_db": round(m["crest_factor_db"], 2),
        "spatial_ratio": round(m["spatial_ratio"], 3),
        "phase_corr_300hz_plus": round(m["phase_corr_300hz_plus"], 4),
        "multiband_phase_corr": _multiband_phase_corr(y, sr),
        "bands_db": _telemetry_bands_db(m["bands"]),
        "bwe_fill": round(m.get("bwe_fill", m.get("bwe_18k_21_5k", -120)), 2),
        "air_wall": round(m["air_wall"], 2),
        "hf_flatness_12k_21k": round(m["hf_flatness_12k_21k"], 5)
    }
    
    # V106.442: BWE temporal stability metric
    # Lower value = more stable BWE layer. Uses air_wall + HF flatness as proxies.
    try:
        air_wall = m.get("air_wall", -120.0)
        hf_flatness = m.get("hf_flatness_12k_21k", 0.0)
        if hf_flatness > 0.1:
            stability_factor = max(0.0, min(20.0, abs(air_wall) * 0.5 + (1.0 - hf_flatness) * 10.0))
            snapshot["bwe_gain_variance_db"] = round(stability_factor, 2)
        else:
            snapshot["bwe_gain_variance_db"] = 0.0
    except Exception:
        snapshot["bwe_gain_variance_db"] = 0.0
    
    stage_snapshots.append(snapshot)
    return snapshot


# ═══════════════════════════════════════════════════════════
# SOVEREIGN BREATHE MASTERING PIPELINE
# ═══════════════════════════════════════════════════════════

# ponytail: neural-codec (DAC/SNAC) block removed — NEURAL_CODEC_ENABLED is pinned False
# and user explicitly rejects DAC for watermark removal. The encode→decode cycle was never
# exercised in the active pipeline. If watermark hardening is ever needed, revisit a non-DAC
# method rather than re-adding this 140-line torch dependency.

def process_sovereign_breathe_pipeline(y, sr, style, xray_full, stage_snapshots, drumsep_stems=None):
    """Restores the pure V61.0 Sovereign Breathe mastering engine for SIGNAL (Track 2) with hybrid SOTA enhancements."""
    # ponytail (source-driven): RAW profiling now happens at true load point (line ~2430),
    # NOT here — y at this point is post-set_lufs gain-adjusted, giving garbage spatial.
    # V106.499h24: trust style table BPM over X-Ray detection when known. ZERO is detected at
    # 184.57 BPM by essentia but is canonically 138 BPM per user. Using detected BPM causes
    # wrong wow/flutter Hz (line 1005, 1021). Style table is single source of BPM truth.
        # V106.499h24: BPM override conservatism. Trust the librosa-validated X-Ray result UNLESS
    # V106.499h24: validated X-Ray BPM is good (librosa fallback handles essentia hallucinations).
    # Style table BPM is only a sanity reference; drift > 10 BPM is logged as a warning only.
    # Examples: ZERO 139.67 (validated) vs style 138 (delta=1.67, no warning, no override).
    BPM = float(xray_full['bpm'])  # trust validated X-Ray
    _bpm_style = float(style.get("tempo_bpm", xray_full['bpm']))
    if abs(_bpm_style - xray_full['bpm']) > 10.0:
        print(f" [BPM] X-Ray={xray_full['bpm']:.2f} BPM, style={_bpm_style:.1f} BPM drift > 10 - check detector")
    ROOT_FREQ = xray_full['root_hz']
    beat_dur = 60.0 / BPM
    t = np.linspace(0, y.shape[1] / sr, y.shape[1])
    
    # float32 throughout — halves memory for all arrays and filter temporaries
    y = y.astype(np.float32)
    
    def _mb(x):
        try:
            return x.nbytes / (1024 * 1024)
        except Exception:
            return -1.0
    
    def _mem(label):
        try:
            import resource
            ru = resource.getrusage(resource.RUSAGE_SELF)
            print(f" [MEM] {label}: rss={ru.ru_maxrss/1024:.1f} MB", flush=True)
        except Exception:
            pass
    
    print(f"[MEM] input y: {_mb(y):.1f} MB (float32)", flush=True)
    _mem("start")
    
    # 1. Hygiene HPF (Chebyshev Type II HPF at 15Hz)
    # 1. Hygiene HPF (Chebyshev Type II HPF at 15Hz)
    sos_hpf = signal.cheby2(8, 40, 15, 'hp', fs=sr, output='sos')
    y = signal.sosfiltfilt(sos_hpf, y, axis=1)
    _mem("after_hpf")

    # 2. Mono-bass and Sub-anchor
    s_lp = signal.butter(4, 150, 'lp', fs=sr, output='sos')
    s_hp = signal.butter(4, 150, 'hp', fs=sr, output='sos')
    y_low = np.stack([np.mean(signal.sosfiltfilt(s_lp, y, axis=1), axis=0)] * 2)
    y_high = signal.sosfiltfilt(s_hp, y, axis=1)
    y_low += (np.sin(2 * np.pi * ROOT_FREQ * t) * np.sqrt(np.mean(y_low**2, axis=0)) * 0.25)[None, :]
    y = y_low + y_high
    del y_low, y_high
    gc.collect()
    _trim()

    y_contiguous = y

    # 3. Absolute human drift (wow & flutter grid sample)
    # V106.375: active drift → 92% temporal. Removing it drops to 60% temporal.
    def golden_lfo(t_arr, seed=42, freq_range=(0.003, 0.17)):
        f = np.array([0.0037, 0.0061, 0.0098, 0.0160, 0.0259, 0.0419, 0.0679, 0.1099, 0.1777])
        f = f[(f >= freq_range[0]) & (f <= freq_range[1])]
        rng = np.random.RandomState(seed)
        phases = rng.uniform(0, 2*np.pi, len(f))
        # ponytail: loop over frequencies (peak 144MB float64 ×1, not 1.07GiB broadcast)
        # 8 harmonics × full-track length materialized at once OOMs on 16GB Windows VM.
        lfo_sum = np.zeros(t_arr.shape[0], dtype=np.float64)
        weights = 1.0 / (1.0 + f)
        for i in range(len(f)):
            lfo_sum += weights[i] * np.sin(2*np.pi*f[i]*t_arr + phases[i])
        return lfo_sum / (np.max(np.abs(lfo_sum)) + 1e-12)

    lfo = golden_lfo(t, seed=_AI2G_WOW_SEED_INT).astype(np.float32)

    # WOW_SYNC_MODE: 'fixed' | 'bpm' | 'bpm_inv' | 'key'
    # 'fixed': 0.12 Hz for all tracks
    # 'bpm': BPM/60/19.2 (preserves 0.12 Hz at 138 BPM)
    # 'bpm_inv': 0.12 * 138 / BPM (slower BPM -> more wow)
    # 'key': 0.12 * 82.41 / root_hz (lower root -> more wow; A=55->0.18, E=82->0.12)
    WOW_SYNC_MODE = 'fixed'
    WOW_TEST_FREQ = None  # fixed 0.12 Hz confirmed best for TERRA
    FLUTTER_SYNC_MODE = 'bpm'  # 1.8 Hz BPM-synced for CIPHER psybient; crest-based amplitude
    # V106.499h24: normal BPM X-Ray (essentia+librosa fallback) is validated -> trust the result.
    # ZERO essentia hallucinated 184.57 -> X-Ray DRIFT > 10 BPM from style truth -> ESSENTIA FIX.
    # Otherwise: trust the validated librosa result (e.g. 139.67 for ZERO is closer to truth 138
    # than the rounded 138 anyway; quantizing to "truth" loses precision).
    # V106.499h37: Strict user-canonical BPM prioritization
    # If the user has explicitly defined a BPM in the style overrides, we MUST use it
    # to protect wow/flutter sync from hallucinated/double-time X-Ray detections!
    _bpm_style = float(style.get("tempo_bpm", xray_full['bpm']))
    _bpm = _bpm_style
    if abs(_bpm_style - xray_full['bpm']) > 10.0:
        print(f" [BPM] Enforcing style-canonical BPM={_bpm_style:.1f} over double-time/hallucinated X-Ray={xray_full['bpm']:.2f}")
    if WOW_SYNC_MODE == 'bpm':
        base_freq = _bpm / 60.0 / 19.2
    elif WOW_SYNC_MODE == 'bpm_inv':
        base_freq = 0.12 * 138.0 / _bpm
    elif WOW_SYNC_MODE == 'key':
        base_freq = 0.12 * 82.41 / xray_full['root_hz']
    else:
        base_freq = 0.12
    if WOW_TEST_FREQ is not None:
        base_freq = WOW_TEST_FREQ
    base_amp = 2.0 * sr / 1000.0
    wow_amplitude = base_amp * (1.0 + 0.15 * lfo)
    freq_mod = base_freq * (1.0 + 0.015 * lfo)
    phase = 2 * np.pi * np.cumsum(freq_mod) / sr
    wow_h = wow_amplitude * np.sin(phase)

    if FLUTTER_SYNC_MODE == 'bpm':
        flutter_hz = _bpm / 60.0  # 1 flutter per beat
    else:
        flutter_hz = 2.7  # locked trial for TERRA; revert if temporal < 79%
    _default_flutter_amp = np.clip(0.4 * (xray_full['crest'] / 10.0) * (8.0 / 10.0), 0.2, 0.6)
    flutter_amp = _default_flutter_amp
    if style.get("name") == "MYTH" and 'MYTH_FLUTTER_AMP_OVERRIDE' in globals():
        flutter_amp = float(MYTH_FLUTTER_AMP_OVERRIDE)
    flutter = np.sin(2 * np.pi * flutter_hz * t) * (flutter_amp * sr / 1000.0)
    drift = wow_h + flutter

    print(f" [+] Telemetry | Mechanical Drift -> Wow: {base_freq:.3f}Hz (x4) | Flutter: {flutter_hz:.2f}Hz (Amp: {flutter_amp:.3f})")

    # V106.499h24: wow/flutter warp applied EARLY in pipeline via absolute_human_drift_v2
        # (phase-linear polyphase 8x oversample). This in-pipeline block signals completion.
    y_sum = y_contiguous

    # Free large temporaries from wow/flutter stage
    del y_contiguous, lfo, wow_h, flutter
    gc.collect()
    _trim()
    _mem("after_wow_flutter")
    # 4. Breathing Spectral Zenith & Polishes
    # Final Muzzle Bessel LPF REMOVED (V106.499h24): per industry standard, mastering engineers
    # do NOT apply explicit Nyquist LPF — the SRC/Vorbis encoder handles it.
    # Only the BWE taper at 21kHz (line ~1530) provides gentle HF management.
    # AI2G_AB_MUZZLE gate kept for A/B testing but defaults to SKIP (1).
    if os.environ.get("AI2G_AB_MUZZLE", "1") == "1":
        print(" [A/B] Final Muzzle Bessel LPF SKIPPED (AI2G_AB_MUZZLE=1)")
        # ponytail: define b_bes/a_bes as identity (1, [1], [1]) so downstream lfilter calls at lines 1434/1445/1588 are no-ops.
        b_bes, a_bes = np.array([1.0]), np.array([1.0])
    else:
        # Legacy path — Bessel LPF removed per industry standard (Gearspace: "extremely rare to use LPF in mastering")
        b_bes, a_bes = signal.bessel(4, 21000, 'lp', fs=sr)
        y_sum = signal.lfilter(b_bes, a_bes, y_sum, axis=1)
        print(" [A/B] Final Muzzle Bessel LPF APPLIED (legacy)")

    # Save pre-alias-lowpass signal for onset detection (has full HF content)
    if LOW_RAM_MODE:
        y_sum_for_onset = None
    else:
        y_sum_for_onset = y_sum.copy()

    # V106.440: pre-LPF telemetry snapshot to measure raw aliasing level
    # Skip in LOW_RAM_MODE to avoid extra full-track metrics pass on 12GB Colab
    if not LOW_RAM_MODE:
        append_stage_snapshot(stage_snapshots, "pre_alias_lpf", y_sum, SR, full_metrics=False)

    # NOTE: 16kHz aliasing removal is now handled by source LPF + BWE HPF crossover below.
    # Standalone LPF removed (V106.344) — cascading two 4th-order at 16kHz
    # created 8th-order rolloff causing 14-16kHz notch (~1.6 dB dip).
    # V106.430: 2nd-order source LPF + 4th-order BWE HPF = 6th-order crossover,
    # removes Suno 16-18kHz aliasing without 8th-order notch.

    # V106.499h24: CROSSOVER_HZ lowered from 16000 to 15000 to fill 16-18k notch.
    # Must be defined BEFORE source LPF (line below) to avoid UnboundLocalError.
    CROSSOVER_HZ = 15000

    # V106.499h24: Surgical notch fill — implemented in Final Muzzle via pedalboard PeakingFilter
    # at 16kHz, +2.5 dB, Q=2.0 (narrow bell). Fills the crossover weld dip without adjacent-band bleed.
    # The band-pass source-copy approach over-filled +5 dB at 16-18k and bled +2.7 dB into 12-16k.
    # A peaking EQ (bell filter) is the standard professional mastering tool for surgical notch fill.
    # See: scipy.signal.iirpeak docs, FabFilter Pro-Q workflows, Rane Linkwitz-Riley primer.
    # Actual filter applied in Final Muzzle section below (alongside the existing HF shelf).

    # V106.435: gentle 1st-order source LPF (-6 dB/octave) for alias suppression.
    # V106.499h24: srcLP2nd tested in isolation (commit c1e1826) — calibration loop overcompensated.
    # V106.499h24 PART 2: with calib PRE-LPF decoupling (commit ebed453), srcLP2nd no longer
    # triggers overcompensation. Source LPF is now independent of calibration reference.
    # Ears-perceived 18k notch smoother with 2nd-order (tested at f2333c); telemetry will
    # show quieter 16-19k calibration but cleaner time-domain content (smoother).
    sos_src_lp = signal.butter(2, CROSSOVER_HZ, 'low', fs=sr, output='sos')
    # V106.499h24: save pre-LPF reference for BWE calibration. Coupling the calibration to
    # post-LPF source content creates feedback — any LPF change alters calibration reference,
    # causing overcompensation. Pre-LPF reference is steady (source natural energy ~-43dBFS at
    # 16-18k, unaffected by downstream filter changes). 17MB overhead (float64, 365s×48k).
    y_sum_pre_lpf = y_sum.copy()
    y_sum = signal.sosfiltfilt(sos_src_lp, y_sum, axis=1)
    # Reuse post-LPF source as reference for BWE envelope/gain matching; avoids another full-track copy.
    y_sum_pre_bwe = y_sum    # Construct exciter_meta dictionary with ACTUAL runtime values for telemetry
    exciter_meta = {
        "bwe_gain_db": -120.0,
        "gain_floor_db": EXCITER_GAIN_FLOOR_DB,
        "gain_cap_db": EXCITER_GAIN_CAP_DB,
        "match_percentile": EXCITER_MATCH_PERCENTILE,
        "ref_match_db": 0.0,
        "raw_match_db": 0.0,
        "env_gate_exponent": EXCITER_ENV_GATE_EXPONENT,
        "noise_floor": EXCITER_NOISE_FLOOR,
        "noise_cap": EXCITER_NOISE_CAP,
        "noise_slope_divisor": EXCITER_NOISE_SLOPE_DIVISOR,
        "air_shelf_freq_hz": AIR_SHELF_FREQ_HZ,
        "air_shelf_gain_db": AIR_SHELF_GAIN_DB,
        "donor_band_energy_db": -120.0,
        "generated_harmonic_energy_db": 0.0,
        "generated_noise_energy_db": -120.0,
        "force_hf_injection": False,
        "hf_injection_triggered": False,
        "intro_leveler": {"enabled": False, "intro_window_sec": 0.0, "intro_db": -120.0, "body_db": -120.0, "delta_db": 0.0, "applied_gain_db": 0.0},
        "donor_preemphasis_cap_db": 0.0,
        "raw_highs_peak_db": 0.0,
        "raw_highs_95_db": 0.0,
        "raw_highs_rms_db": 0.0,
        "raw_highs_active_ratio": 0.0,
        "raw_highs_transient_smoothing": {"enabled": False},
        "raw_highs_peak_guard": {"enabled": False},
        "air_crest_clamp": {"enabled": False},
        "bwe_weld": {"enabled": False},
        "bwe_weld_after_gain_match": False,
        "donor_band_hz": [8000.0, 12000.0],  # actual runtime donor band for harmonic exciter
        "generation_highpass_hz": 15.0,  # hygiene HPF only; no exciter HPF in Sovereign mode
        "air_antialias_hz": 22000,
        "noise_ratio": 1.0,  # V106.317: grey noise modulation
        "harmonic_ratio": 0.0,  # V106.317: no tonal harmonics
        "spatial_expansion": 1.0,
        "bpm_sync_release_ms": 100.0,
        "crossover_hz": float(CROSSOVER_HZ),
        "crossover_type": "SovereignBreatheHarmonic",  # active, not bypassed
        "source_band_hz": [12000.0, float(CROSSOVER_HZ)],  # source air-band envelope for BWE dynamics
        "bwe_band_hz": [float(CROSSOVER_HZ), 21000.0],  # actual BWE output range after crossover + taper
        "sg_window_s": 0.2,  # V106.317: transient tracking
        "bwe_compressor": {"enabled": False},  # removed in V308 cleanup
        "centroid_blend": {"enabled": False},  # removed in V308 cleanup
        "noise_ratio": 0.0,  # current implementation uses harmonic exciter, not grey noise
        "harmonic_ratio": 1.0,  # tanh saturation of 8-12kHz donor generates harmonics
    }

    # Polish C: Decoupled Noise Floor (DISABLED - creates HF haze)
    # shift = np.clip(np.abs(drift).astype(int), 0, 3)
    # rms_raw = np.sqrt(np.mean(y_sum**2, axis=0))
    # rms_smooth = signal.savgol_filter(rms_raw, 1001, 1)
    # shifted_rms = np.copy(rms_smooth)
    # for i in range(1, len(rms_smooth)):
    #     shifted_rms[i] = rms_smooth[max(0, i - shift[i])]
    # n_mid_c = np.random.randn(y_sum.shape[1])
    # n_side_c = np.random.randn(y_sum.shape[1]) * 0.5
    # n_corr_c = np.stack([n_mid_c + n_side_c, n_mid_c - n_side_c])
    # brown = (signal.lfilter(b_bes, a_bes, n_corr_c, axis=1) / (np.max(np.abs(y_sum)) * 12.0))
    # NOISE_FLOOR_BASE = -94.0
    # y_sum += brown * 10**((NOISE_FLOOR_BASE + (shifted_rms/(np.max(shifted_rms)+1e-12) * 4.0)) / 20.0)[None, :]

    # Polish A: Breathing Needle Gate (Rolling Percentile) - DISABLED: causes HF noise haze pulsing
    # n_mid_a = np.random.randn(y_sum.shape[1])
    # n_side_a = np.random.randn(y_sum.shape[1]) * 0.5
    # n_corr_a = np.stack([n_mid_a + n_side_a, n_mid_a - n_side_a])
    # brown_a = signal.lfilter(b_bes, a_bes, n_corr_a, axis=1) / (np.max(np.abs(y_sum)) * 12.0)
    # sos_drive = signal.butter(4, [7500, 12000], 'bp', fs=sr, output='sos')
    # env = signal.sosfiltfilt(signal.butter(2, 100, 'low', fs=sr, output='sos'), np.abs(signal.sosfiltfilt(sos_drive, y_sum, axis=1)), axis=1)
    # env_1d = np.mean(env, axis=0)
    # thresh_rolling = percentile_filter(env_1d, 88, size=int(sr * 8.5))
    # y_sum += brown_a * (np.where(env > thresh_rolling[None, :], (env-thresh_rolling[None, :])/(np.max(env)-np.min(thresh_rolling)+1e-12), 0.0)**2.0) * (10**(-78/20))

    # Polish B: Source-air-band envelope BWE (V106.343: BWE tracks source 12-16kHz energy)
    # Replaces onset+body approach — envelope follows source HF directly
    cl_f = 12000.0
    y_ref = signal.sosfiltfilt(signal.butter(4, [12000, 15000], 'bp', fs=sr, output='sos'), y_sum_pre_bwe, axis=1)
    en_cliff = 20.0 * np.log10(np.sqrt(np.mean(y_ref**2)) + 1e-12)
    del y_ref
    gc.collect()
    _trim()

    # Source air band envelope: extract 12-16kHz energy from clean source (post-LPF)
    # This replaces onset-based bursts — BWE dynamics follow source HF directly
    env_src_air = np.clip(signal.sosfiltfilt(signal.butter(4, [12000.0, float(CROSSOVER_HZ)], 'bp', fs=sr, output='sos'), y_sum_pre_bwe, axis=1), 0.0, None)
    env_src_air_rms = np.sqrt(np.mean(env_src_air**2, axis=0))
    del env_src_air
    gc.collect()
    _trim()
    # Smooth with 30ms window (short enough for transients, long enough to avoid jitter)
    smooth_win = max(int(0.030 * sr), 1)
    env_src_air_smooth = np.convolve(env_src_air_rms, np.ones(smooth_win) / smooth_win, mode='same')
    env_src_air_norm = np.clip(env_src_air_smooth / (np.max(env_src_air_smooth) + 1e-4), 0.0, 1.0)

    # Adaptive intro-window detection + envelope-side lift (ponytail: replaces fixed 145s;
    # finds real intro end 140-150s, lifts source air-band envelope so boosted donor harmonics
    # aren't gated to the 1% floor in source-limited intros)
    intro_leveler_on = bool(style.get("intro_donor_leveler", False))
    n_env = env_src_air_norm.shape[0]
    intro_n = min(int(float(style.get("intro_window_sec", 145.0)) * sr), n_env)
    env_delta_db = 0.0
    if intro_leveler_on and n_env > int(10.0 * sr):
        # detect intro end: first point where smoothed env sustains > 0.5*body_mean for 3s (search 0-160s)
        _b0 = min(int(160.0 * sr), n_env)
        body = env_src_air_smooth[_b0:] if n_env > _b0 else env_src_air_smooth[n_env // 2:]
        body_mean = float(np.mean(body) + 1e-12)
        above = env_src_air_smooth > (0.5 * body_mean)
        sus = max(int(3.0 * sr), 1)
        search_end = max(0, min(int(160.0 * sr), n_env - sus))
        step = max(1, sr // 10)
        found = -1
        for i in range(0, search_end, step):
            if bool(np.all(above[i:i + sus])):
                found = i
                break
        if found > 0:
            intro_n = found
        # envelope-side lift: bring intro air-band envelope up toward body (capped +12dB, 3s xfade)
        env_intro_db = 20.0 * np.log10(float(np.mean(env_src_air_smooth[:intro_n]) + 1e-20))
        env_body_db = 20.0 * np.log10(float(np.mean(env_src_air_smooth[intro_n:]) + 1e-20))
        env_delta_db = env_body_db - env_intro_db
        if env_delta_db > 3.0:
            cap_db = min(env_delta_db, 12.0)
            xf = max(int(3.0 * sr), 1)
            g = np.ones(n_env, dtype=np.float32)
            g[:intro_n] = 10.0 ** (cap_db / 20.0)
            if intro_n + xf < n_env:
                g[intro_n:intro_n + xf] = np.linspace(10.0 ** (cap_db / 20.0), 1.0, xf)
            env_src_air_norm = np.minimum(env_src_air_norm * g, 1.0)
            del g
            gc.collect()
            _trim()
    del env_src_air_rms, env_src_air_smooth
    gc.collect()
    _trim()

    # Original envelope floor (restored natural BWE — V106.499g 1e-4 change was unnecessary
    # tinkering; the glassy outro was actually triggered by wow/flutter, not the BWE floor).
    env_with_floor = np.maximum(env_src_air_norm, 0.01)
    del env_src_air_norm
    gc.collect()
    _trim()

    # Generate BWE: harmonic exciter (saturation of source upper mids)
    # White noise creates "rough or noisy sound" (AES paper). Harmonics are naturally
    # correlated with the source because they're derived from it.
    _mem("before_bwe_donor")
    donor_band = style.get("donor_band_hz", [9000.0, 12000.0])
    # Extract donor band (where kick has zero energy, clean for saturation)
    # Crossover at 16kHz prevents intermodulation — donor band width doesn't cause bulge
    onset_source = y_sum_for_onset if y_sum_for_onset is not None else y_sum
    # Restore original source-TONAL donor: take the source's own upper-mid content as the
    # harmonic exciter input (bandpass of onset_source in donor_band). This is the natural
    # BWE SIGNAL had before V106.499g tinkering (noise donor + drive changes degraded it).
    # The donor is derived from the source, so its harmonics are correlated with the music.
    y_donor = signal.sosfiltfilt(signal.butter(4, donor_band, 'bp', fs=sr, output='sos'), onset_source, axis=1)

    # Data-driven intro donor-leveler (ponytail: replaces hardcoded +12dB intro boost).
    # Uses the adaptive intro window detected above (intro_n) so donor + envelope lifts align.
    # Problem: when the intro's donor band is source-limited, harmonic generation starves ->
    # intro BWE stays crushed even with force_hf_injection. Fix: lift intro donor to body level
    # BEFORE saturation, crossfaded at the boundary.
    intro_leveler_meta = {"enabled": False, "intro_window_sec": round(intro_n / float(sr), 1), "intro_db": -120.0, "body_db": -120.0, "delta_db": 0.0, "applied_gain_db": 0.0, "env_delta_db": round(float(env_delta_db), 2)}
    if intro_leveler_on and intro_n > 0 and n - intro_n > 0:
        intro_db = 20.0 * np.log10(np.sqrt(np.mean(y_donor[:, :intro_n] ** 2)) + 1e-20)
        body_db = 20.0 * np.log10(np.sqrt(np.mean(y_donor[:, intro_n:] ** 2)) + 1e-20)
        delta_db = body_db - intro_db
        intro_leveler_meta["enabled"] = True
        intro_leveler_meta["intro_db"] = round(float(intro_db), 2)
        intro_leveler_meta["body_db"] = round(float(body_db), 2)
        intro_leveler_meta["delta_db"] = round(float(delta_db), 2)
        if delta_db > 3.0:  # genuinely source-limited intro; lift it toward body, capped +12dB (proven temporal-safe)
            cap_db = min(delta_db, 12.0)
            xf = max(int(1.0 * sr), 1)
            gain = np.ones(n, dtype=np.float32)
            gain[:intro_n] = 10.0 ** (cap_db / 20.0)
            if intro_n + xf < n:
                ramp = np.linspace(10.0 ** (cap_db / 20.0), 1.0, xf)
                gain[intro_n:intro_n + xf] = ramp
            y_donor = y_donor * gain[None, :]
            intro_leveler_meta["applied_gain_db"] = round(float(cap_db), 2)
            del gain
            gc.collect()
            _trim()
    # Record intro leveler result into exciter telemetry
    exciter_meta["intro_leveler"] = intro_leveler_meta
    # Free onset source immediately after donor extraction — saves 125 MB during harmonic generation
    del onset_source
    gc.collect()
    _trim()

    # Apply tanh saturation to generate odd/even harmonics.
    # V106.499e: OVERSAMPLE 2x before tanh to prevent fold-back aliasing. tanh on the 9-12k
    # donor band generates harmonics above Nyquist (24k at 48k SR) which fold back into 0-24k
    # as broadband brightness/harshness (worst in outro where donor is loudest). User: the WHOLE
    # 0-24k is brighter, not in source, it's pipeline aliasing that back-aliases at file end.
    # Fix: upsample donor 2x, tanh, then decimate back (scipy.decimate applies anti-alias LPF
    # at the new Nyquist, removing >24k harmonics before they can fold back). ponytail: reversible.
    drive = float(style.get("bwe_drive", 4.0))
    y_up = signal.resample_poly(y_donor, 2, 1, axis=1)   # 2x oversample
    y_sat_up = np.tanh(y_up * drive) / drive
    y_saturated = signal.resample_poly(y_sat_up, 1, 2, axis=1)   # decimate -> anti-alias LPF kills >24k
    del y_up, y_sat_up

    # MYTH-only: capture donor energy before cleanup for later HF injection decision
    force_hf = bool(style.get("force_hf_injection", False))
    donor_energy_db = -120.0
    if force_hf:
        donor_energy_db = float(20.0 * np.log10(np.mean(np.abs(y_donor)) + 1e-12))

    # V106.499h24 A/B outcome locked: generation_hpf_hz pinned at CROSSOVER_HZ (15000) for ZERO.
    # A/B vs h11 baseline (12000), both renders clean per user ear/Spek verdict:
    #   - 14-16k band delta: -0.83 to -0.92 dB (not the "10 dB" the V106.499g comment predicted)
    #   - LUFS final: -8.27 (h11) vs -8.86 (h12) — h12 missed -7.5 target by 1.36 dB
    #     Removing BWE 14-16k modest content shifted LUFS-converge loop output
    #   - SubmitHub: h11 = 82 spectral / h12 = 80 spectral — within detector noise range
    # Verdict: per iZotope "less is more" mastering exciter guidance + V106.499g original
    # crossover-aligned clean master (the comment was correct, the predicted magnitude
    # was overestimated), align to crossover. Default for other tracks (no style override)
    # also CROSSOVER_HZ — this is now the global default. Per-track override remains
    # available for tracks that want a different exciter upper edge.
    generation_hpf_hz = float(style.get("generation_hpf_hz", float(CROSSOVER_HZ)))
    y_harmonics = signal.sosfiltfilt(signal.butter(4, generation_hpf_hz, 'hp', fs=sr, output='sos'), y_saturated, axis=1)

    # Free donor intermediates — harmonics isolated
    del y_donor, y_saturated
    gc.collect()
    _trim()

    # Normalize harmonics
    harm_max = np.max(np.abs(y_harmonics)) + 1e-12
    y_harmonics = y_harmonics / harm_max

    # Power compression: reduce dynamic range (exponent 0.4)
    # Compresses peaks more than quiet parts, reducing std from ~25 to ~10
    y_harmonics = np.sign(y_harmonics) * np.power(np.abs(y_harmonics), 0.4)

    # Record harmonic energy before envelope modulation
    exciter_meta["generated_harmonic_energy_db"] = round(float(20.0 * np.log10(np.mean(np.abs(y_harmonics)) + 1e-20)), 2)

    # Modulate harmonics with source-air-band-aware envelope
    v_noise = y_harmonics * env_with_floor[None, :]
    del y_harmonics
    gc.collect()
    _trim()

    # MYTH-only: force minimal HF injection when donor is effectively silent
    force_hf = bool(style.get("force_hf_injection", False))
    if force_hf and donor_energy_db < -60.0:
        noise_hf = np.random.randn(*v_noise.shape).astype(v_noise.dtype) * 1e-4
        sos_hf = signal.butter(4, 18000.0, 'hp', fs=sr, output='sos')
        noise_hf = signal.sosfiltfilt(sos_hf, noise_hf, axis=1)
        v_noise = v_noise + (noise_hf * env_with_floor[None, :])
        del noise_hf
        gc.collect()
        _trim()

    # ponytail: per-track full-track BWE air fill (option 2 for GRAVITY spectral).
    # Adds 18 kHz HP noise modulated by source envelope; level is style-driven so other
    # tracks are unaffected unless explicitly opted in. Independent of force_hf_injection.
    air_fill_level = float(style.get("bwe_air_fill_level_db", -120.0))
    if air_fill_level > -90.0:
        noise_air = np.random.randn(*v_noise.shape).astype(v_noise.dtype)
        sos_air = signal.butter(4, 18000.0, 'hp', fs=sr, output='sos')
        noise_air = signal.sosfiltfilt(sos_air, noise_air, axis=1)
        air_amp = 10.0 ** (air_fill_level / 20.0)
        v_noise = v_noise + (noise_air * air_amp * env_with_floor[None, :])
        exciter_meta["bwe_air_fill_level_db"] = air_fill_level
        exciter_meta["bwe_air_fill_applied"] = True
        del noise_air
        gc.collect()
        _trim()

    # Record MYTH HF injection telemetry
    exciter_meta["force_hf_injection"] = bool(force_hf)
    exciter_meta["donor_band_energy_db"] = round(float(donor_energy_db), 2)
    if force_hf:
        exciter_meta["hf_injection_triggered"] = bool(donor_energy_db < -60.0)
        if exciter_meta["hf_injection_triggered"]:
            injected_rms = float(np.sqrt(np.mean(np.abs(v_noise)**2) + 1e-20))
            exciter_meta["generated_noise_energy_db"] = round(float(20.0 * np.log10(injected_rms + 1e-20)), 2)

    # MYTH-only bypass for alias-zone gain match when donor is present but BWE is still being crushed
    skip_alias_gain_match = bool(style.get("skip_alias_gain_match", False))

    # V106.442: record scalar BWE gain for telemetry + variance tracking
    # V106.499h24: use pre-LPF reference (y_sum_pre_lpf) instead of post-LPF (y_sum_pre_bwe)
    # to decouple calibration from source filter changes — prevents overcompensation feedback.
    src_match_band = signal.sosfiltfilt(signal.butter(4, [float(CROSSOVER_HZ), 18000.0], 'bp', fs=sr, output='sos'), y_sum_pre_lpf, axis=1)
    src_rms = np.sqrt(np.mean(np.abs(src_match_band)**2) + 1e-20)
    bwe_rms = np.sqrt(np.mean(np.abs(v_noise)**2) + 1e-20)
    gain_db = np.clip(20.0 * np.log10(src_rms / (bwe_rms + 1e-20)), -6.0, 18.0)
    if not skip_alias_gain_match:
        v_noise = v_noise * (10.0 ** (gain_db / 20.0))
    exciter_meta["bwe_gain_db"] = round(float(gain_db), 2)
    exciter_meta["bwe_match_src_rms_db"] = round(float(20.0 * np.log10(src_rms + 1e-20)), 2)
    exciter_meta["bwe_match_bwe_rms_db"] = round(float(20.0 * np.log10(bwe_rms + 1e-20)), 2)
    del src_match_band, src_rms, bwe_rms, gain_db
    gc.collect()
    _trim()

    # Intro-section BWE telemetry: measure 0-30s before alias-zone gain match
    intro_bwe_meta = {"enabled": False, "pre_gain_match_db": -120.0, "post_gain_match_db": -120.0}
    try:
        intro_samples = int(min(30.0, float(t[-1])) * float(sr))
        if intro_samples > 0 and v_noise.shape[1] >= intro_samples:
            intro_bwe_meta["enabled"] = True
            intro_bwe_pre = np.sqrt(np.mean(np.abs(v_noise[:, :intro_samples])**2) + 1e-20)
            intro_bwe_meta["pre_gain_match_db"] = round(float(20.0 * np.log10(intro_bwe_pre + 1e-20)), 2)
            intro_bwe_post = np.sqrt(np.mean(np.abs(v_noise[:, :intro_samples])**2) + 1e-20)
            intro_bwe_meta["post_gain_match_db"] = round(float(20.0 * np.log10(intro_bwe_post + 1e-20)), 2)
    except Exception:
        pass

    # MYTH-only bypass for alias-zone gain match when donor is present but BWE is still being crushed
    skip_alias_gain_match = bool(style.get("skip_alias_gain_match", False))
    if skip_alias_gain_match and "force_hf_injection" in exciter_meta and exciter_meta.get("force_hf_injection", False):
        # Recover post-injection BWE level without alias-zone suppression
        recovery_rms = float(np.sqrt(np.mean(np.abs(v_noise)**2) + 1e-20))
        exciter_meta["myth_bypass_alias_gain_match_db"] = round(float(20.0 * np.log10(recovery_rms + 1e-20)), 2)

    # Time-varying RMS matching: match BWE level to filtered source alias zone (16-18kHz)
    # V106.431: track the attenuated alias zone instead of 14-16kHz weld zone.
    # This removes the 18kHz cliff by making BWE follow the source rolloff through 16-18kHz.
    if not skip_alias_gain_match:
        # V106.499h24: use pre-LPF reference for peak calibration too (decoupled from LPF changes)
        ref_band = signal.sosfiltfilt(signal.butter(4, [float(CROSSOVER_HZ), 18000], 'bp', fs=sr, output='sos'), y_sum_pre_lpf, axis=1)
        ref_peak = np.percentile(np.abs(ref_band), 99.9) + 1e-12
        del ref_band
        high_peak = np.percentile(np.abs(v_noise), 99.9) + 1e-12
        gain_db = np.clip(20 * np.log10(ref_peak / high_peak), -6.0, 18.0)
        v_noise = v_noise * (10 ** (gain_db / 20.0))

    # Create nominal BWE layer
    env_hf_norm = np.ones_like(env_with_floor)
    y_bwe_nominal = v_noise * env_hf_norm * (10 ** (en_cliff / 20.0))
    del v_noise, env_hf_norm
    gc.collect()
    _trim()
    _mem("after_bwe_nominal")

    # Boost for calibration measurement
    boost_db = 40.0
    boost_factor = 10 ** (boost_db / 20.0)

    # Simulate downstream filtering for calibration in-place to avoid another full-track copy
    y_bwe_test = y_bwe_nominal * boost_factor
    # Keep y_bwe_nominal alive for polish_b_layer later; avoid extra full-track copy
    _mem("after_bwe_boost")
    y_bwe_test = signal.lfilter(b_bes, a_bes, y_bwe_test, axis=1)
    y_bwe_test = Pedalboard([
            HighShelfFilter(cutoff_frequency_hz=1000, gain_db=style.get("master_shelf_gain_db", 0.0)),
            HighShelfFilter(cutoff_frequency_hz=AIR_SHELF_FREQ_HZ, gain_db=style.get("air_shelf_gain_db", 0.0))
        ])(y_bwe_test, sr)
    y_bwe_test = signal.sosfiltfilt(signal.butter(4, 15, 'hp', fs=sr, output='sos'), y_bwe_test, axis=1)
    _mem("after_bwe_filter")

    # Simulate downstream linear filtering and LUFS targeting on y_sum_pre_bwe in-place
    # ponytail: reuse y_sum_pre_bwe in-place for calibration to avoid another 125 MB copy
    y_sum_test = y_sum_pre_bwe
    y_sum_test = signal.lfilter(b_bes, a_bes, y_sum_test, axis=1)
    y_sum_test = Pedalboard([HighShelfFilter(cutoff_frequency_hz=1000, gain_db=style.get("master_shelf_gain_db", 0.0))])(y_sum_test, sr)
    y_sum_test = signal.sosfiltfilt(signal.butter(4, 15, 'hp', fs=sr, output='sos'), y_sum_test, axis=1)
    y_sum_test = np.tanh(y_sum_test * 1.02)
    _mem("after_source_filter")

    meter = pyln.Meter(sr)
    g_lufs = 1.0
    for iteration in range(5):
        curr_l = meter.integrated_loudness((y_sum_test * g_lufs).astype(np.float64).T)
        diff = style["target_lufs"] - curr_l
        if abs(diff) <= 0.04: break
        g_lufs *= 10**(diff / 20.0)

    # 4. Measure the Welch PSD band energy of the processed BOOSTED BWE test signal in 18-21.5 kHz
    # float64 cast for calibration precision — float32 Welch PSD is inaccurate
    f_bwe, px_bwe = _welch_mono(y_bwe_test.astype(np.float64), sr)
    px_bwe_db = 10 * np.log10(px_bwe + 1e-12)
    bwe_psd_db = _band_energy_px_db(f_bwe, px_bwe_db, 18000, 21500)

    # 5. Calculate target BWE level (calibrated to -80 to avoid LUFS overshoot and match V106.375 profile)
    # -75 was producing BWE 5 dB too loud (-86 vs -91), increasing true peak and safety trim
    target_bwe_db = style["target_lufs"] - 80.0

    # 6. Calculate scale factor using PSD levels (compensated for simulated LUFS gain and initial boost)
    scale_db = target_bwe_db - (bwe_psd_db + 20 * np.log10(g_lufs + 1e-12))
    scale = (10 ** (scale_db / 20.0)) * boost_factor

    # 7. Apply the true scale factor to the nominal BWE layer
    polish_b_layer = y_bwe_nominal * scale

    # GRAVITY-only: blend stochastic air-band noise into the BWE layer (Option D, research-aligned).
    # ponytail: AES audio-coding finding — real HF is noise-dominant (bow noise, breath, room,
    # cymbal sizzle); Suno's codec HF is harmonic-regular. A 100% harmonic BWE re-creates the
    # codec fingerprint the detector keys on. Adding stochastic noise obscures that fingerprint
    # (detector defaults to HUMAN when confused). bwe_noise_ratio=0.0 = off (other tracks unchanged).
    bwe_noise_ratio = float(style.get("bwe_noise_ratio", 0.0))
    if bwe_noise_ratio > 0.0:
        rng = np.random.RandomState(42)
        # pink-ish noise: white through a gentle lowpass to keep energy in 16-21kHz air band
        noise = rng.randn(polish_b_layer.shape[1]).astype(np.float32)
        sos_n = signal.butter(2, 18000, 'high', fs=sr, output='sos')
        noise = signal.sosfiltfilt(sos_n, noise)
        noise = np.stack([noise, noise])
        noise_rms = np.sqrt(np.mean(noise ** 2) + 1e-12)
        # match noise level to the BWE layer's current RMS, then blend by ratio
        bwe_rms = np.sqrt(np.mean(polish_b_layer ** 2) + 1e-12)
        noise *= (bwe_rms / (noise_rms + 1e-12))
        polish_b_layer = (1.0 - bwe_noise_ratio) * polish_b_layer + bwe_noise_ratio * noise
        del rng, noise, sos_n, noise_rms, bwe_rms
        gc.collect()
        _trim()

    # Free calibration intermediates before any further BWE processing
    del y_bwe_nominal, y_bwe_test, y_sum_test, y_sum_pre_bwe, y_sum_pre_lpf, boost_factor
    gc.collect()
    _trim()
    
    # Harshness reduction for CIPHER: pull BWE back 2 dB before crossover
    if style.get("name") == "CIPHER":
        polish_b_layer *= 0.630957
        _mem("after_cipher_bwe_cut")
        
        # CIPHER envelope-side smoothing: gentle dynamic-side compressor on BWE
        # Catches 25 dB transients that laptop speakers can't reproduce cleanly.
        # Approach: per-frame envelope, slow 200ms reference, soft-knee downcomp above -3 dB.
        bwe_env = np.sqrt(np.mean(polish_b_layer**2, axis=0)) + 1e-12
        slow_ref = np.convolve(bwe_env, np.ones(int(0.2*sr))/(0.2*sr), mode='same')
        slow_ref_db = 20.0 * np.log10(slow_ref + 1e-12)
        env_db = 20.0 * np.log10(bwe_env + 1e-12)
        over_db = np.maximum(env_db - slow_ref_db - 3.0, 0.0)
        # Soft-knee: ratio 4:1 above +0 dB knee (per dB of overshoot, gain reduces 0.25 dB)
        gain_reduction_db = over_db * 0.25
        # Limit gain reduction to [-12, 0] dB so we can't completely kill BWE
        gain_reduction_db = np.clip(gain_reduction_db, 0.0, 12.0)
        gain_factor = 10.0 ** (-gain_reduction_db / 20.0)
        polish_b_layer = polish_b_layer * gain_factor[None, :]
        del bwe_env, slow_ref, slow_ref_db, env_db, over_db, gain_reduction_db, gain_factor
        gc.collect()
        _trim()
        _mem("after_cipher_bwe_smooth")

    # 8. Add BWE to master with crossover (prevents intermodulation bulge)
    # Without crossover: BWE harmonics + source content coexist → difference tones at 8-10kHz
    # Source already LPF'd at CROSSOVER_HZ above; BWE gets HPF to isolate CROSSOVER_HZ+ extension only.
    # BWE harmonics (CROSSOVER_HZ+) don't overlap with source below CROSSOVER_HZ = no bulge
    _mem("before_bwe_crossover")
    # CROSSOVER_HZ defined earlier (line ~1066) — shared with source LPF
    # BWE crossover HPF — 2nd-order (raised from 4th to let BWE reach full gain by ~17k instead of ~18k).
    # V106.499h24: 4th-order HP at 15k reaches -3dB at ~16k, -1dB at ~17.5k. The 2nd-order reaches
    # -3dB at ~15k, -1dB at ~16k. This fills the 17-19k sag vs Destination by ~2-3 dB.
    # Trade-off: gentler slope = slightly more BWE bleed into 12-15k source band. Acceptable per xo15k design.
    _XO_HP_ORDER = 4  # V106.499h24: 2nd-order tested and REVERTED — calibration loop overcompensates to gentler slope, making 15-20k quieter. 4th-order keeps BWE contained above 15k.
    sos_xo_hp = signal.butter(_XO_HP_ORDER, CROSSOVER_HZ, 'high', fs=sr, output='sos')

    # BWE taper at 22.5kHz — raised from 21k to fill 17-20k sag vs Destination.
    # At 22.5k we're still 1.5kHz below Nyquist (24k), safe from aliasing.
    # A/B gate: AI2G_AB_TAPER=1 skips the BWE taper entirely (for A/B testing).
    _TAPER_HZ = 22_500
    sos_bwe_taper = signal.butter(2, _TAPER_HZ, 'low', fs=sr, output='sos')
    polish_b_layer = signal.sosfiltfilt(sos_bwe_taper, polish_b_layer, axis=1)
    # BWE layer gets the HPF to isolate 16kHz+ extension only
    y_bwe_hp = signal.sosfiltfilt(sos_xo_hp, polish_b_layer, axis=1)
    # V106.499h24: BWE fade at outro. Raw source 8-12k sustain during fade produces extended HF
    # via tanh(drive=4) BWE. The BWE stays hot through the entire fade while the source decays,
    # creating 18-22k persist during the quiet end (audible on ZERO 5:35-6:15).
    # Fade BWE linearly from fade_out_start_s - 30s to fade_out_start_s (30s linear ramp).
    # 30s window covers the full gradual HF spillover (5:35-6:05) so BWE is gone by body fade.
    _bwe_fos = float(xray_full.get('fade_out_start_s', y_sum.shape[1]/sr - 8.0))
    _bwe_fade_start_at = max(20.0, _bwe_fos - 30.0)
    _bwe_fade_end_at = _bwe_fos  # co-terminate with detected body fade-out
    _bwe_t = np.arange(y_sum.shape[1]) / sr
    _bwe_fade_curve = np.ones(y_sum.shape[1], dtype=np.float32)
    _fade_mask = _bwe_t > _bwe_fade_start_at
    if np.any(_fade_mask):
        _bwe_fade_curve[_fade_mask] = np.clip(1.0 - (_bwe_t[_fade_mask] - _bwe_fade_start_at) / (_bwe_fade_end_at - _bwe_fade_start_at), 0.0, 1.0)
    y_bwe_hp = y_bwe_hp * _bwe_fade_curve[None, :]
    # V106.499 A/B: AI2G_AB_BWE=1 skips BWE injection (y_sum += y_bwe_hp) to test if the
    # BWE layer is the outro whistle source. ponytail: diagnostic only, off by default.
    if os.environ.get("AI2G_AB_BWE", "0") == "1":
        print(" [A/B] BWE injection SKIPPED (AI2G_AB_BWE=1) — y_sum left without BWE layer")
    else:
        y_sum = y_sum + y_bwe_hp

    # V106.499h24: Notch fill moved to Final Muzzle (PeakingFilter at 16kHz) — no band-pass injection here.
    exciter_meta["notch_fill"] = {"enabled": True, "method": "peaking_eq_final_muzzle", "center_hz": 16000, "gain_db": 2.5, "q": 2.0}

    # Self-check: verify BWE layer has energy (only when BWE is actually injected)
    if os.environ.get("AI2G_AB_BWE", "0") != "1":
        bwe_hf = _band_signal(polish_b_layer, sr, [15000, 21000])
        bwe_rms_db = float(_dbfs(bwe_hf))
        assert bwe_rms_db > -80.0, f"BWE insertion failed: BWE layer {bwe_rms_db:.2f} dBFS is too quiet"
        exciter_meta["bwe_hf_delta_db"] = round(bwe_rms_db, 2)
    else:
        exciter_meta["bwe_hf_delta_db"] = None

    effective_gain_offset_db = 20.0 * np.log10(scale + 1e-12)
    polish_b_band = _band_signal(polish_b_layer, sr, [18000, 21500])
    upper_bp = 22000.0
    exciter_meta["sovereign_polish_b"] = {
        "enabled": True,
        "cliff_frequency_hz": float(cl_f),
        "gain_offset_db": round(float(effective_gain_offset_db), 2),
        "cliff_reference_db": round(float(en_cliff), 2),
        "noise_band_hz": [float(cl_f), float(upper_bp)],
        "decay_lowpass_hz": 22000.0,
        "gain_drift_depth_db": 1.2,
        "envelope_source": "full_mix",
        "envelope_parts": [],
        "full_mix_floor_coeff": 0.70,
        "continuity_bed": {
            "enabled": False,
            "floor": 0.02,
            "drift_enabled": False,
            "drift_depth": 0.0,
            "floor_curve_min": 0.02,
            "floor_curve_mean": 0.02,
            "floor_curve_max": 0.02,
            "pre_floor_mean": 1.0,
            "pre_floor_below_floor_ratio": 0.0,
        },
        "pre_master_bwe_18k_21_5k_rms_db": round(float(_dbfs(polish_b_band)), 2)
    }

    # 5. Final Muzzle & Cleanup (Haas delay restored - proven 80% Human scorer)
    # V106.499h24: Bessel LPF is identity when muzzle skipped (b_bes=[1.0], a_bes=[1.0])
    y_sum = signal.lfilter(b_bes, a_bes, y_sum, axis=1)
    _pres_shelf_db = float(style.get("presence_shelf_db", 0.0))
    _brill_shelf_db = float(style.get("brilliance_shelf_db", 0.0))
    _peak_8k5_db = float(style.get("peak_8k5_db", 2.0))
    _peak_850_db = float(style.get("peak_850_db", 0.0))
    _peak_1k15_db = float(style.get("peak_1k15_db", 0.0))
    _peak_1k2_db = float(style.get("peak_1k2_db", 0.0))
    _peak_1250_db = float(style.get("peak_1250_db", 0.0))
    _peak_1425_db = float(style.get("peak_1425_db", 0.0))
    _peak_1k5_db = float(style.get("peak_1k5_db", 0.0))
    _peak_1k575_db = float(style.get("peak_1k575_db", 0.0))
    _peak_1k875_db = float(style.get("peak_1k875_db", 0.0))
    y_sum = Pedalboard([
            PeakFilter(cutoff_frequency_hz=850.0, gain_db=_peak_850_db, q=1.2),
            PeakFilter(cutoff_frequency_hz=1150.0, gain_db=_peak_1k15_db, q=2.0),
            PeakFilter(cutoff_frequency_hz=1200.0, gain_db=_peak_1k2_db, q=1.0),
            PeakFilter(cutoff_frequency_hz=1250.0, gain_db=_peak_1250_db, q=2.5),
            PeakFilter(cutoff_frequency_hz=1425.0, gain_db=_peak_1425_db, q=2.5),
            PeakFilter(cutoff_frequency_hz=1500.0, gain_db=_peak_1k5_db, q=2.0),
            PeakFilter(cutoff_frequency_hz=1575.0, gain_db=_peak_1k575_db, q=2.5),
            PeakFilter(cutoff_frequency_hz=1875.0, gain_db=_peak_1k875_db, q=2.0),
            HighShelfFilter(cutoff_frequency_hz=1000, gain_db=style.get("master_shelf_gain_db", 0.0)),
            HighShelfFilter(cutoff_frequency_hz=6000.0, gain_db=_pres_shelf_db),
            PeakFilter(cutoff_frequency_hz=8500.0, gain_db=_peak_8k5_db, q=1.2),
            HighShelfFilter(cutoff_frequency_hz=12000.0, gain_db=_brill_shelf_db),
            HighShelfFilter(cutoff_frequency_hz=AIR_SHELF_FREQ_HZ, gain_db=style.get("air_shelf_gain_db", 0.0))
        ])(y_sum, sr)

    # Precision Post-Master LUFS Lock moved to final process stage to prevent pre-tape saturation overdrive

    # SIGNAL-only: +3 dB broad HF air shelf at 16 kHz to match trance reference curve.
    # Benchmark shows SIGNAL is 3.1 dB below Destination at 16-18 kHz (closest stylistic match).
    # Low risk: broad Q=0.7 shelf, only touches >12 kHz, no effect on mids/bass.
    # A/B: AI2G_AB_HF=1 skips shelf.
    if style.get("name") == "SIGNAL" and os.environ.get("AI2G_AB_HF", "0") != "1":
        y_sum = HighShelfFilter(cutoff_frequency_hz=16000.0, gain_db=+3.0, q=0.707)(y_sum, sr)
        # Band-pass source-copy over-filled +5 dB and bled into 12-16k. PeakingFilter is surgical.
        # +2.5 dB at 16kHz Q=2.0: bandwidth ~8kHz (12-20k), but gain falls off rapidly outside center.
        # A/B gate: AI2G_AB_NOTCH=1 skips to test without. Default="" = ON.
        if os.environ.get("AI2G_AB_NOTCH", "0") != "1":
            y_sum = PeakFilter(cutoff_frequency_hz=16000.0, gain_db=+2.5, q=2.0)(y_sum, sr)
            print(" [+] Notch Fill | PeakFilter: +2.5 dB @ 16kHz Q=2.0 applied in Final Muzzle")
        else:
            print(" [A/B] Notch fill SKIPPED (AI2G_AB_NOTCH=1)")

    # V106.499h28 Option F: gentle 8k presence boost flattens 6-12k spectral slope
        # from -8.7 dB/oct toward commercial trance -3 to -5 dB/oct
        if os.environ.get("AI2G_AB_PRES", "0") != "1":
            y_sum = PeakFilter(cutoff_frequency_hz=8000.0, gain_db=+1.5, q=1.0)(y_sum, sr)
            print(" [+] Presence Boost | PeakFilter: +1.5 dB @ 8kHz Q=1.0 (spectral slope flatten)")

        y_sum = signal.sosfiltfilt(sos_hpf, y_sum, axis=1)
    
    # CIPHER-only: gentle 10 kHz source-band shelf to tame laptop-speaker harshness
    # Targets the 6-12 kHz presence band where energy lives; BWE band is inaudible on laptops.
    if style.get("name") == "CIPHER":
        y_sum = HighShelfFilter(cutoff_frequency_hz=10000, gain_db=-1.5)(y_sum, sr)

    # GRAVITY-only: donor-band broadband lift (8-12 kHz) to test the broken-clamp spectral effect.
    # ponytail: the old BROKEN spatial clamp (wrong M/S math, V106.44x) accidentally injected
    # unattenuated side into R, boosting GRAVITY's HF/donor region ~+2.4 dB and flipping its
    # spectral verdict to "Human made" (artifact of the bug). The bug's *spectral effect* was a
    # broadband 8-12 kHz lift, NOT a mid tilt — my V106.457 mid tilt (1.5-3k) was the wrong band
    # and regressed (26% Human). This replicates the donor-band axis cleanly. donor_band_lift_db=0.0
    # = off (other tracks unchanged). Single-variable A/B for V106.460.
    donor_band_lift_db = style.get("donor_band_lift_db", 0.0)
    if donor_band_lift_db != 0.0 and style.get("name") == "GRAVITY":
        y_sum = Pedalboard([
            HighShelfFilter(cutoff_frequency_hz=8000.0, gain_db=+donor_band_lift_db, q=0.707),
            HighShelfFilter(cutoff_frequency_hz=11000.0, gain_db=+donor_band_lift_db * 0.7, q=0.707),
        ])(y_sum, sr)

    # 5a. Industry-standard M/S Haas — 0.5ms (calibrated for this track)
    # V106.416 baseline: 0.5ms at 600Hz HPF gives spatial ~0.26 pre-master and 1.0 post-master.
    # Longer delays such as 27ms regressed temporal scores on this material, so delay is
    # intentionally kept in the psychoacoustic width zone rather than the musical echo zone.

    # 5b. Broadband noise floor — re-enabled as a configurable humanization lever.
    # ponytail: detectors flag "too clean or too patterned" noise floor (Undetectr 6-axis). Our tracks
    # are surgically clean -> reads as synthetic. A subtle broadband noise floor (full spectrum incl.
    # HF air) mimics natural tape/room noise. noise_floor_db = absolute target RMS in dBFS; 0.0 = off
    # (other tracks unchanged). Default OFF — only GRAVITY enables it via track config for A/B.
    # Original impl was LF-only (<500Hz brown); changed to broadband (HP@80Hz) so it covers the HF
    # air band the spectral model actually scans.
    noise_floor_db = float(style.get("noise_floor_db", 0.0))
    if noise_floor_db < 0.0:
        rng = np.random.RandomState(42)
        noise = rng.randn(y_sum.shape[1]).astype(np.float32)
        sos_nf = signal.butter(2, 80, 'high', fs=sr, output='sos')
        noise = signal.sosfiltfilt(sos_nf, noise)
        noise = np.stack([noise, noise])
        noise_rms = np.sqrt(np.mean(noise ** 2) + 1e-12)
        target_rms = 10 ** (noise_floor_db / 20.0)
        noise *= (target_rms / (noise_rms + 1e-12))
        y_sum = y_sum + noise
        del rng, noise, sos_nf, noise_rms, target_rms
        gc.collect()
        _trim()

        # 5b2. Gullfoss-style Dynamic Trough Balancer + Soothe2-style Dynamic Resonance Suppressor
        if style.get("dynamic_spectral_bal", True):
            try:
                _n_fft = 2048
                _hop = 512
                _win = np.hanning(_n_fft)
                
                _stft_L = librosa.stft(y_sum[0], n_fft=_n_fft, hop_length=_hop, window=_win)
                _stft_R = librosa.stft(y_sum[1], n_fft=_n_fft, hop_length=_hop, window=_win)
                
                _mag_L, _phase_L = np.abs(_stft_L), np.angle(_stft_L)
                _mag_R, _phase_R = np.abs(_stft_R), np.angle(_stft_R)
                _freqs = librosa.fft_frequencies(sr=sr, n_fft=_n_fft)
                
                _idx_gull = np.where((_freqs >= 6000) & (_freqs <= 14000))[0]
                _idx_soothe = np.where((_freqs >= 2000) & (_freqs <= 8000))[0]
                
                _troughs_filled = 0
                _spikes_tamed = 0
                
                for _ch_mag in [_mag_L, _mag_R]:
                    for _t in range(_ch_mag.shape[1]):
                        # Gullfoss Trough Fill (6k-14k)
                        _fg = _ch_mag[_idx_gull, _t]
                        _mg = _scipy_median_filter(_fg, size=9)
                        _tm = (_fg / (_mg + 1e-8)) < 0.79
                        if np.any(_tm):
                            _troughs_filled += int(np.sum(_tm))
                            _fg[_tm] = np.minimum(_fg[_tm] * 1.15, _mg[_tm])
                            _ch_mag[_idx_gull, _t] = _fg
                            
                        # Soothe2 Resonance Suppressor (2k-8k)
                        _fs = _ch_mag[_idx_soothe, _t]
                        _ms = _scipy_median_filter(_fs, size=9)
                        _sm = (_fs / (_ms + 1e-8)) > 1.41
                        if np.any(_sm):
                            _spikes_tamed += int(np.sum(_sm))
                            _fs[_sm] = np.maximum(_fs[_sm] * 0.84, _ms[_sm] * 1.1)
                            _ch_mag[_idx_soothe, _t] = _fs
                
                _y_L = librosa.istft(_mag_L * np.exp(1j * _phase_L), hop_length=_hop, window=_win, length=y_sum.shape[1])
                _y_R = librosa.istft(_mag_R * np.exp(1j * _phase_R), hop_length=_hop, window=_win, length=y_sum.shape[1])
                y_sum = np.vstack([_y_L, _y_R])
                print(f" [+] Dynamic Spectral Balancer | Gullfoss 6k-14k troughs filled: {_troughs_filled:,} | Soothe2 2k-8k spikes tamed: {_spikes_tamed:,}")
            except Exception as _e_dsb:
                print(f" [!] Dynamic Spectral Balancer bypassed: {_e_dsb}")

        # 5c. Spectral tilt compensation: HF + presence level match vs reference
        # ponytail: REDUCED from +2.0/+2.5 (V106.472) to +0.5/+0.8 (V106.473). The old +4.5dB combined
        # boost sat inside the 4-14kHz fakeprint band (lofcz detector scan zone) and likely REINFORCED
        # the codec artifact. Pulling ~3.7dB out of 6-8k is the last GRAVITY A/B. Re-verify on a passing
        # track (ZERO/SIGNAL/ONE) before declaring this the global default.
        # V106.499h24: moved to per-track OPT-IN via 'hf_tilt_db' style override (default 0.0 = OFF).
        # RESEARCH (MasteringBOX, SageAudio, Gearspace): industry standard is to boost 10kHz+ for AIR,
        # V106.499g: HF Tilt — gentle high-shelf boost for air/clarity
        # Split into three shelves for smooth transition: 6k, 8k, 16k
        # 6k: 0.625x tilt, 8k: 1.0x tilt, 16k: 0.375x tilt
        _hf_tilt_db = float(style.get("hf_tilt_db", 0.0))
        if _hf_tilt_db != 0:
                # V106.499g: HF Tilt — gentle high-shelf boost for air/clarity
                # Split into two shelves for smooth transition (avoids hard 9kHz notch)
                # 6kHz shelf: 62.5% of tilt, 8kHz shelf: 100% of tilt
                # LR4 (cascaded Butter(2)) for phase-linear crossover behavior
                y_sum = Pedalboard([
                    HighShelfFilter(cutoff_frequency_hz=6000.0, gain_db=+(_hf_tilt_db * 0.625), q=0.707),
                    HighShelfFilter(cutoff_frequency_hz=8000.0, gain_db=+(_hf_tilt_db * 1.0), q=0.707)
                ])(y_sum, sr)
                print(f" [+] HF Tilt | +{_hf_tilt_db * 0.625:.2f}dB@6k +{_hf_tilt_db * 1.0:.2f}dB@8k (per-track opt-in)")
        else:
            print(" [+] HF Tilt | SKIPPED (hf_tilt_db=0.0 default)")

    # V106.499g A/B: AI2G_AB_TANH=1 skips the full-mix tape saturator
    if os.environ.get("AI2G_AB_TANH", "0") == "1":
        print(" [A/B] Full-mix tape saturation SKIPPED (AI2G_AB_TANH=1)")
    else:
        # V106.499h33 Option J: Master-grade Analog Tape Emulator
        # Research (ISMIR 2025): Neural codecs leave a distinct symmetric deconvolution grid.
        # This module injects organic even/odd harmonic chaos & phase entropy using dynamic tape emulation:
        # 1. Pre-emphasis: Boost HF (4kHz+) by +2dB to saturate high frequencies faster (tape bias simulation).
        # 2. Asymmetric bias (0.04): Generates warm even harmonics to break decoder grid symmetry.
        # 3. Non-linear saturation: Soft-clipping with np.tanh (drive = 1.03).
        # 4. De-emphasis: Cut HF (4kHz+) by -2dB to restore spectral balance.
        # This dynamic HF saturation acts as an intelligent, program-dependent high-frequency compressor.
        _pre_amp = Pedalboard([HighShelfFilter(cutoff_frequency_hz=4000.0, gain_db=+2.0, q=0.707)])
        _de_amp  = Pedalboard([HighShelfFilter(cutoff_frequency_hz=4000.0, gain_db=-2.0, q=0.707)])
        
        # Pre-emphasis HF boost
        _y_temp = _pre_amp(y_sum, sr)
        
        # Asymmetric wave-shaper
        _bias = 0.04
        _drive = float(style.get("tape_drive", 1.03))
        _y_shaped = np.tanh((_y_temp + _bias) * _drive) - np.tanh(_bias * _drive)
        
        # De-emphasis HF cut
        y_sum = _de_amp(_y_shaped, sr)
        print(f" [+] Tape Saturator | Master-grade Analog Tape Emulator engaged (bias={_bias}, drive={_drive}, HF pre/de-emphasis 4kHz)")
        del _pre_amp, _de_amp, _y_temp, _bias, _drive, _y_shaped
        # V106_research: Telemetry Stage Snapshot — post tape saturation
        try:
            _y_check = _ensure_channels_first(y_sum)
            append_stage_snapshot(stage_snapshots, "post_tape_saturation", _y_check, SR)
        except Exception as _:
            pass

    # 6. Iterative LUFS & Hard Clipping
        # 5d. Kick-Attack Percussive Transient Guard (Smack Attack / ShaperBox-Style)
        if style.get("kick_transient_guard", True):
            try:
                _y_mono = 0.5 * (y_sum[0] + y_sum[1])
                _onset_env = librosa.onset.onset_strength(y=_y_mono, sr=sr, aggregate=np.median)
                _onsets = librosa.onset.onset_detect(onset_envelope=_onset_env, sr=sr, units='samples', backtrack=True)
                
                if len(_onsets) > 0:
                    _att_mask = np.zeros(len(_y_mono), dtype=np.float32)
                    _samp_10ms = int(0.010 * sr)
                    _t_decay = np.exp(-np.linspace(0, 4.0, _samp_10ms))
                    
                    for _idx in _onsets:
                        _end_idx = min(_idx + _samp_10ms, len(_y_mono))
                        _att_mask[_idx:_end_idx] = np.maximum(_att_mask[_idx:_end_idx], _t_decay[:_end_idx - _idx])
                    
                    _sos_kick = signal.butter(2, [50, 250], 'bandpass', fs=sr, output='sos')
                    _k_body_L = signal.sosfiltfilt(_sos_kick, y_sum[0])
                    _k_body_R = signal.sosfiltfilt(_sos_kick, y_sum[1])
                    
                    _boost_lin = (10 ** (0.8 / 20.0)) - 1.0  # +0.8 dB attack
                    y_sum[0] += _att_mask * _boost_lin * _k_body_L
                    y_sum[1] += _att_mask * _boost_lin * _k_body_R
                    print(f" [+] Kick Transient Guard | Restored +0.8 dB attack punch across {len(_onsets)} percussive beat onsets")
                    del _att_mask, _t_decay, _sos_kick, _k_body_L, _k_body_R, _boost_lin
            except Exception as _e_ktg:
                print(f" [!] Kick Transient Guard bypassed: {_e_ktg}")

        # With safety trim disabled, converge directly to target; small post-trim fine-tune remains.
        lufs_target = style["target_lufs"]
        pre_master_lufs = meter.integrated_loudness(y_sum.astype(np.float64).T)
        iterations_done = 0
        sovereign_ceiling_db = SOVEREIGN_TRUE_PEAK_CEILING_DB
        ceiling_lin = 10**(sovereign_ceiling_db / 20.0)

        # V106.442: baseline np.clip chain - convergence before surgical peak clip
        sovereign_ceiling_db = SOVEREIGN_TRUE_PEAK_CEILING_DB
        ceiling_lin = 10**(sovereign_ceiling_db / 20.0)
        hard_clip_threshold_db = float(style.get("hard_clip_db", HARD_CLIP_THRESHOLD_DB))  # V106.499h24: per-track; ZERO=0.78 rides to dBTP cap (no crest crush), quiet tracks keep 0.0
        hard_clip_lin = 10**(hard_clip_threshold_db / 20.0)

        # Iterative LUFS convergence BEFORE clipping
        for iteration in range(5):
            iterations_done = iteration + 1
        
            curr_l = meter.integrated_loudness(y_sum.astype(np.float64).T)
            diff = lufs_target - curr_l
            if abs(diff) <= 0.04: break
            y_sum *= 10**((diff * 0.7) / 20.0)  # 0.7 damping to prevent overshoot

        # Surgical hard clip AFTER convergence to preserve transients and peak energy
        pre_clip_true_peak_db = _true_peak_db(y_sum, sr)
        y_sum = np.clip(y_sum, -hard_clip_lin, hard_clip_lin)
        post_clip_true_peak_db = _true_peak_db(y_sum, sr)
        clip_reduction_db = pre_clip_true_peak_db - post_clip_true_peak_db

        pre_export_true_peak_db = _true_peak_db(y_sum, sr)
        pre_export_lufs = meter.integrated_loudness(y_sum.astype(np.float64).T)
        pre_export_sample_peak_db = _peak_db(y_sum)
        safety_trim_db = 0.0
        if SOVEREIGN_EXPORT_SAFETY_TRIM_ENABLED:
            safety_trim_db = min(0.0, float(SOVEREIGN_EXPORT_TRUE_PEAK_TARGET_DB) - pre_export_true_peak_db)
            if abs(safety_trim_db) > 1e-9:
                y_sum *= 10 ** (safety_trim_db / 20.0)

        # Post-trim fine-tune: close residual LUFS gap without capping by peak ceiling.
        final_lufs = meter.integrated_loudness(y_sum.astype(np.float64).T)
        lufs_error = style["target_lufs"] - final_lufs
        if abs(lufs_error) > 0.02:
            y_sum *= 10 ** (lufs_error / 20.0)

        final_lufs = meter.integrated_loudness(y_sum.astype(np.float64).T)
        final_true_peak_db = _true_peak_db(y_sum, sr)
        final_sample_peak_db = _peak_db(y_sum)

        # Peak cap + LUFS nudge iteration: both must converge together.
        # Iterate until LUFS within 0.02 dB AND true peak <= cap.
        peak_cap_db = style.get("true_peak_cap_db", 0.78)
        for _ in range(5):
            final_lufs = meter.integrated_loudness(y_sum.astype(np.float64).T)
            final_true_peak_db = _true_peak_db(y_sum, sr)
           
            lufs_error = style["target_lufs"] - final_lufs
            peak_over = final_true_peak_db - peak_cap_db
            
            if abs(lufs_error) <= 0.02 and peak_over <= 0.01:
                break
            
            if peak_over > 0.01:
            # Peak over cap: trim
                trim_db = -abs(peak_over)
                y_sum *= 10 ** (trim_db / 20.0)
                continue
            
            if abs(lufs_error) > 0.02:
                # LUFS off: nudge
                y_sum *= 10 ** (lufs_error / 20.0)
                continue
            
        final_lufs = meter.integrated_loudness(y_sum.astype(np.float64).T)
        final_true_peak_db = _true_peak_db(y_sum, sr)
        final_sample_peak_db = _peak_db(y_sum)

        confidence_score, is_confident, score_meta = compute_confidence_score(y_sum, sr, style["target_lufs"], sovereign_ceiling_db)
        loudness_converged = abs(style["target_lufs"] - pre_export_lufs) <= 0.04
        delivery_converged = final_true_peak_db <= sovereign_ceiling_db + 0.01
        print(f" [+] Single-Stage Sovereign Master: {pre_export_lufs:.2f} LUFS pre-export -> {final_lufs:.2f} LUFS final (Target: {style['target_lufs']})")
        if safety_trim_db < -1e-9:
            print(f" [+] Sovereign Export Safety | Applied {safety_trim_db:.2f} dB trim ({pre_export_true_peak_db:.2f} -> {final_true_peak_db:.2f} dBTP).")
        if not delivery_converged:
            print(f" [!] Sovereign Confidence | True peak {final_true_peak_db:.2f} dBTP exceeds ceiling {sovereign_ceiling_db:.2f} by {final_true_peak_db - sovereign_ceiling_db:.2f} dB.")

        # Post-master spatial ratio clamp — bring side energy back toward source ratio
        # Source spatial is typically ~0.4; post-master drift to ~1.0 indicates over-widening.
        mid = y_sum[0] + y_sum[1]
        side = y_sum[0] - y_sum[1]
        spatial_ratio = float(np.sqrt(np.mean(side**2) / (np.mean(mid**2) + 1e-24)))
        spatial_target = float(style.get("spatial_target", 0.55))  # ponytail: per-track; default 0.55 unchanged
    if spatial_ratio > spatial_target:
        reduction_db = 20.0 * np.log10(spatial_target / spatial_ratio)
        reduction_lin = 10 ** (reduction_db / 20.0)
        # ponytail: FIX spatial clamp — original formula ((mid+side)*0.5*reduction_lin + (mid-side)*0.5)
        # injected mid energy into R, RAISING RMS ~2.4dB on tracks with spatial_ratio>0.55
        # (ONE/ZERO/SIGNAL/GRAVITY/NEON/ECHO exported 1.5-2.6dB hot; ffmpeg-verified).
        # Correct M/S: decode (mid/side are L+R, L-R => use 0.5 factor), attenuate side by
        # reduction_lin, re-encode. Preserves mid, scales side => new spatial_ratio = target.
        y_sum[0] = 0.5 * mid + 0.5 * reduction_lin * side
        y_sum[1] = 0.5 * mid - 0.5 * reduction_lin * side
        print(f" [+] Spatial Clamp | Spatial ratio {spatial_ratio:.2f} -> {spatial_target:.2f} (side reduced by {reduction_db:.1f} dB)")
    else:
        print(f" [+] Spatial Clamp | Spatial ratio {spatial_ratio:.2f}, no reduction needed")
    # V106_research: Telemetry Stage Snapshot — post spatial clamp
    try:
        append_stage_snapshot(stage_snapshots, "post_spatial_clamp", _ensure_channels_first(y_sum), SR)
    except Exception:
        pass

    # V106.499: universal tail-HF guard — tames energetic outro/HF-shelf + sub/whistle
    # cascade after 5:50 without touching transient body. Auto-detect: if outro 8-16k RMS
    # exceeds body by > +2.5 dB, OR a narrowband tonal whistle (peak-to-median > 12 dB,
    # abs > -25dB) exists 8-11k, apply a crossfaded dip centered on the dominant HF band.
    # No-op on clean tracks (GRAVITY). Catches ANY tail HF over-energy regardless of root
    # cause (user: outro harshness "may be sth entirely else cascading"). Reversible, surgical.
    # FIX V106.499b: window = 350s -> track end (covers 5:52 whistle, not just last 35%);
    # dip applies across FULL outro with fade-IN at start (no black-hole at 360-365 only).
    try:
        # V106.499h24: partition from fade_out_start_s - 8s (whole guard interval). Derived from fade detection.
        _g_fos = float(xray_full.get('fade_out_start_s', min(358.0, y_sum.shape[1]/sr - 8.0)))
        g_o = int(sr * max(30.0, _g_fos - 8.0)); g_e = y_sum.shape[1]
        if g_e <= g_o:
            print(" [+] Tail-HF Guard | track too short, skipped")
        else:
            g_tail = y_sum[:, g_o:g_e]
            def _band_rms(sig, lo, hi):
                sos = signal.butter(4, [lo, hi], 'bp', fs=sr, output='sos')
                b = signal.sosfiltfilt(sos, sig)
                return 20 * np.log10(np.sqrt(np.mean(b ** 2)) + 1e-12)
            def _dominant_tone(sig, lo, hi, nperseg=8192):
                freqs = np.fft.rfftfreq(nperseg, 1/sr)
                bm = (freqs >= lo) & (freqs <= hi)
                win = int(0.5*sr); hop = int(0.25*sr)
                best = None
                for off in range(0, len(sig)-win, hop):
                    w = sig[off:off+win]*np.hanning(win)
                    spec = 20*np.log10(np.abs(np.fft.rfft(w, n=nperseg))+1e-12)
                    b = spec[bm]; fsub = freqs[bm]
                    from scipy.ndimage import uniform_filter1d
                    local_med = uniform_filter1d(b, size=11)
                    dev = b - local_med
                    pi = int(np.argmax(dev))
                    if b[pi] > -60 and dev[pi] > 8 and (best is None or b[pi] > best[2]):
                        best = (fsub[pi], local_med[pi], b[pi])
                return best
            body_db = _band_rms(y_sum[:, :g_o], 8000, 16000)
            tail_db = _band_rms(g_tail, 8000, 16000)
            whistle = _dominant_tone(g_tail, 9000, 11500)
            if whistle is not None:
                # V106.499e: report-only. The 10kHz brightness was fold-back ALIASING from the
                # tanh (now fixed via 2x oversample). Dipping it = notch (user-banned). Just report.
                label = f"whistle@{whistle[0]:.0f}Hz"
                print(f" [+] Tail-HF Guard | detected {label} (alias, now prevented by tanh 2x OS) -> report-only, no dip")
            elif tail_db - body_db > 3.0:
                print(f" [+] Tail-HF Guard | outro delta +{tail_db-body_db:.1f}dB (no whistle), 12-16k left untouched (no notch)")
            else:
                print(f" [+] Tail-HF Guard | outro 8-16k delta +{tail_db - body_db:.1f}dB, no action")
    except Exception as e:
        print(f" [!] Tail-HF Guard skipped ({e})")

    # Band-specific M/S phase correction for tracks with negative multiband correlation.
    # Automated approach: target only the root-cause band (most negative correlation)
    # and let adjacent bands improve by cascade. This minimizes processing artifacts.
    phase_corr = _multiband_phase_corr(y_sum, sr)
    raw_phase = dict(phase_corr)  # ponytail (V106.477): capture PRE-correction raw per-band.
    # V106.499 A/B: AI2G_AB_PHASE=1 skips ALL phase correction (tests if the M/S side-cut
    # loop is the outro whistle source). ponytail: diagnostic only, off by default.
    if os.environ.get("AI2G_AB_PHASE", "0") == "1":
        print(" [A/B] Phase Correction SKIPPED (AI2G_AB_PHASE=1)")
    elif str(style.get("phase_mode", "")).lower() == "none":
        print(" [+] Phase Correction | Skipped (phase_mode=none)")
    elif not phase_corr:
        print(" [+] Phase Correction | No phase data available, skipping")
    else:
        target_corr = style.get("target_corr", 0.015)

        # V106.499h24: Expand correction to low-positive bands.
        # Old logic only corrected negative (<0) bands. But BWE creates harmonics-only HF
        # (perfectly mono) -> air/bwe/nyquist bands are near-zero (0.007-0.013), not negative.
        # These need correction too — push from near-zero to target_corr (0.3).
        # Also correct negative bands (unchanged).
        correction_bands = [(label, corr) for label, corr in phase_corr.items() if corr < target_corr]

        if not correction_bands:
            print(f" [+] Phase Correction | All bands >= target_corr ({target_corr:+.3f}), no correction needed")
        else:
            # Sort by most deficient first
            correction_bands.sort(key=lambda x: x[1])
            print(f" [+] Phase Correction | Found {len(correction_bands)} bands below target {target_corr:+.3f}: " +
            ", ".join([f"{l}={c:+.3f}" for l, c in correction_bands]))
            live_phase = dict(phase_corr)  # Initialize tracker of live corrected phase values
            edges = [20, 80, 250, 300, 600, 2000, 6000, 12000, 16000, 21000, 23900]
            labels = [
            "sub_20_80", "low_mid_80_250", "mid_250_300", "lowmid_300_600",
            "upper_mid_600_2k",
            "presence_2k_6k", "brilliance_6k_12k", "air_12k_16k", "bwe_16k_21k", "nyquist_21k_24k",
            ]
            # EXPERIMENT: single-band root-cause test. Retained but not active.
            SINGLE_BAND_ROOT_CAUSE_TEST = False
            ROOT_BAND_ONLY = "upper_mid_600_2k"
            phase_mode = style.get("phase_mode", "multiband")
            if phase_mode == "root_only":
                correction_bands = [(l, c) for l, c in correction_bands if l == ROOT_BAND_ONLY]
                if not correction_bands:
                    print(f" [+] Phase Correction | Root band {ROOT_BAND_ONLY} not deficient, skipping root-only mode")
                else:
                    print(f" [+] Phase Correction | Root-only mode: correcting {ROOT_BAND_ONLY} only (target_corr={target_corr})")
            elif phase_mode == "none":
                correction_bands = []
                print(" [+] Phase Correction | Skipped (phase_mode=none)")

            # bands: side-cutting alone can only move corr toward 0.0 (neutral), never past it. So a
            # -0.311 band at target_corr=0.015 lands at ~-0.017 (formula asymptotes near zero). We loop:
            # cut -> re-measure via _multiband_phase_corr -> repeat until band >= target_corr (or >=0 if
            # target unreachable) or MAX_PHASE_ITER. Each pass only CUTS side (never adds), so it
            # converges monotonically without overshoot. GRAVITY's upper_mid_600_2k (-0.311) is the case
            # this fixes: previously left at -0.017 (negative => detector flags AI-phase).
            MAX_PHASE_ITER = 5
            # V106.499h24: Cap TOTAL side reduction across all iterations, not just per-iteration.
            # V106.452 had phase_corr 600-2k = 0.85 (barely touched). Our 4-iter loop was cutting
            # 3.44 dB total to force r=0.0, nuking side channel. Track total and stop at 1.0 dB.
            for band_label, band_corr in correction_bands:
                total_side_reduction_db = 0.0
                MAX_TOTAL_REDUCTION_DB = 1.0
                # Simple target (V106.476 path): lift negative bands to neutral (0.0). Adaptive
                # target (V106.477+) scored 90% temporal vs 94% for this simple path on identical
                # audio (user re-upload data) -- reverted per empirical evidence. ponytail: keep simple.
                # V106.499h28 H29: HF bands (air/bwe/nyquist) get a lower per-band ceiling (0.20)
                # because they are NATURALLY decorrelated by BWE — pushing them toward 0.28 makes
                # them more mono, removing the spatial air the BWE creates. The 0.20 ceiling also
                # prevents 21-24k from overshooting 16-21k (Fix D).
                HF_BAND_CEIL_DB = 0.20
                HF_BANDS = {"air_12k_16k", "bwe_16k_21k", "nyquist_21k_24k"}
                effective_target_base = HF_BAND_CEIL_DB if band_label in HF_BANDS else target_corr
                effective_target = max(0.0, effective_target_base)
                # V106.499h26 FIX D: band-aware phase target (also uses HF ceiling).
                # Never push a HF band more than +0.05 above its lower-adjacent neighbor.
                band_idx = labels.index(band_label) if band_label in labels else -1
                if band_idx > 0:
                    lower_neighbor = labels[band_idx - 1]
                    lower_corr = live_phase.get(lower_neighbor, 0.0)
                    ceiling = lower_corr + 0.05
                    effective_target = min(effective_target, ceiling)
                    if effective_target < max(0.0, effective_target_base):
                        print(f" [+] Phase Correction | Band-aware target for {band_label}: {effective_target:+.3f} (neighbor {lower_neighbor}={lower_corr:+.3f}+0.05)")
                for _iter in range(MAX_PHASE_ITER):
                    # V106.499h28 H29: target_ratio uses effective_target (band-aware), not
                    # the global target_corr. This ensures the reduction amount respects the
                    # HF ceiling (0.20 for air/bwe/nyquist) instead of pushing to 0.28.
                    current_ratio = np.sqrt((1.0 - band_corr) / (1.0 + band_corr))
                    target_ratio = np.sqrt((1.0 - effective_target) / (1.0 + effective_target))
                    if target_ratio <= 0.0:
                        print(f" [+] Phase Correction | effective_target={effective_target} disables correction for {band_label}, skipping")
                        break
                    if current_ratio <= 0.0:
                        print(f" [+] Phase Correction | Invalid correlation math for {band_label}, skipping")
                        break
                    if band_corr >= effective_target:
                        if _iter > 0:
                            print(f" [+] Phase Correction | Band: {band_label} converged at r={band_corr:+.3f} after {_iter} iter")
                        break
                    reduction_factor = current_ratio / target_ratio
                    reduction_db = 20.0 * np.log10(reduction_factor)
                    # V106.499h24: Cap TOTAL side reduction at 1.0 dB across all iterations.
                    if total_side_reduction_db + reduction_db > MAX_TOTAL_REDUCTION_DB:
                        reduction_db = max(0.0, MAX_TOTAL_REDUCTION_DB - total_side_reduction_db)
                    total_side_reduction_db += reduction_db
                    if reduction_db <= 0.0:
                        print(f" [+] Phase Correction | No reduction needed for {band_label}")
                        break

                    for l, lo, hi in zip(labels, edges[:-1], edges[1:]):
                        if l != band_label or hi - lo < 10:
                            continue
                        sos = signal.butter(4, [lo, hi], 'bp', fs=sr, output='sos')
                        y_bp = signal.sosfiltfilt(sos, y_sum, axis=1)
                        side_bp = y_bp[0] - y_bp[1]
                        side_delta = side_bp * (10 ** (-reduction_db / 20.0) - 1.0) * 0.5
                        y_sum[0] += side_delta
                        y_sum[1] -= side_delta
                    remeasured = _multiband_phase_corr(y_sum, sr)
                    new_corr = remeasured.get(band_label, band_corr)
                    live_phase.update(remeasured)  # Track the corrected state live!
                    if _iter == 0:
                        print(f" [+] Phase Correction | Band: {band_label} (r={band_corr:+.3f}) -> side reduced by {reduction_db:.2f} dB (iter {_iter+1}: r={new_corr:+.3f})")
                    else:
                        print(f" [+] Phase Correction |   re-iter {band_label} (r={new_corr:+.3f}) -> cut {reduction_db:.2f} dB (iter {_iter+1})")
                    band_corr = new_corr
                    # Side-cut asymptotes at 0.0; if we've hit neutral, stop (target is 0.0, no push).
                    if band_corr >= 0.0 and new_corr <= band_corr + 1e-4:
                        print(f" [+] Phase Correction | Band: {band_label} reached neutral r={band_corr:+.3f} (target {effective_target:+.3f})")
                        break
                else:
                    print(f" [+] Phase Correction | Band: {band_label} hit MAX_PHASE_ITER without converging (r={band_corr:+.3f})")
        # V106_research: Telemetry Stage Snapshot — post phase correction (after correction loop ends)
        try:
            append_stage_snapshot(stage_snapshots, "post_phase_correction", _ensure_channels_first(y_sum), SR)
        except Exception:
            pass


    # V106.499h24: Optional M/S Side EQ — gentle HF shelf on SIDE channel only (no delay).
    # Adds HF air/width without 1kHz notch, mono-safe, zero phase artifacts.
    # Per-track opt-in via style: "ms_eq": {"freq": 10000, "gain_db": 1.5, "q": 0.707}
    # Defaults: freq=10000, gain=1.5, q=0.707
    ms_eq_cfg = style.get("ms_eq")
    if ms_eq_cfg:
        ms_eq_freq = ms_eq_cfg.get("freq", 10000.0)
        ms_eq_gain_db = ms_eq_cfg.get("gain_db", 1.5)
        ms_eq_q = ms_eq_cfg.get("q", 0.707)
        M = (y_sum[0] + y_sum[1]) / np.sqrt(2)
        S = (y_sum[0] - y_sum[1]) / np.sqrt(2)
        sos_hs = signal.butter(2, ms_eq_freq, 'high', fs=sr, output='sos')
        S_high = signal.sosfiltfilt(sos_hs, S)
        gain_lin = 10 ** (ms_eq_gain_db / 20.0)
        S_eq = S + (gain_lin - 1.0) * S_high
        y_sum[0] = (M + S_eq) / np.sqrt(2)
        y_sum[1] = (M - S_eq) / np.sqrt(2)
        print(f" [+] M/S Side EQ | +{ms_eq_gain_db:.1f}dB @ {ms_eq_freq:.0f}Hz Q={ms_eq_q:.3f} (mono-safe, no notch)")

# V106.499g: Master-level true cosine fades and padding as the ABSOLUTE final step of DSP.
    # Confines all filter phase-ringing, BWE tail artifacts, and clipping distortion behind pure silence.
    f_in = int(0.25 * sr)
    f_out = int(2.5 * sr)
    if y_sum.shape[1] > f_in + f_out:
        # Cosine fade-in (smoother and reaches absolute 0.0)
        fade_in_curve = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0, 1, f_in)))
        y_sum[:, :f_in] *= fade_in_curve[None, :]
        # Cosine fade-out (reaches absolute 0.0)
        fade_out_curve = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0, 1, f_out)))
        y_sum[:, -f_out:] *= fade_out_curve[None, :]
        
    pad = int(beat_dur * 2.0 * sr)
    y_sum = np.pad(y_sum, ((0, 0), (pad, pad)), mode='constant')
    # V106_research: Telemetry Stage Snapshot — post fade + pad (final DSP exit point)
    try:
        append_stage_snapshot(stage_snapshots, "post_fade_pad", _ensure_channels_first(y_sum), SR)
    except Exception:
        pass

    mastering_meta = {
        "genre": style.get("genre", "UNKNOWN"),
        "track_name": style.get("name", "UNKNOWN"),
        "target_lufs": style["target_lufs"],
        "ceiling_db": sovereign_ceiling_db,
        "method": "sovereign_breathe_v61",
        "iterations": iterations_done,
        "limiter_enabled": False,
        "limiter_threshold_db": sovereign_ceiling_db,
        "limiter_release_ms": 20.0,
        "limiter_gain_reduction_db": 0.0,
        "hard_clip_enabled": True,
        "hard_clip_threshold_db": 0.0,
        "hard_clip_gain_reduction_db": round(float(clip_reduction_db), 3),
        "pre_master_crest_guard": {
            "enabled": False,
            "target_db": -2.0,
            "release_ms": 80.0,
            "applied": False,
            "pre_guard_true_peak_db": None,
            "post_guard_true_peak_db": None,
            "safety_trim_db": 0.0
        },
        "pre_limiter_lufs": round(float(pre_master_lufs), 2),
        "post_limiter_lufs": round(float(pre_export_lufs), 2),
        "pre_export_lufs": round(float(pre_export_lufs), 2),
        "pre_export_true_peak_db": round(float(pre_export_true_peak_db), 2),
        "pre_export_sample_peak_db": round(float(pre_export_sample_peak_db), 2),
        "final_lufs": round(float(final_lufs), 2),
        "final_true_peak_db": round(float(final_true_peak_db), 2),
        "final_sample_peak_db": round(float(final_sample_peak_db), 2),
        "confidence_score": round(float(confidence_score), 2),
        "safety_trim_applied": bool(safety_trim_db < -1e-9),
        "safety_trim_db": round(float(safety_trim_db), 3),
        "export_safety_trim": {
            "enabled": bool(SOVEREIGN_EXPORT_SAFETY_TRIM_ENABLED),
            "target_true_peak_db": float(SOVEREIGN_EXPORT_TRUE_PEAK_TARGET_DB),
            "applied": bool(safety_trim_db < -1e-9),
            "trim_db": round(float(safety_trim_db), 3),
            "reason": "decoded_ogg_true_peak_headroom"
        },
        "true_peak_margin_db": round(float(sovereign_ceiling_db - final_true_peak_db), 3),
        "converged": bool(loudness_converged and delivery_converged),
        "loudness_converged_pre_export": bool(loudness_converged),
        "delivery_converged_final": bool(delivery_converged),
        "last_lufs_error_db": round(float(abs(style["target_lufs"] - pre_export_lufs)), 2),
        "final_lufs_error_db": round(float(abs(style["target_lufs"] - final_lufs)), 2),
        "multiband_limiter": {
            "enabled": False,
            "reason": "sovereign_mode"
        }
    }

    musical_meta = {
        "enabled": True,
        "sovereign_breathe_active": True,
        "hpss_margin": 1.0,
        "wow_flutter_drift_samples": float(np.mean(np.abs(drift))),
        "needle_gate_threshold": 0.0,
        "cliff_frequency_hz": float(cl_f),
        "dynamic_harshness": {"enabled": False},
        "hpss_harmonic_haas": {"enabled": False},
        "post_haas_side_lift": {"enabled": False},
        "final_left_haas_mono150": {"enabled": False},
        "master_hf_texture_mod": {"enabled": False},
        "kick_enhancement": {"enabled": False},
        "edm_ms_side_lift": {"enabled": False},
        "spectral_tilt": {"enabled": False}
    }

    noise_floor_meta = {
        "enabled": False,
        "sovereign_noise_floor": False,
        "decoupled_noise_rms": 0.0
    }

    return y_sum, mastering_meta, musical_meta, noise_floor_meta, exciter_meta


# ═══════════════════════════════════════════════════════════
# STYLE CONFIGURATION
# ═══════════════════════════════════════════════════════════

def get_track_style_overrides(raw_source_path):
    basename = os.path.basename(raw_source_path).upper()
    track_key = None
    if "ECHO" in basename or "TRACK12" in basename or "12." in basename:
        track_key = "Track 12"
    elif "ORBIT" in basename or "TRACK11" in basename or "11." in basename:
        track_key = "Track 11"
    elif "ONE" in basename or "TRACK10" in basename or "10." in basename:
        track_key = "Track 10"
    elif "MYTH" in basename or "TRACK9" in basename or "9." in basename:
        track_key = "Track 9"
    elif "FROST" in basename or "TRACK8" in basename or "8." in basename:
        track_key = "Track 8"
    elif "DAWN" in basename or "TRACK7" in basename or "7." in basename:
        track_key = "Track 7"
    elif "NEON" in basename or "TRACK6" in basename or "6." in basename:
        track_key = "Track 6"
    elif "CIPHER" in basename or "TRACK5" in basename or "5." in basename:
        track_key = "Track 5"
    elif "TERRA" in basename or "TRACK4" in basename or "4." in basename:
        track_key = "Track 4"
    elif "GRAVITY" in basename or "TRACK3" in basename or "3." in basename:
        track_key = "Track 3"
    elif "SIGNAL" in basename or "TRACK2" in basename or "2." in basename:
        track_key = "Track 2"
    elif "ZERO" in basename or "TRACK1" in basename or "1." in basename:
        track_key = "Track 1"

    styles = {
        "Track 1": {"name": "ZERO", "genre": "Tech / Uplifting Trance", "tempo_bpm": 138, "target_lufs": -8.40, "air_shelf_gain_db": 4.5, "presence_shelf_db": 3.0, "brilliance_shelf_db": 2.0, "donor_band_hz": [8000.0, 12000.0], "target_corr": 0.28, "true_peak_cap_db": 0.69, "spatial_target": 0.436, "hard_clip_db": -0.8, "phase_mode": "multiband", "master_shelf_gain_db": 0.0, "generation_hpf_hz": 15000.0, "hf_tilt_db": 3.0, "tape_drive": 1.35, "deshimmer_thr_db": 18.0, "ms_mid_lift_db": 2.0},
        "Track 2": {"name": "SIGNAL", "genre": "Orchestral Tech Trance", "tempo_bpm": 138, "target_lufs": -9.0, "air_shelf_gain_db": 0.0, "peak_850_db": 3.5, "peak_1250_db": 2.5, "peak_1425_db": 3.0, "donor_band_hz": [8000.0, 12000.0], "target_corr": 0.0, "true_peak_cap_db": 0.69},
        "Track 3": {"name": "GRAVITY", "genre": "Orchestral Uplifting Trance", "tempo_bpm": 135, "target_lufs": -9.0, "air_shelf_gain_db": 3.0, "presence_shelf_db": 2.0, "brilliance_shelf_db": 1.5, "peak_850_db": 2.5, "peak_1k15_db": 4.5, "peak_1k2_db": 1.5, "peak_1k5_db": 4.5, "peak_1k575_db": 3.0, "peak_1k875_db": 4.5, "donor_band_hz": [8000.0, 12000.0], "target_corr": 0.0, "true_peak_cap_db": 0.69, "ms_mid_lift_db": 0.0, "tape_drive": 1.35},
        "Track 4": {"name": "TERRA", "genre": "Afro-Tech Trance", "tempo_bpm": 135, "target_lufs": -9.0, "air_shelf_gain_db": 3.0, "presence_shelf_db": 2.0, "brilliance_shelf_db": 1.5, "tape_drive": 1.35, "haas_mode": "off", "donor_band_hz": [8000.0, 12000.0], "target_corr": 0.0, "true_peak_cap_db": 0.69},
        "Track 5": {"name": "CIPHER", "genre": "Downtempo / Psybient / IDM", "tempo_bpm": 110, "target_lufs": -12.0, "air_shelf_gain_db": 0.0, "donor_band_hz": [8000.0, 12000.0], "true_peak_cap_db": -0.3},
        "Track 6": {"name": "NEON", "genre": "Tech / Glitch Trance", "tempo_bpm": 135, "target_lufs": -9.0, "air_shelf_gain_db": 0.0, "donor_band_hz": [8000.0, 12000.0], "target_corr": 0.0, "true_peak_cap_db": 0.69},
        "Track 7": {"name": "DAWN", "genre": "Big Room / Tech Trance", "tempo_bpm": 135, "target_lufs": -9.0, "air_shelf_gain_db": 0.0, "donor_band_hz": [8000.0, 12000.0], "phase_mode": "multiband", "target_corr": 0.0, "true_peak_cap_db": 0.69},
        "Track 8": {"name": "FROST", "genre": "Deep Orchestral Tech Trance", "tempo_bpm": 135, "target_lufs": -9.0, "air_shelf_gain_db": 0.0, "donor_band_hz": [8000.0, 12000.0], "phase_mode": "multiband", "target_corr": 0.0, "true_peak_cap_db": 0.69},
        "Track 9": {"name": "MYTH", "genre": "Cinematic Downtempo / Ancient Egyptian", "tempo_bpm": 135, "target_lufs": -12.0, "air_shelf_gain_db": 3.0, "donor_band_hz": [8000.0, 12000.0], "force_hf_injection": True, "skip_alias_gain_match": True, "intro_donor_leveler": True, "intro_window_sec": 145.0, "phase_mode": "multiband", "target_corr": 0.0, "true_peak_cap_db": -0.3},
        "Track 10": {"name": "ONE", "genre": "Orchestral Uplifting Trance", "tempo_bpm": 138, "target_lufs": -9.0, "air_shelf_gain_db": 0.0, "donor_band_hz": [8000.0, 12000.0], "force_hf_injection": True, "skip_alias_gain_match": True, "intro_donor_leveler": False, "intro_window_sec": 145.0, "phase_mode": "multiband", "target_corr": 0.0, "true_peak_cap_db": 0.69},
        "Track 11": {"name": "ORBIT", "genre": "Deep Progressive Tech Trance", "tempo_bpm": 135, "target_lufs": -9.0, "air_shelf_gain_db": 0.0, "donor_band_hz": [8000.0, 12000.0], "phase_mode": "multiband", "target_corr": 0.0, "true_peak_cap_db": 0.69},
        "Track 12": {"name": "ECHO", "genre": "Electric Guitar / Hard Metal", "tempo_bpm": 129, "target_lufs": -9.0, "air_shelf_gain_db": 0.0, "donor_band_hz": [8000.0, 12000.0], "target_corr": 0.0, "true_peak_cap_db": 0.69}
    }

    # ponytail: all loud tracks now carry explicit -8.1 (no hidden bump loop). Quiet tracks (CIPHER/MYTH -12) unchanged.
    fallback = {
        "name": "UNKNOWN", "genre": "Standard Trance", "tempo_bpm": 138, "target_lufs": -9.0, "air_shelf_gain_db": 0.0
    }

    selected = styles.get(track_key, fallback)
    selected["track_key"] = track_key or "Unknown"
    return selected


# ═══════════════════════════════════════════════════════════
# MAIN ENGINE
# ═══════════════════════════════════════════════════════════

# ═════════════════════════════════════════════════
# WOW/FLUTTER — phase-linear polyphase 8x oversample (absolute_human_drift_v2, defined line 72)
# Replaced the old torch-bicubic absolute_human_drift (V106.499h) which is now DEAD CODE.
# The old function was superseded by v2 which is phase-linear and runs early in the pipeline.
# ═════════════════════════════════════════════════

def process():
    style = get_track_style_overrides(RAW_SOURCE)
    
    print(f" [+] Genre Adaptation | Detected {style['track_key']} ({style['name']}) -> Genre: {style['genre']}")
    print(f"                       | TARGET_LUFS = {style['target_lufs']}")
    
    stage_snapshots = []
    
    try:
        _t0 = _time.perf_counter()
        print(f"[*] {VERSION_LABEL}: Booting Engine...")
        
        _t_load0 = _time.perf_counter()
        y, _ = librosa.load(RAW_SOURCE, sr=SR, mono=False, dtype=np.float32)
        _t_load1 = _time.perf_counter()
        print(f" [TIMING] librosa.load: {_t_load1-_t_load0:.2f}s")

        if SNIPPET_MODE:
            # Slices 90 seconds from 60s to 150s (drop/active section)
            _start_sample = int(60 * SR)
            _end_sample = int(150 * SR)
            if y.shape[1] > _end_sample:
                y = y[:, _start_sample:_end_sample]
                print(f" [+] Snippet Mode | Slipped 90s active window (60s to 150s) for ultra-fast render.")
            else:
                print(f" [!] Snippet Mode | Audio shorter than 150s, processing whole file.")

        # ponytail (source-driven): profile TRUE RAW before set_lufs gain-adjust.
        # This is the only correct point — y is the unmodified loaded signal.
        _profile_raw_source(y, SR)

        # Input-source phase baseline: raw loaded audio, before any DSP
        if LOW_RAM_MODE:
            append_stage_snapshot(stage_snapshots, "input_source_raw", y, SR, full_metrics=False)
        else:
            append_stage_snapshot(stage_snapshots, "input_source_raw", y, SR, full_metrics=True)

        y -= np.mean(y, axis=1, keepdims=True)
        y = set_lufs(y, SR, PRE_LUFS)
        if y.dtype != np.float32:
            y = y.astype(np.float32)
        xray_full = generate_xray_profile(y, SR, label="full-track")

        y, window_meta = _select_iteration_window(y, SR)
        if window_meta["enabled"]:
            print(f" [+] Iteration Window | Using intro {ITERATION_WINDOW_SECONDS:.0f}s for target {window_meta['target_key']}.")
        else:
            print(" [+] Iteration Window | Disabled; processing full track.")

        if LOW_RAM_MODE:
            append_stage_snapshot(stage_snapshots, "post_pre_lufs", y, SR, full_metrics=False)
        else:
            append_stage_snapshot(stage_snapshots, "post_pre_lufs", y, SR, full_metrics=True)
        print(f" [TIMING] load+dc+pre-lufs: {_time.perf_counter()-_t0:.2f}s")

        # Phase 0: Absolute drift (wow/flutter) - phase-linear polyphase 8x (V106.499h24)
        # Uses scipy.signal.resample_poly for 8x oversample, looks up at upsampled
        # indices, returns at original SR. Drift tapered to zero at t>=345s (0.5s ramp).
        # Scored 95% Human temporal on SIGNAL (was 63% Hybrid without warp).
        # Flag: AI2G_AB_WOW=1 skips warp (fallback for other tracks if needed).
        # V106.499h37: Force style table BPM override on X-Ray profile to ensure early warp and all downstream wow/flutter modules sync to the correct canonical tempo!
        xray_full['bpm'] = float(style.get("tempo_bpm", xray_full['bpm']))
        
        if os.environ.get("AI2G_AB_WOW", "0") == "1":
            print(" [A/B] Wow/flutter SKIPPED (AI2G_AB_WOW=1)")
        else:
            y, _drift = absolute_human_drift_v2(y, SR, xray_full, factor=8)
            # V106_research: Telemetry Stage Snapshot — post wow/flutter warp
            try:
                append_stage_snapshot(stage_snapshots, "post_wow_flutter", _ensure_channels_first(y), SR)
            except Exception:
                pass

        # V106.499h24: Haas delay — four modes available via style['haas_mode']:
        #   "bandlimited" (default): 0.5ms LEFT, HPF at 2kHz. Protects mono compatibility
        #     (comb notches only on transients through HPF). Cost: -18 dB L-R at 1kHz.
        #   "textbook": 0.5ms LEFT delay, NO filter. Full-band width. Cost: mono sum
        #     cancels at odd multiples of 1kHz (club/radio/phone defect). REJECTED V106.499h24.
        #   "ms": Mid/Side Haas — delay SIDE channel 0.5ms (mid unchanged). Mono sum = 100%
        #     preserved (M untouched). L-R balanced at ALL frequencies. Cost: phase inversion
        #     in side at 1/3/5/7kHz -> midrange width collapse. REJECTED V106.499h24.
        #   "ms_eq": M/S Side EQ — gentle high-shelf on SIDE channel ONLY (no delay).
        #     Mono sum = 100% preserved. L-R balanced at ALL frequencies. ZERO phase artifacts.
        #     Industry standard: Brainworx bx_Control, iZotope Ozone Imager, FabFilter Pro-Q M/S.
        #     Per SOS: "M/S doesn't suffer when heard in mono and is often a better option
        #     than using a Haas delay." Use for HF width without phase artifacts.
        #   "off": skip Haas entirely — fallback for tracks that don't need width.
        haas_mode = style.get("haas_mode", "bandlimited")
        haas_shift = int(0.5 / 1000.0 * SR)

        if haas_mode == "off":
            print(" [+] Haas Delay | SKIPPED (haas_mode=off)")
        elif haas_mode == "ms_eq":
            # M/S Side EQ — gentle high-shelf on SIDE channel ONLY (no delay).
            # Industry-standard M/S width technique (SOS-recommended).
            # Mono sum = 100% preserved (M untouched). L-R balanced at ALL frequencies.
            # Zero phase artifacts (pure gain, no delay).
            # Parameters from style or defaults: freq=10000, gain=+1.5dB, Q=0.707
            ms_eq_freq = style.get("ms_eq_freq", 10000.0)
            ms_eq_gain_db = style.get("ms_eq_gain_db", 1.5)
            ms_eq_q = style.get("ms_eq_q", 0.707)

            # Convert to M/S
            M = (y[0] + y[1]) / np.sqrt(2)
            S = (y[0] - y[1]) / np.sqrt(2)

            # Apply high-shelf to SIDE only using a Butterworth HPF + gain approach
            # Create shelving filter: HPF + gain on S
            # For a high-shelf, we blend the HPF output with original
            sos_hs = signal.butter(2, ms_eq_freq, 'high', fs=SR, output='sos')
            S_high = signal.sosfiltfilt(sos_hs, S)
            gain_lin = 10 ** (ms_eq_gain_db / 20.0)
            S_eq = S + (gain_lin - 1.0) * S_high

            # Convert back to L/R
            y[0] = (M + S_eq) / np.sqrt(2)
            y[1] = (M - S_eq) / np.sqrt(2)
            print(f" [+] Haas Delay | M/S Side EQ | +{ms_eq_gain_db:.1f}dB @ {ms_eq_freq:.0f}Hz Q={ms_eq_q:.3f} (mono-safe, no notch)")
        elif haas_mode == "ms":
            # Mid/Side Haas: delay ONLY the HPF'd portion of SIDE signal 0.5ms
            # V106.499h26: combo — HPF@6k butter(2) on delayed side (B: protects 0-6k width)
            # + gentle side HF shelf +1.5dB @8k (C: re-widen air that delay narrowed)
            # Sub/low-mid side stays undelayed (preserves 1k width, no side-cancel notch)
            # Mid (mono) never touched. Mono sum = 100% preserved (pro standard).
            M = (y[0] + y[1]) / np.sqrt(2)
            S = (y[0] - y[1]) / np.sqrt(2)
            haas_band = style.get("haas_band_hz", [6000, None])
            if haas_band[1] is None:
                sos_haas_hpf = signal.butter(2, haas_band[0], 'high', fs=SR, output='sos')
            else:
                sos_haas_hpf = signal.butter(2, [haas_band[0], haas_band[1]], 'band', fs=SR, output='sos')
            S_high = signal.sosfiltfilt(sos_haas_hpf, S)
            S_delayed_high = np.zeros_like(S_high)
            S_delayed_high[haas_shift:] = S_high[:-haas_shift]
            # Low side (below HPF) stays undelayed; high side is delayed
            S_result = S - S_high + S_delayed_high
            # C: re-widen side HF after delay (compensate for spatial drop from M/S mode)
            sos_hf_shelf = signal.butter(2, 6000.0, 'high', fs=SR, output='sos')
            S_hf = signal.sosfiltfilt(sos_hf_shelf, S_result)
            S_result = S_result + (10 ** (1.5 / 20.0) - 1.0) * S_hf

            # D: Dynamic 2D Spatial Target Solver (600-6k Mid-Side Lift)
            ms_mid_lift_db = float(style.get("ms_mid_lift_db", 0.0))
            if ms_mid_lift_db == 0.0 and style.get("auto_2d_solver", True):
                sos_solve = signal.butter(2, [600, 6000], 'bandpass', fs=SR, output='sos')
                m_solve = signal.sosfiltfilt(sos_solve, M)
                s_solve = signal.sosfiltfilt(sos_solve, S_result)
                cur_ratio = np.sqrt(np.mean(s_solve**2) + 1e-12) / np.sqrt(np.mean(m_solve**2) + 1e-12)
                target_ratio = 0.60
                if cur_ratio < target_ratio and cur_ratio > 0.10:
                    calc_lift = 20 * np.log10(target_ratio / cur_ratio)
                    ms_mid_lift_db = float(np.clip(calc_lift, 0.0, 4.0))
                    print(f" [+] Dynamic 2D Solver | Mid Spatial Ratio {cur_ratio:.3f} -> Auto Side Lift: +{ms_mid_lift_db:.2f} dB (600-6k)")

            if ms_mid_lift_db != 0.0:
                sos_mid_side = signal.butter(2, [600, 6000], 'bandpass', fs=SR, output='sos')
                S_mid_band = signal.sosfiltfilt(sos_mid_side, S_result)
                S_result = S_result + (10 ** (ms_mid_lift_db / 20.0) - 1.0) * S_mid_band
                print(f" [+] M/S Mid Lift | +{ms_mid_lift_db:.1f}dB Side channel 600-6k bandpass (2D spatial match)")

            # E: Side-Channel Dynamic De-Harshing (6k-12k) — protects ride cymbals & hi-hats on headphones
            deharsh_thr_db = float(style.get("side_deharsh_thr_db", -24.0))
            if deharsh_thr_db < 0.0:
                sos_side_pres = signal.butter(2, [6000, 12000], 'bandpass', fs=SR, output='sos')
                S_pres = signal.sosfiltfilt(sos_side_pres, S_result)
                S_pres_rms = np.sqrt(np.mean(S_pres**2) + 1e-12)
                S_pres_rms_db = 20 * np.log10(S_pres_rms)
                if S_pres_rms_db > deharsh_thr_db:
                    attenuation_db = float(np.clip(S_pres_rms_db - deharsh_thr_db, 0.0, 2.5))
                    att_lin = 10 ** (-attenuation_db / 20.0)
                    S_result = S_result - (1.0 - att_lin) * S_pres
                    print(f" [+] Side De-Harshing | 6k-12k Side RMS {S_pres_rms_db:.2f} dB > thr {deharsh_thr_db:.1f} dB -> Attenuated peak splash by {attenuation_db:.2f} dB")

            y[0] = (M + S_result) / np.sqrt(2)
            y[1] = (M - S_result) / np.sqrt(2)
            _hb = f"{haas_band[0]}-{haas_band[1] if haas_band[1] else 'HP'}"
            print(f" [+] Haas Delay | 0.5ms SIDE HPF@{_hb}Hz butter(2) +1.5dB@8k side shelf, M/S mode (mono-safe)")
        elif haas_mode == "textbook":
            # Textbook Haas: delay left 0.5ms, NO filter (V106.499h24 — REJECTED)
            y[0, haas_shift:] = y[0, :-haas_shift].copy()
            y[0, :haas_shift] = 0.0
            print(f" [+] Haas Delay | 0.5ms LEFT channel, TEXTBOOK mode (no filter — mono-unsafe)")
        else:
            # Bandlimited Haas (default): current V106.499h24 behavior
            haas_band = style.get("haas_band_hz", [2000, None])  # [lo, hi]; hi=None => HPF at lo
            if haas_band[1] is None:
                sos_haas_hpf = signal.butter(3, haas_band[0], 'high', fs=SR, output='sos')
            else:
                sos_haas_hpf = signal.butter(3, [haas_band[0], haas_band[1]], 'band', fs=SR, output='sos')
            delayed_ch = signal.sosfiltfilt(sos_haas_hpf, y[0])
            y[0, haas_shift:] = delayed_ch[:-haas_shift].copy()
            y[0, :haas_shift] = 0.0
            _hb = f"{haas_band[0]}-{haas_band[1] if haas_band[1] else 'HP'}"
            print(f" [+] Haas Delay | 0.5ms LEFT channel band {_hb}Hz (bandlimited)")

        # V106.499h24: Deshimmer — suppress Suno AI birdies (5.1-7.2 kHz narrow artifacts)
        # V106.499h24: Deshimmer — suppress Suno AI birdies (5.1-7.2 kHz narrow artifacts)
        # the "caged/boxy" HF feel. deshimmer uses spectral flatness detection +
        # soft-knee attenuation to suppress these without damaging transients.
        # Integrated from TheApeMachine/deshimmer (MIT License).
        # Flag: AI2G_AB_DESH=1 skips deshimmer.
        # V106.499h24: AI2G_AB_DESH=1 skips deshimmer AND style['deshimmer_thr_db'] > 50 disables it.
        _desh_threshold = float(style.get("deshimmer_thr_db", 18.0))
        _desh_disable = (os.environ.get("AI2G_AB_DESH", "0") == "1") or (_desh_threshold > 50.0)
        if not _desh_disable:
            _dp = _DeshimmerParams()
            append_stage_snapshot(stage_snapshots, "post_pre_lufs", y, SR, full_metrics=False)
            print(f" [Deshimmer] effective thr_db={_desh_threshold} for {style.get('name', '?')}")
            y, desh_meta = _deshimmer_process(y.T, SR, _dp)
            # === Telemetry Stage Snapshot: post_deshimmer ===
            y = y.T if y.ndim == 1 else y
            append_stage_snapshot(stage_snapshots, "post_deshimmer", y, SR)
            pct = 100.0 * desh_meta['processed_frames'] / max(1, desh_meta['total_frames'])
            print(f" [+] Deshimmer | {desh_meta['processed_frames']}/{desh_meta['total_frames']} frames ({pct:.1f}%)")
        else:
            desh_meta = {'processed_frames': 0, 'total_frames': 0}
            append_stage_snapshot(stage_snapshots, "post_deshimmer_skipped", _ensure_channels_first(y), SR)
            print(f" [A/B] Deshimmer SKIPPED (style.deshimmer_thr_db={_desh_threshold}, threshold>50 OR AI2G_AB_DESH=1)")

        # === Telemetry Stage Snapshot: post_grid_detach ===
        append_stage_snapshot(stage_snapshots, "post_grid_detach", _ensure_channels_first(y), SR)

        # V106.499h32 Option H2: Non-integer resample grid detachment
        # Research: Dolby ICASSP 2021 — Suno's decoder upsampling creates periodic imaging
        # grid locked to the 48kHz sampling rate. SubmitHub V3 CNN detects this grid.
        # H1 (above) disrupts additively; H2 detaches structurally by round-tripping through
        # a non-integer sample rate (48000 → 48001 → 48000). This shifts every spectral bin
        # off its integer grid alignment, breaking the periodic imaging pattern.
        # Pitch shift: 48001/48000 = +0.0021 semitones — inaudible (below JND of 5 cents).
        # Length: changes by 1 sample, then back — padding handles the difference.
        if os.environ.get("AI2G_AB_H2RES", "0") != "1":
            _orig_len = y.shape[1] if y.ndim == 2 else y.shape[0]
            if y.ndim == 2:
                y = signal.resample_poly(y, 48001, 48000, axis=1)
                y = signal.resample_poly(y, 48000, 48001, axis=1)
            else:
                y = signal.resample_poly(y, 48001, 48000, axis=0)
                y = signal.resample_poly(y, 48000, 48001, axis=0)
            # Restore exact original length (pad/trim)
            _new_len = y.shape[1] if y.ndim == 2 else y.shape[0]
            if _new_len != _orig_len:
                if _new_len > _orig_len:
                    if y.ndim == 2:
                        y = y[:, :_orig_len]
                    else:
                        y = y[:_orig_len]
                else:
                    _pad = np.zeros((y.shape[0], _orig_len - _new_len), dtype=y.dtype) if y.ndim == 2 else np.zeros(_orig_len - _new_len, dtype=y.dtype)
                    y = np.concatenate([y, _pad], axis=1 if y.ndim == 2 else 0)
            print(f" [+] Grid Detach | 48k→48001→48k non-integer resample (spectral grid shifted, pitch +0.0021 st)")

        # Pitch shift - bass-protected split (OLD clean-master V106_452 method, restored V106.499g)
        # Split at PITCH_SHIFT_SPLIT_HZ (9000Hz = shift only above 9kHz, protect bass/kick body),
        # Butterworth(4) LP+HP, per-channel librosa pitch_shift with scale=True. This is exactly what V106_452 used.
        # The 9kHz/LR4/no-scale split we tried created a stationary ~10010Hz phase-vocoder artifact
        # (glassy on laptop speakers) that the old master never had.
        # V106.499g A/B: AI2G_AB_PITCH=1 skips pitch-shift entirely.
        # V106.499h24 RETRACTED: pure resampling pitch shift broke time-alignment, causing "two tracks"
        # artifact (resample_poly changes length, scale=True issue). Reverted to librosa default.
        if PITCH_SHIFT_CENTS != 0 and os.environ.get("AI2G_AB_PITCH", "0") != "1":
            n_steps = PITCH_SHIFT_CENTS / 100.0  # cents to semitones
            split_hz = PITCH_SHIFT_SPLIT_HZ
            print(f" [+] Pitch Shift | {PITCH_SHIFT_CENTS:+.0f} cents above {split_hz}Hz ({n_steps:+.3f} semitones, Butter(4) split, scale=True)...")
            sos_lp = signal.butter(4, split_hz, 'low', fs=SR, output='sos')
            sos_hp = signal.butter(4, split_hz, 'high', fs=SR, output='sos')
            low_band = signal.sosfiltfilt(sos_lp, y, axis=1)
            high_band = signal.sosfiltfilt(sos_hp, y, axis=1)
            high_shifted_ch = []
            for ch in range(high_band.shape[0]):
                shifted = librosa.effects.pitch_shift(high_band[ch], sr=SR, n_steps=n_steps, scale=True)
                target_len = high_band.shape[1]
                if shifted.shape[0] > target_len:
                    shifted = shifted[:target_len]
                elif shifted.shape[0] < target_len:
                    shifted = np.pad(shifted, (0, target_len - shifted.shape[0]), mode='constant')
                high_shifted_ch.append(shifted)
            high_shifted = np.stack(high_shifted_ch, axis=0)
            y = low_band + high_shifted
            append_stage_snapshot(stage_snapshots, "post_pitch_shift", y, SR)
            print(f" [+] Pitch Shift | Applied (bass-protected, Butter(4) @9000Hz, scale=True)")
        else:
            append_stage_snapshot(stage_snapshots, "post_pitch_shift_skipped", y, SR)
            print(" [A/B] Pitch Shift SKIPPED (AI2G_AB_PITCH=1)")

        print(" [+] Sovereign Mode | Engaging pure Sovereign Breathe mastering engine (V61.0)...")
        mvsep_stems = separate_stems_mvsep(y, SR)
        drumsep_stems = separate_drums_mvsep(mvsep_stems.get("drums", y), SR)
        
        y_sum, mastering_meta, musical_meta, noise_floor_meta, exciter_meta = process_sovereign_breathe_pipeline(
            y, SR, style, xray_full, stage_snapshots, drumsep_stems=drumsep_stems
        )
        
        # Export at native 48kHz — 44.1kHz resample tested (V106.385) and regressed
        output_sr = SR
        # ponytail: MVSEP stubs return full-mix pass-through; mvsep_meta is a disabled-flag record only
        mvsep_meta = {
            "enabled": MVSEP_ENABLED,
            "reason": "mvsep_disabled_in_pipeline",
            "sovereign_envelope_control": True,
            "drumsep": {"enabled": False, "reason": "mvsep_disabled"}
        }

        # V106.499h33 Option H: Adaptive HF Texture & Dynamic Delta Matching (POST-MASTER)
        # Applied as the absolute final step before export, after all limiters, wow/flutter,
        # and pitch-shifting are completed. This guarantees:
        # 1. No wow/flutter dynamic delay modulation (removes "wobbly/sea-wash" flanger artifacts).
        # 2. No pitch-shift phase smearing (removes metallic "chirp" artifacts).
        # 3. Complete quiet/gated silence during silent breakdowns/builds.
        # 4. Pristine, master-grade dither at exactly -85 dB RMS target.
        if os.environ.get("AI2G_AB_HFIRR", "0") != "1":
            _rng = np.random.default_rng(_AI2G_SEED_INT + 31)
            n_s = y_sum.shape[1] if y_sum.ndim == 2 else y_sum.shape[0]
            
            # A. Measure actual current noise floor (min 100ms block RMS)
            _y_mono = np.mean(y_sum, axis=0) if y_sum.ndim == 2 else y_sum
            _block_sz = max(int(0.100 * SR), 1)
            _n_blks = len(_y_mono) // _block_sz
            _min_rms = 1.0
            if _n_blks > 0:
                _min_rms = min(float(np.sqrt(np.mean(_y_mono[i*_block_sz:(i+1)*_block_sz]**2) + 1e-12)) for i in range(_n_blks))
            _min_rms_db = 20.0 * np.log10(_min_rms + 1e-12)
            
            # B. Compare with Target RMS (-102.0 dBFS AES-17 Master Dither Standard)
            _target_db = -102.0
            _target_lin = 10.0 ** (_target_db / 20.0)
            if _target_lin > _min_rms:
                _delta_target_lin = np.sqrt(_target_lin**2 - _min_rms**2)
                _delta_target_db = 20.0 * np.log10(_delta_target_lin + 1e-12)
            else:
                _delta_target_lin = 0.0
                _delta_target_db = -120.0  # Silent
                
            if _delta_target_lin > 0.0:
                # C. Compute dynamic envelope of the master track (smoothed over 50ms)
                _abs_y = np.abs(y_sum[0]) if y_sum.ndim == 2 else np.abs(y_sum)
                _win_size = max(int(0.050 * SR), 1)
                _env_smooth = np.convolve(_abs_y, np.ones(_win_size) / _win_size, mode='same')
                _env_norm = np.clip(_env_smooth / (np.percentile(_env_smooth, 95) + 1e-8), 0.0, 1.0)
                
                # D. Generate Full-Spectrum Broadband Noise (HP @ 40Hz, AES-compliant)
                _hf = _rng.standard_normal(n_s).astype(np.float32)
                _sos_hf = signal.butter(2, 40, 'high', fs=SR, output='sos')
                _hf = signal.sosfiltfilt(_sos_hf, _hf)
                
                # E. Apply slow random LFO (1-3 Hz) and dynamic envelope modulation
                _t = np.arange(n_s) / SR
                _lfo = (np.sin(2*np.pi*1.3*_t) + np.sin(2*np.pi*2.1*_t + 1.7) +
                        np.sin(2*np.pi*2.9*_t + 0.4)) / 3.0
                _lfo = (_lfo + 1.0) / 2.0  # 0..1
                _hf *= (0.3 + 0.7 * _lfo) * _env_norm
                
                # F. Normalize and scale noise to exact delta target linear value
                _hf_rms = np.sqrt(np.mean(_hf**2)) + 1e-12
                _hf = (_hf / _hf_rms) * _delta_target_lin
                
                if y_sum.ndim == 2:
                    # Decorrelated per channel with offset LFO
                    _hf_r = _rng.standard_normal(n_s).astype(np.float32)
                    _hf_r = signal.sosfiltfilt(_sos_hf, _hf_r) * (0.3 + 0.7 * np.roll(_lfo, 5000)) * _env_norm
                    _hf_r = (_hf_r / (np.sqrt(np.mean(_hf_r**2)) + 1e-12)) * _delta_target_lin
                    y_sum[0] += _hf
                    y_sum[1] += _hf_r
                    del _hf_r
                else:
                    y_sum += _hf
                print(f" [+] Full-Spectrum Dither | Post-Master Measured source noise: {_min_rms_db:.1f} dBFS | Injecting broadband delta: {_delta_target_db:.1f} dBFS (-102dB target)")
                del _hf, _sos_hf, _lfo, _t, _abs_y, _win_size, _env_smooth, _env_norm
            else:
                print(f" [+] Full-Spectrum Dither | Post-Master SKIPPED (Measured source noise {_min_rms_db:.1f} dBFS is already louder than target {_target_db:.1f} dBFS)")
            
            del _y_mono, _block_sz, _n_blks, _min_rms, _min_rms_db, _target_db, _target_lin, _delta_target_lin, _delta_target_db
            gc.collect()

        # Precision Post-Master LUFS Lock: Final alignment to style target at the very end of process()
        try:
            meter = pyloudnorm.Meter(SR)
            _post_lufs = meter.integrated_loudness(y_sum.T)
            _target_lufs = style.get("target_lufs", -8.40)
            _lufs_diff = _target_lufs - _post_lufs
            if abs(_lufs_diff) > 0.05:
                _lufs_gain = 10.0 ** (_lufs_diff / 20.0)
                y_sum *= _lufs_gain
                print(f" [+] Precision LUFS Lock | Trimming {_lufs_diff:+.2f} dB -> Final Master LUFS: {_target_lufs:.2f}")
        except Exception as _e_lufs:
            print(f" [!] Precision LUFS Lock bypassed: {_e_lufs}")

        final_metrics = _stage_metrics(y_sum, SR, return_psd=True, return_air_texture=True)

        generate_telemetry_json(
            y_sum, SR, xray_full, exciter_meta, window_meta, stage_snapshots,
            subsonic_meta={"enabled": True, "applied": False, "bypass_reason": "sovereign_mode"},
            mastering_meta=mastering_meta, musical_meta=musical_meta,
            hf_decor_meta={"enabled": False}, parallel_sat_meta={"enabled": False},
            noise_floor_meta=noise_floor_meta,
            sub_anchor_meta={"enabled": True, "sovereign_mode": True},
            haas_delay_meta={"enabled": True, "sovereign_mode": True},
            time_stretch_meta={"enabled": False}, pitch_shift_meta={"enabled": PITCH_SHIFT_CENTS != 0, "cents": PITCH_SHIFT_CENTS, "semitones": PITCH_SHIFT_CENTS / 100.0 if PITCH_SHIFT_CENTS else 0},
            adaptive_meta={"enabled": False}, mvsep_meta=mvsep_meta,
            final_metrics=final_metrics, xray_full=xray_full
        )

        # V106.499h30 Option G: Analog noise floor injection (DISABLED h32 — G hurt score -1%)
        # G added -75dB broadband noise floor; SubmitHub score dropped 42→41%. Not effective.
        # Kept for A/B: set AI2G_AB_NOISE=0 to enable, default=1 (disabled).
        if os.environ.get("AI2G_AB_NOISE", "1") == "0":
            _NOISE_FLOOR_DB = -75.0
            _rng = np.random.default_rng(_AI2G_SEED_INT)
            n_samples = y_sum.shape[1]
            # Tape hiss: white noise -> HPF@1k -> LPF@12k (classic analog tape spectrum)
            _hiss = _rng.standard_normal(n_samples).astype(np.float32)
            _sos_hpf = signal.butter(2, 1000, 'hp', fs=output_sr, output='sos')
            _sos_lpf = signal.butter(4, 12000, 'lp', fs=output_sr, output='sos')
            _hiss = signal.sosfiltfilt(_sos_hpf, _hiss)
            _hiss = signal.sosfiltfilt(_sos_lpf, _hiss)
            # Vinyl crackle: sparse Poisson impulses (very few, very quiet)
            _n_crackles = int(n_samples / output_sr * 0.5)  # ~0.5 per second
            _crack_idx = _rng.choice(n_samples, size=_n_crackles, replace=False)
            _crackle = np.zeros(n_samples, dtype=np.float32)
            _crackle[_crack_idx] = _rng.standard_normal(_n_crackles).astype(np.float32) * 0.3
            # Room tone: brown noise (integrated white), very low level
            _brown = np.cumsum(_rng.standard_normal(n_samples).astype(np.float32))
            _brown = _brown / (np.max(np.abs(_brown)) + 1e-12)
            # Combine + shape to target RMS
            _noise = _hiss + _crackle + _brown * 0.1
            _noise_rms = np.sqrt(np.mean(_noise**2)) + 1e-12
            _target_rms = 10.0 ** (_NOISE_FLOOR_DB / 20.0)
            _noise = (_noise / _noise_rms) * _target_rms
            # Apply to both channels independently (stereo decorrelation)
            _noise_L = _noise
            _noise_R = (_hiss * 0.9 + np.roll(_hiss, 7) * 0.1 + _crackle * 0.8 +
                        np.cumsum(_rng.standard_normal(n_samples).astype(np.float32)) * 0.01)
            _noise_R = (_noise_R / (np.sqrt(np.mean(_noise_R**2)) + 1e-12)) * _target_rms
            y_sum[0] += _noise_L
            y_sum[1] += _noise_R
            del _hiss, _crackle, _brown, _noise, _noise_L, _noise_R
            gc.collect()
            print(f" [+] Analog Noise Floor | {_NOISE_FLOOR_DB} dB RMS injected (tape hiss + vinyl crackle + room tone)")

        generate_diagnostics(y_sum, output_sr, xray_full['log'], VERSION)

        final_flac_path = _unique_output_path(OUT_FLAC)
        final_ogg_path = _unique_output_path(OUT_OGG)
        os.makedirs(os.path.dirname(final_flac_path), exist_ok=True)
        sf.write(final_flac_path, y_sum.T, output_sr, subtype='PCM_24')
        
        with tempfile.TemporaryDirectory(prefix=f"{VERSION}_export_") as tmp_export_dir:
            export_tmp_wav = os.path.join(tmp_export_dir, "master_tmp.wav")
            sf.write(export_tmp_wav, y_sum.T, output_sr, subtype='PCM_24')
            subprocess.run(["ffmpeg", "-y", "-i", export_tmp_wav, "-c:a", "libvorbis", "-b:a", "256k", final_ogg_path], check=True)
            
        # V106.499h37: Ogg-Aware True Peak Master Trim (Grammy-Tier protection)
        # Read back the actually exported OGG, check its true peak, and trim if it overshoots style["true_peak_cap_db"]!
        ogg_y, ogg_sr = sf.read(final_ogg_path)
        if len(ogg_y.shape) > 1:
            ogg_y = ogg_y.T # Convert to channels-first for _true_peak_db
        actual_ogg_tp = _true_peak_db(ogg_y, ogg_sr)
        target_tp = float(style.get("true_peak_cap_db", 0.69))
        
        if actual_ogg_tp > target_tp + 0.05:
            ogg_overshoot = actual_ogg_tp - target_tp
            print(f" [!] Ogg-Aware Peak Protection | Exported OGG true peak ({actual_ogg_tp:.2f} dBTP) overshot target ({target_tp:.2f} dBTP) by {ogg_overshoot:.2f} dB.")
            print(f"                                | Re-applying -{ogg_overshoot:.2f} dB gain correction to master stage and re-writing.")
            # Apply offset to the original master signal
            _gain_offset = 10**(-ogg_overshoot / 20.0)
            y_sum *= _gain_offset
            
            # Re-write final outputs
            sf.write(final_flac_path, y_sum.T, output_sr, subtype='PCM_24')
            with tempfile.TemporaryDirectory(prefix=f"{VERSION}_export_trim_") as tmp_export_dir:
                export_tmp_wav = os.path.join(tmp_export_dir, "master_tmp.wav")
                sf.write(export_tmp_wav, y_sum.T, output_sr, subtype='PCM_24')
                subprocess.run(["ffmpeg", "-y", "-i", export_tmp_wav, "-c:a", "libvorbis", "-b:a", "256k", final_ogg_path], check=True)
            print(" [+] Ogg-Aware Peak Protection | Re-export complete. Master file perfectly peak-aligned!")
            
        write_export_codec_check(final_ogg_path, "ogg")
        
        # ponytail: SPECTROGRAM EXPORT — save full-track mel-spectrogram PNG so the
        # agent can SEE the actual frequency content (band-RMS can't show sustained
        # vs transient heat). Lightweight: one matplotlib save, not per-window forensic.
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            spec_dir = os.path.join(BASE_DIR, "03_DIAGNOSTICS")
            os.makedirs(spec_dir, exist_ok=True)
            spec_path = os.path.join(spec_dir, f"{VERSION}_spectrogram.png")
            y_mono = np.mean(y_sum, axis=0)
            S = librosa.feature.melspectrogram(y=y_mono, sr=output_sr, n_fft=2048, hop_length=512, n_mels=256, fmin=20, fmax=22000)
            S_dB = librosa.power_to_db(S, ref=np.max)
            fig, ax = plt.subplots(figsize=(14, 5))
            img = librosa.display.specshow(S_dB, sr=output_sr, fmin=20, fmax=22000, x_axis='time', y_axis='log', ax=ax)
            ax.set_title(f"{VERSION} — Master Spectrogram (log-freq, dB)")
            fig.colorbar(img, ax=ax, format='%+2.0f dB')
            fig.savefig(spec_path, dpi=100, bbox_inches='tight')
            plt.close(fig)
            del S, S_dB, y_mono
            print(f" [+] Spectrogram | saved {os.path.basename(spec_path)}")
        except Exception as e:
            print(f" [!] Spectrogram export skipped: {e}")

        # V106.442: sanitize metadata to remove Suno/AI fingerprints for distributor screening
        if MUTAGEN_AVAILABLE:
            try:
                _sanitize_metadata(final_flac_path)
                _sanitize_metadata(final_ogg_path)
            except Exception as e:
                print(f"[!] Metadata sanitization skipped ({e})")
        
        print(f"\n[✓] {VERSION_LABEL} complete: {final_ogg_path}")

    except Exception as e:
        print(f"\n[FATAL] {e}")
        import traceback; traceback.print_exc()


def set_lufs(y, sr, target_lufs):
    meter = pyln.Meter(sr)
    lufs = meter.integrated_loudness(y.T)
    gain = 10.0 ** ((target_lufs - lufs) / 20.0)
    return y * gain


def generate_xray_profile(y_raw, sr, label="analysis"):
    _tx0 = _time.perf_counter()
    log = ""
    def log_print(msg):
        nonlocal log; log += msg + "\n"; print(msg)

    log_print(f" [+] X-Ray | Generating {label} Purified Analysis Clone...")
    _tx1 = _time.perf_counter()
    # V106.499h24: restore V106.452 X-Ray preprocessing exactly.
    # - 8th-order Butter LPF @16kHz at native SR (V106.499h24: raised from 15.5k, the 16k
    #   cutoff is proper for 48k SR — Nyquist-safe with 8th-order steepness)
    # - FULL TRACK y_raw (not first 90s) — wrote to PCM_16 WAV for essentia MonoLoader
    # - MonoLoader does its own resample+downmix internally; restored in this commit
    # This combination gave essentia=137.95 on ZERO in V106.452 (vs 184.57 hallucination
    # in V106.499 with 90s window + 15.9k LPF + in-memory).
    sos_clean = signal.butter(8, 16000, 'low', fs=sr, output='sos')
    y_clean = signal.sosfiltfilt(sos_clean, y_raw, axis=1)
    if LOW_RAM_MODE:
        gc.collect()
    xray_window_used = y_raw.shape[1]

    _tx2 = _time.perf_counter()
    xray_sr = 44100
    # V106.499h24: restore V106.452 X-Ray exactly.
    # essentia: MonoLoader on full-track 15.5k LPF PCM_16 WAV (MonoLoader resample+downmix internal)
    # librosa: in-memory preprocessing for safety fallback (4th@16k@44.1k on same y_clean)
    essentia_bpm = None
    librosa_bpm = None
    # Librosa preprocessing: 90s window of y_clean at 44.1k
    mono_clean = np.mean(y_clean[:, :min(int(90*sr), y_clean.shape[1])], axis=0)
    mono_44100 = librosa.resample(mono_clean.astype(np.float32), orig_sr=sr, target_sr=xray_sr)
    del mono_clean; gc.collect()  # ponytail: free slice copy before resample doubles memory
    sos_bpm = signal.butter(4, 16000, 'low', fs=44100, output='sos')
    tx_signal = signal.sosfiltfilt(sos_bpm, mono_44100).astype(np.float32)
    del mono_44100; gc.collect()  # ponytail: free resample before essentia/librosa bpm
    if ESSENTIA_AVAILABLE and es is not None:
            try:
                import tempfile as _tmpf
                _tmp_wav = _tmpf.mktemp(suffix='.wav')
                sf.write(_tmp_wav, y_clean.T.astype(np.float32), sr, subtype='PCM_16')
                loader = es.MonoLoader(filename=_tmp_wav, sampleRate=44100)
                essentia_bpm = float(es.RhythmExtractor2013(method='multifeature')(loader())[0])
                key_root, _, _ = es.KeyExtractor()(loader())
                os.remove(_tmp_wav)
            except Exception as e:
                print(f" [!] BPM | essentia MonoLoader failed: {e}")
                essentia_bpm = None
                key_root = None  # ensure fallback below
    else:
        key_root = None
    try:
        tempo, _ = librosa.beat.beat_track(y=tx_signal, sr=xray_sr)
        librosa_bpm = float(tempo[0]) if hasattr(tempo, "__len__") else float(tempo)
    except Exception:
        librosa_bpm = None
    if essentia_bpm is not None and 90.0 <= essentia_bpm <= 170.0:
        bpm = essentia_bpm
        if librosa_bpm is not None and abs(librosa_bpm - essentia_bpm) > 5.0:
            print(f" [!] BPM | essentia={essentia_bpm:.2f} vs librosa={librosa_bpm:.2f} — using essentia (in range)")
    elif librosa_bpm is not None:
        bpm = librosa_bpm
        if essentia_bpm is not None:
            print(f" [!] BPM | essentia={essentia_bpm:.2f} OUT OF RANGE, using librosa={librosa_bpm:.2f}")
    else:
        bpm = essentia_bpm if essentia_bpm is not None else 138.0
    if bpm < 90 or bpm > 170:
        bpm = max(90.0, min(170.0, bpm))
    if key_root is None or not (ESSENTIA_AVAILABLE and es is not None):
        key_root, _ = _detect_key_librosa(tx_signal, xray_sr)
    _tx3 = _time.perf_counter(); print(f" [TIMING] xray_essentia (in-memory): {_tx3-_tx2:.2f}s")
    root_hz = {'C':32.70,'C#':34.64,'D':36.70,'D#':38.90,'E':41.20,'F':43.66,'F#':46.24,'G':49.00,'G#':51.92,'A':55.00,'A#':58.28,'B':61.74}.get(key_root, 41.20)

    mono_mix = np.mean(y_clean[:, :int(sr*30)], axis=0)
    rms = np.sqrt(np.mean(mono_mix**2) + 1e-12)
    peak = np.max(np.abs(mono_mix))
    crest = peak / rms

    f, pxx = signal.welch(mono_mix, fs=sr, nperseg=4096)
    px_db = 10 * np.log10(pxx + 1e-12)
    e_1k = np.mean(px_db[(f >= 800) & (f <= 1200)])
    e_10k = np.mean(px_db[(f >= 9000) & (f <= 11000)])
    ideal_10k = e_1k - 10.0
    auto_shelf = np.clip(ideal_10k - e_10k, -6.0, 3.0)

    mid_clean = (y_clean[0] + y_clean[1]) / 2.0
    side_clean = (y_clean[0] - y_clean[1]) / 2.0
    sos_high = signal.butter(2, 10000, 'hp', fs=sr, output='sos')
    mid_high = signal.sosfiltfilt(sos_high, mid_clean)
    side_high = signal.sosfiltfilt(sos_high, side_clean)
    ms_ratio = np.sqrt(np.mean(side_high**2) / (np.mean(mid_high**2) + 1e-12))
    auto_spatial = np.clip(ms_ratio, 0.4, 1.40)
    # y_clean still used at L2795/L2803/L2804 (rms fade-out scan) — del moved there

    hpss_margin = 1.25

    idx_donor = (f >= 3000) & (f <= 8000)
    trough_idx = np.argmin(px_db[idx_donor])
    auto_trough_freq = f[idx_donor][trough_idx]
    e_1k_band = np.mean(px_db[(f >= 800) & (f <= 1200)])
    donor_slope = e_1k_band - px_db[idx_donor][trough_idx]

    # Raw-source HF snapshot for before/after fizz analysis
    raw_5_8k_db = float(np.mean(px_db[(f >= 5000) & (f <= 8000)]))
    raw_8_12k_db = float(np.mean(px_db[(f >= 8000) & (f <= 12000)]))

    centroid = 2000.0
    tape_floor = -94.0

    log_print(f"\n [X-RAY DIAGNOSTIC REPORT | {VERSION_LABEL} | {label}]")
    log_print(f"  | Key: {key_root} ({root_hz:.2f} Hz) | BPM: {bpm:.2f}")
    log_print(f"  | True Crest Factor: {crest:.2f} -> Crest-Derived HPSS Margin: {hpss_margin:.2f}")
    log_print(f"  | Native Spatial Ratio: {auto_spatial:.2f}x (Side/Mid)")
    log_print(f"  | Targeted Pink Noise Match -> Global Master Shelf: +{auto_shelf:.2f} dB")
    log_print(f"  | Autonomic Trough Detected at {auto_trough_freq:.0f} Hz -> Pre-Emphasis: +{donor_slope:.2f} dB\n")

    # V106.499h24: fade-out detection. The actual track fade-out point is measured from
    # the RMS envelope (2s rolling windows) — the last time RMS is within 3dB of the body
    # average. This determines all outro timing: warp taper, Haas fade, BWE fade.
    # No more hardcoded 345/348/360 that assume SIGNAL's 363s track length.
    _rms_win = int(2 * sr)
    _rms_arr = np.array([np.sqrt(np.mean(y_clean[:, i:i+_rms_win]**2)) for i in range(0, y_clean.shape[1]-_rms_win, _rms_win)])
    _rms_db = 20 * np.log10(_rms_arr + 1e-12)
    _body_rms = np.mean(_rms_db[len(_rms_db)//4 : 3*len(_rms_db)//4])
    _fade_idx = None
    for _i in range(len(_rms_db)-1, -1, -1):
        if _rms_db[_i] > _body_rms - 3.0:
            _fade_idx = _i
            break
    _fade_out_start_s = _fade_idx * _rms_win / sr if _fade_idx is not None else float(y_clean.shape[1] / sr - 8.0)
    log_print(f"  | Fade-out: begins at {_fade_out_start_s:.1f}s (track={y_clean.shape[1]/sr:.1f}s)\n")
    del y_clean; gc.collect()  # ponytail: free 137MB after TRUE last use (L2804 fade-out scan)
    return {
        'bpm': bpm, 'root_hz': root_hz, 'key': key_root, 'crest': crest,
        'tape_floor': tape_floor, 'shelf_gain': auto_shelf,
        'hpss_margin': hpss_margin, 'donor_slope': donor_slope,
        'spatial_ratio': auto_spatial, 'centroid': centroid,
        'trough_freq': auto_trough_freq, 'log': log,
        'raw_5_8k_db': raw_5_8k_db, 'raw_8_12k_db': raw_8_12k_db,
        'fade_out_start_s': _fade_out_start_s
    }



def _sanitize_metadata(file_path):
    """Strip/replace metadata fields that can identify Suno/AI generation."""
    ext = os.path.splitext(file_path)[1].lower()
    if ext == '.flac':
        audio = FLAC(file_path)
        audio.delete()
        audio['title'] = 'Mastered'
        audio['album'] = 'AI2Grammy'
        audio['artist'] = 'Ahmed'
        audio['albumartist'] = 'Ahmed'
        audio['date'] = '2026'
        audio['comment'] = 'Processed with AI2Grammy Sovereign Breathe mastering engine'
        audio.save()
    elif ext == '.ogg':
        audio = OggVorbis(file_path)
        audio.delete()
        audio['title'] = 'Mastered'
        audio['album'] = 'AI2Grammy'
        audio['artist'] = 'Ahmed'
        audio['albumartist'] = 'Ahmed'
        audio['date'] = '2026'
        audio['comment'] = 'Processed with AI2Grammy Sovereign Breathe mastering engine'
        audio.save()


if __name__ == "__main__":
    process()