# Determinism receipt — 2026-11-16 — BIT-IDENTICAL

Purpose: proof for Canonical interview E2 that the Sovereign DSP pipeline is
reproducible, and hardening receipt for moving thread pins above library imports.

## Test

- Command (run twice, identical):
  `python sovereign_dsp.py --source _det_source.wav --snippet`
- Input: synthetic 180 s stereo test tone (`_det_source.wav`, SHA-256
  `5197024de41b83a8e645a74fc61b9b74f47367a7dabd0bd6205c2e3e8f7ed82a`), snippet window
  60 s to 150 s, `AI2G_SEED=0`.
- Runs: 2026-11-16 12:59:20 and 13:02:45 local. Render times 260.2 s and 200.4 s.
- Both runs exited 0; OGG export checks passed.

## Result

| Artifact | Run A | Run B |
|---|---|---|
| FLAC master SHA-256 | `7ba36322b828941d5361e14abfc102cd07328d5a3917f4a12a046391bcbb525b` | same |
| FLAC size (bytes) | 20692212 | 20692212 |
| X-Ray report text | identical (diff empty) | identical |
| Telemetry JSON | 461 fields, 0 differences | 0 differences |

Verdict: byte-for-byte identical audio masters plus identical measurement reports on this
machine, environment and flag set.

## Environment (pinned)

- Windows 10, Python 3.11.9
- numpy 2.4.6, scipy 1.17.1, librosa 0.11.0, soundfile 0.14.0, numba 0.68.1,
  pedalboard 0.9.26, pyloudnorm 0.2.0
- Env pins now set before imports in `sovereign_dsp.py`:
  `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`,
  `NUMEXPR_NUM_THREADS=1`, `PYTHONHASHSEED=0` (the last only matters if set before the
  interpreter starts).
- Change made for this test: pins moved from lines ~104-110 to lines 5-11 (V106.500h46),
  so BLAS/FFT backends read them at load time.

## Scope of the claim

This proves determinism on one machine with fixed library versions and flags. It does not
prove cross-platform byte identity (Colab vs Windows may still differ in LSB-level floats),
and the old archived pair `_diff_baseline_164457.json` / `_diff_modified_233339.json`
remains a variant-vs-baseline comparison, not a determinism proof.

Side effect to know: because the thread cap now actually takes effect, fresh renders can
differ from older masters at the last-bit float level. Audible output is unchanged; do not
mix pre-harden and post-harden masters when comparing A/B scores without noting the change.

## Files here

- Two FLAC masters (A and B), two OGG exports, input WAV, both X-Ray reports, both
  telemetry JSONs, OGG export checks, spectrogram, all under
  `sovereign-dsp/receipts/2026-11-16_bit_identical/`.