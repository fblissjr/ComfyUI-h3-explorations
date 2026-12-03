# vendor/mel_band_roformer: Standalone Mel-Band RoFormer & BS-RoFormer PyTorch Models

last updated: 2026-12-03

This folder vendors the standalone PyTorch inference architectures for both
**Mel-Band RoFormer** (`MelBandRoformer`, including MSST `skip_connection`
support) and **Band-Split RoFormer** (`BSRoformer`), plus a pure-NumPy Mel
filterbank helper, originally implemented by Phil Wang (`lucidrains/BS-RoFormer`,
MIT) and adapted for music source separation in
[KimberleyJensen/Mel-Band-Roformer-Vocal-Model](https://github.com/KimberleyJensen/Mel-Band-Roformer-Vocal-Model)
and `coderef/ethanfel_ComfyUI-MelBandRoFormer` (with `mel_converter.py` adapted
from `librosa`, ISC).

Vendoring these files lets `bench/prep_audio.py` load any Mel-Band RoFormer or
BS-RoFormer checkpoint (`MelBandRoformer_fp16.safetensors`, `Kim FT v2`,
`BS-RoFormer revive`, `becruily` Karaoke, 4-stem checkpoints, etc.) directly
via state-dict auto-config inference, batched fixed overlap-add, and exact
linear residual subtraction (`inst = mix - vocals`), with zero runtime
dependency on external ComfyUI custom nodes.

## What is here

| path | whose | what |
|---|---|---|
| `LICENSE` | upstream MIT + ISC | MIT license for `mel_band_roformer.py` & `bs_roformer.py` and ISC notice for `mel_converter.py` |
| `mel_band_roformer.py` | upstream (`lucidrains` / `KimberleyJensen`) | `MelBandRoformer` PyTorch model (Mel band-split, axial RoPE Transformers, optional dense `skip_connection`, complex mask estimator) |
| `bs_roformer.py` | upstream (`lucidrains/BS-RoFormer` 0.4.1) | `BSRoformer` PyTorch model sharing `BandSplit`, `MaskEstimator`, `RMSNorm`, and `Transformer` |
| `mel_converter.py` | upstream (`librosa` subset) | Pure-NumPy `librosa_mel_fn` so `MelBandRoformer` needs no `librosa` install |
| `__init__.py` | ours | Exports `MelBandRoformer` and `BSRoformer` |
| `README.md` | ours | Provenance and consumer notes |

## Who reads it

- [`bench/_lib/audio_prep.py`](../../bench/_lib/audio_prep.py) imports `MelBandRoformer` and `BSRoformer` with automatic checkpoint architecture inference for full-song `44.1 kHz` float32 stereo separation.
- [`bench/check_prep_audio.py`](../../bench/check_prep_audio.py) verifies both model architectures, auto-config inference, batched OLA parity, and state-dict loading on CPU.
