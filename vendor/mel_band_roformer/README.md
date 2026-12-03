# vendor/mel_band_roformer: Standalone Mel-Band RoFormer PyTorch Model

last updated: 2026-12-03

This folder vendors the standalone PyTorch architecture for Mel-Band RoFormer
vocal separation (`MelBandRoformer`) and its pure-NumPy Mel filterbank helper,
originally implemented by Phil Wang (`lucidrains/BS-RoFormer`, MIT) and adapted
for vocal separation in
[KimberleyJensen/Mel-Band-Roformer-Vocal-Model](https://github.com/KimberleyJensen/Mel-Band-Roformer-Vocal-Model)
(with `mel_converter.py` adapted from `librosa`, ISC).

Vendoring these two files lets `bench/prep_audio.py` load
`MelBandRoformer_fp16.safetensors` directly with fixed full-song overlap-add and
exact linear residual subtraction (`inst = mix - vocals`), with zero runtime
dependency on external `ComfyUI-MelBandRoFormer` custom nodes.

## What is here

| path | whose | what |
|---|---|---|
| `LICENSE` | upstream MIT + ISC | MIT license for `mel_band_roformer.py` and ISC notice for `mel_converter.py` |
| `mel_band_roformer.py` | upstream (`lucidrains` / `KimberleyJensen`) | `MelBandRoformer` PyTorch model (STFT, Mel band-split, axial RoPE Transformers, complex mask estimator) |
| `mel_converter.py` | upstream (`librosa` subset) | Pure-NumPy `librosa_mel_fn` so `MelBandRoformer` needs no `librosa` install |
| `__init__.py` | ours | Exports `MelBandRoformer` |
| `README.md` | ours | Provenance and consumer notes |

## Who reads it

- [`bench/_lib/audio_prep.py`](../../bench/_lib/audio_prep.py) imports `MelBandRoformer` to run full-song `44.1 kHz` float32 stereo vocal separation.
- [`bench/check_prep_audio.py`](../../bench/check_prep_audio.py) verifies the model architecture instantiation and state-dict schema on CPU.
