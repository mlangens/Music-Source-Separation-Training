# Choose the next stem after listening

This terminal example keeps one BS-RoFormer session open for a whole song.
Ask for piano, listen to it, then decide whether to try bass or saxophone.
Only the requested head runs on each pass. If all the targets are known
in advance, use ordinary multi-stem inference to compute them together.

## Run locally

Use a checkout of the `example/whole-song` branch of this fork. It includes
the `encode` and `decode` methods proposed in [#337](https://github.com/ZFTurbo/Music-Source-Separation-Training/pull/337).
The example uses the project's existing dependencies. For playback also
install `sounddevice` and a working PortAudio runtime. Playback is optional.
No network service starts.

```sh
git clone --depth 1 --branch example/whole-song https://github.com/mlangens/Music-Source-Separation-Training.git msst-audition
cd msst-audition
```

Download the [Mega 53 configuration](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.21/mvsep_mega_model_bs_roformer_53_stems.yaml)
and [full checkpoint](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.21/mvsep_mega_model_bs_roformer_53_stems_v1.ckpt).
Use stereo audio at 44,100 Hz. The program checks the channel count and sample rate.
It loads all 53 heads so the next instrument can be chosen interactively.

```sh
python scripts/audition_song.py mvsep_mega_model_bs_roformer_53_stems.yaml \
    mvsep_mega_model_bs_roformer_53_stems_v1.ckpt song.wav --device mps
```

Use `--device cpu` for CPU or `--device cuda` for CUDA. This example uses FP32.
Enter one command at each prompt. The instrument names come from the config.

| Command | What happens |
| --- | --- |
| `piano` | Render the full piano stem, caching the shared representation as space permits. |
| `play 45` | Listen from 45 seconds into the current selection. Use a comfortable volume. |
| `stop` | Stop playback. |
| `bass` | Compute the bass mask for each cached chunk. Re-encode any uncached chunks. |
| `play 45` | Listen to the corresponding passage in the bass stem. |
| `original` | Switch the selection to the input for listening. |
| `saxophone` | Request a third stem without starting a new session. |
| `save saxophone.wav` | Save the current selection to a new float WAV. Existing files are preserved. |
| `clear` | Release the feature cache. |
| `quit` | Stop playback and exit. |

## How it works

Each request uses [the project's demix function](../utils/model_utils.py).
It handles reflect padding, overlapping windows, the last partial chunk,
weighted overlap-add and trimming to the input length. An adapter passed
to `demix` calls `model.encode` on a cache miss and `model.decode` for just
the chosen instrument on every chunk. It never needs simultaneous audio
buffers for all 53 outputs.

One session owns one fixed waveform, model, configuration, device and chunk
order. Start a new session to change any of them. The cache stores CPU
copies of the features, spectrum, synthesis window and length. Its default
limit is 4096 MiB of tensor payload. Use `--cache-mib` to set the limit or
zero to disable reuse. A longer song keeps the prefix that fits and processes
the remainder again on each pass. The limit excludes weights, audio, temporary
tensors and allocator overhead. The cache is in memory only.

## Reproduce with generated noise

This check needs no speakers or recorded music. Run from the repository root.
Choose a new filename in a writable directory. The odd sample count exercises
the last partial chunk.

```sh
python - <<'PY'
import numpy as np
import soundfile as sf
rng = np.random.default_rng(337)
x = rng.standard_normal((180 * 44100 + 137, 2), dtype=np.float32) * 0.05
with sf.SoundFile("noise.wav", mode="x", samplerate=44100, channels=2, subtype="FLOAT") as f:
    f.write(x)
PY
printf '%s\n' piano bass saxophone quit | PYTORCH_ENABLE_MPS_FALLBACK=0 python scripts/audition_song.py \
    mvsep_mega_model_bs_roformer_53_stems.yaml mvsep_mega_model_bs_roformer_53_stems_v1.ckpt \
    noise.wav --device mps --cache-mib 4096 --check
python -m pytest -q tests/test_audition_song.py tests/test_bs_roformer_features.py
```

With `--check`, each request also runs a separate uncached pass using
`model(chunk, active_stem_ids=[index])` through the same full-song demixer.
It compares the complete output arrays and prints both timings, the maximum
absolute difference and the reuse counts. This is a correctness and reuse
demonstration. Noise does not measure musical separation quality.
