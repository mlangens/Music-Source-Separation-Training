# Benchmark the complete Mega 53 forward pass on Apple Silicon

Use the `benchmark/full-mega53` branch of this fork. It is based directly on
[the grouped bands patch](https://github.com/ZFTurbo/Music-Source-Separation-Training/pull/338).
The example adds a benchmark without changing the implementation.

```sh
git clone --depth 1 --branch benchmark/full-mega53 https://github.com/mlangens/Music-Source-Separation-Training.git msst-benchmark
cd msst-benchmark
```

Install the project dependencies and get the public [v1.0.21 YAML](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.21/mvsep_mega_model_bs_roformer_53_stems.yaml)
and [full checkpoint](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.21/mvsep_mega_model_bs_roformer_53_stems_v1.ckpt).
From the root of the checkout run the following commands with the two files in the working directory.

```sh
config=mvsep_mega_model_bs_roformer_53_stems.yaml
weights=mvsep_mega_model_bs_roformer_53_stems_v1.ckpt
export PYTORCH_ENABLE_MPS_FALLBACK=0
python scripts/benchmark_grouped_mega.py "$config" "$weights" --seconds 20 --heads piano
python scripts/benchmark_grouped_mega.py "$config" "$weights" --seconds 20 --heads all --pairs 12 --reverse
python scripts/benchmark_grouped_mega.py "$config" "$weights" --seconds 8 --heads all --pairs 12
```

Both arms load every parameter with strict state dict checking, in eval mode
and FP32, using the same release configuration and weights. The only model
option changed is `grouped_bands`. Inputs are one batch of seeded stereo
noise at 44,100 Hz. `piano` passes a single index as `active_stem_ids`.
`all` calls the model with the default set of 53 heads. The model still
performs a single shared transformer pass in both cases.

- The region being timed includes STFT, all transformer blocks, band and
  mask projections, per-call weight stacking for the grouped path, and
  waveform reconstruction through iSTFT.
- The input and models are already on the device. Model loading, file I/O,
  device-to-host transfers, output checks and setup are outside the timer.
  Every MPS forward is synchronized before and after it.
- Two warm-up pairs precede the numbered measurements. Each consecutive
  pair alternates the order of the two arms. `--reverse` starts with grouped
  bands. Output rows give latency in milliseconds, Unix start and end times
  in seconds, and the maximum absolute error across the entire output.
  Negative pair numbers are warm-ups. The final summary uses all timed pairs.
- `paired_ms` is the median of ordinary minus grouped duration for each
  pair. The two order-specific fields split that difference by launch order.
  Compare the medians and the paired differences. A gain on all heads need
  not transfer to single-stem workloads.

For a separate check on GPU clock stability, start
`macmon pipe --soc-info -i 250` before launching the benchmark and save its
output locally. Stop it after the benchmark finishes. For each timed pair
include the reading immediately before the first start, all interior readings,
and the reading immediately after the second end. Require every reading to
be within 1% of the maximum frequency in `soc.gpu_freqs`, utilization of at
least 90% in `gpu_usage`, and no gap over 750 ms. Report both arms for the
same retained pairs and suppress the filtered median below five pairs.
The benchmark itself needs no monitoring software.
