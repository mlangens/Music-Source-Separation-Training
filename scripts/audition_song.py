"""Interactive, local whole-song stem requests for BS-RoFormer (batch size 1)."""
import argparse
from copy import deepcopy
from pathlib import Path
import sys
import time

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.model_utils import demix
from utils.settings import get_model_from_config


class Song:
    """One fixed input, eval model and chunk layout for the lifetime of a session."""

    def __init__(self, model, config, audio, cache_bytes):
        self.model = model.eval()
        self.config = deepcopy(config)
        self.config.inference.batch_size = 1
        self.config.training.use_amp = False
        self.audio = np.array(audio, dtype=np.float32, copy=True)
        if self.audio.ndim != 2 or self.audio.shape[0] != model.audio_channels or not self.audio.shape[1]:
            raise ValueError("Expected nonempty channel-first audio matching the model")
        self.audio.flags.writeable = False
        self.device = next(model.parameters()).device
        self.names = tuple(config.training.instruments)
        if len(self.names) != len(model.mask_estimators):
            raise ValueError("Use the complete model and its matching configuration")
        self.limit = cache_bytes
        self.clear()

    def clear(self):
        self.cache = {}
        self.used = 0

    @torch.inference_mode()
    def render(self, name, *, reuse=True):
        index = self.names.index(name)
        self.config.training.target_instrument = name
        self.hits = self.chunks = 0

        def predict(chunk):
            # demix traverses this immutable song in the same order on every request.
            position = self.chunks
            self.chunks += 1
            if not reuse:
                return self.model(chunk, active_stem_ids=[index])
            if position in self.cache:
                self.hits += 1
                saved = self.cache[position]
                features = type(saved)(*(t.to(self.device) for t in saved[:3]), saved.length)
            else:
                features = self.model.encode(chunk)
                size = sum(t.numel() * t.element_size() for t in features[:3])
                # Keep a bounded prefix. Cycling an LRU over a longer song would
                # evict the cached tail just before the next request reached it.
                if self.used + size <= self.limit:
                    self.cache[position] = type(features)(
                        *(t.to("cpu", copy=True) for t in features[:3]), features.length
                    )
                    self.used += size
            return self.model.decode(features, active_stem_ids=[index])

        # Use the project's actual boundary padding, final partial chunk, fades,
        # overlap-add, gain compensation and trimming on every request.
        return demix(self.config, predict, self.audio, self.device, "bs_roformer")[name]


def listen(song, rate, check=False):
    print("Instruments:", ", ".join(song.names))
    print("Enter a name, original, play [seconds], stop, save FILE.wav, clear or quit.")
    selected = song.audio
    player = None
    try:
        while True:
            try:
                command = input("stem> ").strip()
            except EOFError:
                break
            if command == "quit":
                break
            if command == "clear":
                song.clear()
                continue
            if command == "stop":
                if player is not None:
                    player.stop()
                continue
            if command == "play" or command.startswith("play "):
                try:
                    import sounddevice as player
                    frame = int(float(command[5:] or "0") * rate)
                    if not 0 <= frame < selected.shape[1]:
                        raise ValueError("Outside the recording")
                    player.play(selected[:, frame:].T, rate)
                except (ImportError, OSError, RuntimeError, ValueError, OverflowError) as exc:
                    print("Playback unavailable:", exc)
                continue
            if command.startswith("save "):
                try:
                    with sf.SoundFile(command[5:].strip(), mode="x", format="WAV", subtype="FLOAT",
                                      samplerate=rate, channels=selected.shape[0]) as f:
                        f.write(selected.T)
                except (OSError, ValueError, RuntimeError) as exc:
                    print("Could not save:", exc)
                continue
            if command == "original":
                selected = song.audio
                continue
            if command not in song.names:
                print("Unknown instrument. Try", song.names[0])
                continue
            start = time.perf_counter()
            selected = song.render(command)
            elapsed = time.perf_counter() - start
            print(f"{command}: {selected.shape[1]} frames in {elapsed:.3f} s, "
                  f"{song.hits}/{song.chunks} reused, {song.used / 2**20:.1f} MiB cached")
            if check:
                start = time.perf_counter()
                reference = song.render(command, reuse=False)
                elapsed = time.perf_counter() - start
                np.testing.assert_allclose(selected, reference, atol=1e-6, rtol=1e-5, equal_nan=False)
                print(f"Separate full forward: {elapsed:.3f} s, "
                      f"max absolute difference {np.max(np.abs(selected - reference)):.3g}")
    finally:
        if player is not None:
            player.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("checkpoint")
    parser.add_argument("song")
    parser.add_argument("--cache-mib", default=4096, type=int)
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    parser.add_argument("--check", action="store_true", help="Compare every stem to an uncached forward")
    args = parser.parse_args()
    if args.cache_mib < 0:
        parser.error("Cache limit must be nonnegative")
    model, cfg = get_model_from_config("bs_roformer", args.config)
    if not hasattr(model, "encode") or not hasattr(model, "decode"):
        parser.error("This example needs BS-RoFormer with encode and decode")
    audio, rate = sf.read(args.song, dtype="float32", always_2d=True)
    if rate != cfg.audio.sample_rate or audio.shape[1] != model.audio_channels:
        parser.error(f"Use {cfg.audio.sample_rate} Hz, {model.audio_channels} channel audio")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state, strict=True)
    del state
    song = Song(model.to(args.device), cfg, audio.T, args.cache_mib * 2**20)
    del audio
    listen(song, rate, args.check)


if __name__ == "__main__":
    main()
