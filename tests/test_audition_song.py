import sys
from unittest.mock import Mock, patch

import numpy as np
import pytest
import soundfile as sf
import torch
from ml_collections import ConfigDict

from models.bs_roformer import BSRoformer
from scripts.audition_song import Song, listen


def make_song(frames=1311, budget=2**20):
    torch.manual_seed(7)
    model = BSRoformer(dim=16, depth=1, heads=2, dim_head=8, num_stems=3,
                       stereo=True, freqs_per_bands=(4, 4, 8, 17), stft_n_fft=64,
                       stft_win_length=64, stft_hop_length=16,
                       multi_stft_resolutions_window_sizes=(64,), multi_stft_hop_size=16)
    cfg = ConfigDict(dict(
        training=dict(instruments=["a", "b", "c"], target_instrument=None),
        inference=dict(chunk_size=512, batch_size=1, num_overlap=2),
    ))
    return Song(model, cfg, torch.randn(2, frames).numpy(), budget)


@pytest.mark.parametrize("frames", [193, 512, 1311])
def test_interactive_song_matches_independent_demix(frames):
    song = make_song(frames)
    references = {name: song.render(name, reuse=False) for name in song.names}
    with patch.object(song.model, "encode", wraps=song.model.encode) as encode:
        for name in ("c", "a", "b", "c"):
            actual = song.render(name)
            assert actual.shape == (2, frames)
            np.testing.assert_array_equal(actual, references[name])
            assert encode.call_count == song.chunks
        assert song.hits == song.chunks
        song.clear()
        assert not song.cache and song.used == 0
        np.testing.assert_array_equal(song.render("b"), references["b"])
        assert song.hits == 0


def test_partial_cache_does_not_evict_the_next_hit():
    song = make_song()
    song.render("a")
    song.limit = song.used // song.chunks
    song.clear()
    for name, hits in [("a", 0), ("c", 1), ("b", 1)]:
        actual = song.render(name)
        assert song.hits == hits and song.used <= song.limit
        np.testing.assert_array_equal(actual, song.render(name, reuse=False))
    song.limit = 0
    song.clear()
    song.render("a")
    assert song.used == 0


def test_session_plays_selected_stem_and_never_overwrites(tmp_path, monkeypatch, capsys):
    song = make_song()
    player = Mock()
    monkeypatch.setitem(sys.modules, "sounddevice", player)
    path = tmp_path / "first choice.wav"
    commands = ["missing", "b", "play 0.25", f"save {path}", "stop", "original",
                f"save {path}", "c", "clear", "quit"]
    with patch("builtins.input", side_effect=commands):
        listen(song, 1000, check=True)
    expected = song.render("b", reuse=False)
    np.testing.assert_array_equal(player.play.call_args.args[0], expected[:, 250:].T)
    assert player.play.call_args.args[1] == 1000
    audio, rate = sf.read(path, dtype="float32")
    assert rate == 1000 and audio.shape == (1311, 2)
    np.testing.assert_array_equal(audio.T, expected)
    assert not song.cache
    assert "Could not save" in capsys.readouterr().out
