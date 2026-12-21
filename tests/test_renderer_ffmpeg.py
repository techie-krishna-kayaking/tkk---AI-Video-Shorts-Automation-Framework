import subprocess

import pytest

from app.renderer import RenderJob, Renderer
from app.utils import files as file_utils


@pytest.fixture(autouse=True)
def clear_nvenc_probe_cache():
    file_utils.check_gpu_available.cache_clear()
    yield
    file_utils.check_gpu_available.cache_clear()


def _gpu_renderer() -> Renderer:
    renderer = object.__new__(Renderer)
    renderer.output_width = 1080
    renderer.output_height = 1920
    renderer.fps = 30
    renderer.video_bitrate = "16M"
    renderer.audio_bitrate = "256k"
    renderer.preset = "slow"
    renderer.crf = 16
    renderer.gpu_available = True
    renderer.gpu_encoder = "h264_nvenc"
    renderer.cpu_encoder = "libx264"
    renderer._build_filter_complex = lambda *args, **kwargs: "[0:v]null[vout]"
    renderer._input_has_audio = lambda _: False
    return renderer


def test_gpu_decode_does_not_force_cuda_frames_into_software_filters(tmp_path):
    renderer = _gpu_renderer()
    job = RenderJob(
        input_path=tmp_path / "input.mp4",
        output_path=tmp_path / "output.mp4",
        start=0,
        end=1,
        channel_type="gopro",
    )

    command = renderer._build_ffmpeg_command(job)

    assert command[command.index("-hwaccel") + 1] == "cuda"
    assert "-hwaccel_output_format" not in command


def test_ffmpeg_output_decoding_replaces_invalid_utf8(tmp_path, monkeypatch):
    renderer = object.__new__(Renderer)
    renderer._temp_links = []
    renderer._temp_files = []
    renderer._build_ffmpeg_command = lambda _: ["ffmpeg"]
    job = RenderJob(
        input_path=tmp_path / "input.mp4",
        output_path=tmp_path / "output.mp4",
        start=0,
        end=1,
        channel_type="gopro",
    )
    run_options = {}

    def fake_run(command, **kwargs):
        run_options.update(kwargs)
        job.output_path.touch()
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    result = renderer.render_clip(job)

    assert result.success
    assert run_options["encoding"] == "utf-8"
    assert run_options["errors"] == "replace"


def test_gpu_probe_requires_a_successful_nvenc_encode(monkeypatch):
    probe_calls = []

    def fake_run(command, **kwargs):
        probe_calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 1, stdout="", stderr="driver mismatch")

    monkeypatch.setattr(file_utils.subprocess, "run", fake_run)

    assert file_utils.check_gpu_available() is False
    command, options = probe_calls[0]
    assert command[command.index("-c:v") + 1] == "h264_nvenc"
    assert options["encoding"] == "utf-8"
    assert options["errors"] == "replace"


def test_gpu_probe_accepts_a_successful_nvenc_encode(monkeypatch):
    def fake_run(command, **kwargs):
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(file_utils.subprocess, "run", fake_run)

    assert file_utils.check_gpu_available() is True
