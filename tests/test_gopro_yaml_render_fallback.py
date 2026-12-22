from pathlib import Path

from app import gopro_yaml_flow
from app.renderer import RenderResult


def test_gpu_failure_retries_on_cpu_and_keeps_caption_index(tmp_path, monkeypatch):
    input_folder = tmp_path / "input"
    input_folder.mkdir()
    video_path = input_folder / "ride.mp4"
    video_path.touch()
    music_dir = tmp_path / "assets" / "bgmusic" / "insta"
    music_dir.mkdir(parents=True)
    music_track = music_dir / "ride.mp3"
    music_track.touch()
    output_folder = tmp_path / "output"
    social_overlay = tmp_path / "socials.png"
    attempts = []
    renderers = []

    class FakeRenderer:
        def __init__(self, skip_smart_crop=False, force_cpu=False):
            self.gpu_available = not force_cpu
            self.force_cpu = force_cpu
            self.branding_shorts_bottom_margin = 24
            renderers.append(self)

        def render_clips(self, **kwargs):
            attempts.append((
                self.force_cpu,
                kwargs["dynamic_caption"],
                kwargs["bg_music_tracks"],
                kwargs["bg_music_volume"],
                kwargs["music_only_audio"],
                kwargs["bg_music_offset_seconds"],
                kwargs["overlay_path"],
                kwargs["show_cta"],
                kwargs["premium_caption_style"],
                kwargs["caption_top_background_color"],
                kwargs["overlay_bottom_margin"],
            ))
            success = self.force_cpu
            return [
                RenderResult(
                    output_path=output_folder / "clip.mp4",
                    success=success,
                    duration=kwargs["clips"][0].duration if success else 0,
                    file_size=1 if success else 0,
                    error="" if success else "NVENC unavailable",
                )
            ]

    monkeypatch.setattr(gopro_yaml_flow, "Renderer", FakeRenderer)
    monkeypatch.setattr(gopro_yaml_flow, "load_yaml_segments", lambda *args: {})
    monkeypatch.setattr(gopro_yaml_flow, "get_video_duration", lambda _: 30.0)
    monkeypatch.setattr(gopro_yaml_flow, "detect_video", lambda _: object())
    monkeypatch.setattr(gopro_yaml_flow, "replace_video_category_gopro", lambda info: info)

    rendered, failed = gopro_yaml_flow.run_gopro_yaml_flow(
        input_folder=input_folder,
        output_folder=output_folder,
        yaml_config=tmp_path / "segments.yaml",
        project_root=tmp_path,
        overlay_path=social_overlay,
    )

    assert (rendered, failed) == (2, 0)
    assert len(renderers) == 2
    assert attempts == [
        (False, gopro_yaml_flow.CAPTIONS[0], [music_track], gopro_yaml_flow.BG_MUSIC_VOLUME, True, 0.0, social_overlay, False, True, "#F59A23", 72),
        (True, gopro_yaml_flow.CAPTIONS[0], [music_track], gopro_yaml_flow.BG_MUSIC_VOLUME, True, 0.0, social_overlay, False, True, "#F59A23", 72),
        (True, gopro_yaml_flow.CAPTIONS[1], [music_track], gopro_yaml_flow.BG_MUSIC_VOLUME, True, 0.0, social_overlay, False, True, "#F59A23", 72),
    ]
