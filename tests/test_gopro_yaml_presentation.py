from pathlib import Path

from PIL import Image

from app.detector import AspectRatio, VideoCategory, VideoInfo
from app.renderer import RenderJob, Renderer


def test_style3_changes_only_the_top_letterbox_color():
    renderer = Renderer(skip_smart_crop=True, force_cpu=True)
    video_info = VideoInfo(
        path=Path("source.mp4"),
        width=1920,
        height=1080,
        fps=30,
        duration=10,
        aspect_ratio=AspectRatio.LANDSCAPE,
        category=VideoCategory.GOPRO,
        codec="h264",
        audio_codec="aac",
        bitrate=0,
        file_size=0,
    )
    job = RenderJob(
        input_path=Path("source.mp4"),
        output_path=Path("output.mp4"),
        start=0,
        end=10,
        video_info=video_info,
        channel_type="gopro",
        dynamic_caption="Exiting the parking lot.",
        caption_top_background_color="#F59A23",
    )

    graph = renderer._build_filter_complex(job, input_count=2, header_input_idx=1)

    assert "pad=1080:1920:(ow-iw)/2:(oh-ih)/2:color=#FFB347[padded]" in graph
    assert "drawbox=x=0:y=0:w=iw:h=656:color=0xF59A23:t=fill[topbranded]" in graph
    assert "overlay=(W-w)/2:150[vout]" in graph


def test_social_overlay_can_use_an_explicit_bottom_margin(tmp_path):
    renderer = Renderer(skip_smart_crop=True, force_cpu=True)
    social_overlay = tmp_path / "socials.png"
    Image.new("RGBA", (100, 30), (255, 255, 255, 255)).save(social_overlay)
    video_info = VideoInfo(
        path=Path("source.mp4"),
        width=1920,
        height=1080,
        fps=30,
        duration=10,
        aspect_ratio=AspectRatio.LANDSCAPE,
        category=VideoCategory.GOPRO,
        codec="h264",
        audio_codec="aac",
        bitrate=0,
        file_size=0,
    )
    job = RenderJob(
        input_path=Path("source.mp4"),
        output_path=Path("output.mp4"),
        start=0,
        end=10,
        video_info=video_info,
        channel_type="gopro",
        overlay_path=social_overlay,
    )

    default_graph = renderer._build_filter_complex(job, input_count=2, overlay_input_idx=1)
    assert (
        f"overlay=(W-w)/2:H-h-{renderer.branding_shorts_bottom_margin}[vout]"
        in default_graph
    )

    job.overlay_bottom_margin = 72
    graph = renderer._build_filter_complex(job, input_count=2, overlay_input_idx=1)
    assert "overlay=(W-w)/2:H-h-72[vout]" in graph


def test_premium_caption_uses_charcoal_and_word_highlights():
    renderer = Renderer(skip_smart_crop=True, force_cpu=True)
    caption = "KTM rides into the VIBE."
    image_path = renderer._generate_header_image(
        "",
        dynamic_caption=caption,
        premium_caption_style=True,
    )
    try:
        image = Image.open(image_path).convert("RGBA")
        colors = {color for _, color in image.getcolors(maxcolors=image.width * image.height)}
        assert (23, 23, 23, 255) in colors
        assert (184, 32, 32, 255) in colors
        assert (255, 255, 255, 255) in colors
        assert (0, 0, 0, 72) in colors
    finally:
        image_path.unlink(missing_ok=True)
        if image_path in renderer._temp_files:
            renderer._temp_files.remove(image_path)
