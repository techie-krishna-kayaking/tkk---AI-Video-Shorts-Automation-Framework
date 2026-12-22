"""YAML-driven GoPro short-form flow."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import re
from typing import Iterable

import yaml

from app.clip_selector import Clip
from app.detector import detect_video
from app.renderer import Renderer
from app.utils.files import get_video_duration, sanitize_filename
from app.utils.logging import get_logger

logger = get_logger(__name__)

AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg"}
BG_MUSIC_VOLUME = 0.20

CAPTIONS = [
    "Two wheels, one soul, unlimited stories. 🏍️❤️",
    "Life is short, ride it wild! 🔥",
    "Not all journeys need a destination.",
    "Roads are calling, and I must go. 🛣️",
    "Petrol in my veins, freedom in my heart.",
    "Born to ride, forced to work. 😂",
    "My therapy has two wheels.",
    "No traffic in my dreams, only open roads.",
    "Ride more, worry less. 🤘",
    "Every ride has a story. What's yours?",
    "Apna time, apni ride! 😎",
    "Safar khoobsurat hai, manzil se bhi zyada. ❤️",
    "Dil mein passion, road pe machine.",
    "India ki roads, apna adventure! 🇮🇳",
    "Ghar wale: Kab sudhrega? Me: Ek ride aur! 😂",
    "Na fame ka shauk, na show-off ka scene.",
    "Bas bike, bhai aur lambi ride!",
    "Highway pe sukoon, duniya se door.",
    "Zindagi ek safar hai, aur meri sawari bike hai.",
    "Rider by passion, vlogger by choice.",
    "My bike, my rules, my journey.",
    "Silent roads, loud engines.",
    "I don't chase people, I chase sunsets.",
    "Speed is temporary, memories are forever.",
    "Different roads, same madness.",
    "Let the engine do the talking. 🔥",
    "POV: Life feels better on two wheels.",
    "Wait for the exhaust sound! 🔊",
    "Just a biker thing. 🏍️",
    "Ride. Record. Repeat.",
    "Weekend = Bike + Roads.",
    "The road is my happy place.",
    "This is not a hobby, it's an emotion.",
    "Tag your riding partner! 👇",
    "POV: You found happiness that doesn't need four wheels. 🏍️❤️",
    "Petrol khatam ho sakta hai, par riding ka passion nahi! 🔥",
    "Some people travel to escape life. I ride to feel alive.",
    "Every kilometer creates a new memory.",
    "Chasing roads, collecting memories.",
    "Engine on, worries gone! 🏍️",
]


@dataclass(frozen=True)
class YamlSegment:
    start: float
    end: float
    caption: str
    automatic: bool = False


def parse_timestamp(value: object) -> float:
    if not isinstance(value, (str, int, float)):
        raise ValueError(f"Invalid timestamp type: {type(value).__name__}")

    text = str(value).strip()
    match = re.fullmatch(r"(?:(\d+):)?(\d{1,3}):(\d{1,2}(?:\.\d+)?)", text)
    if not match:
        raise ValueError(f"Invalid timestamp format: {value!r}")

    hours = int(match.group(1) or 0)
    minutes = int(match.group(2))
    seconds = float(match.group(3))
    if minutes >= 60 or seconds >= 60:
        raise ValueError(f"Invalid timestamp value: {value!r}")
    return hours * 3600.0 + minutes * 60.0 + seconds


def split_uncovered_intervals(intervals: Iterable[tuple[float, float]], duration: float) -> list[tuple[float, float]]:
    covered = sorted((max(0.0, start), min(duration, end)) for start, end in intervals)
    uncovered: list[tuple[float, float]] = []
    cursor = 0.0

    for start, end in covered:
        if end <= start:
            continue
        if start > cursor:
            uncovered.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < duration:
        uncovered.append((cursor, duration))
    return uncovered


def split_interval_27_seconds(start: float, end: float) -> list[tuple[float, float]]:
    segments: list[tuple[float, float]] = []
    cursor = start
    while cursor < end:
        segment_end = min(cursor + 27.0, end)
        if segment_end > cursor:
            segments.append((cursor, segment_end))
        cursor = segment_end
    return segments


def build_timeline(duration: float, yaml_segments: list[YamlSegment], caption_index: int = 0) -> tuple[list[YamlSegment], int]:
    """Build chronological segments and assign round-robin captions to uncovered footage."""
    if duration < 0:
        raise ValueError("Video duration cannot be negative")

    yaml_segments = sorted(yaml_segments, key=lambda segment: (segment.start, segment.end))
    covered = [(segment.start, segment.end) for segment in yaml_segments]
    uncovered = split_uncovered_intervals(covered, duration)

    timeline: list[tuple[float, YamlSegment]] = [
        (segment.start, segment) for segment in yaml_segments
    ]
    for start, end in uncovered:
        for segment_start, segment_end in split_interval_27_seconds(start, end):
            caption = CAPTIONS[caption_index % len(CAPTIONS)]
            timeline.append((
                segment_start,
                YamlSegment(segment_start, segment_end, caption, automatic=True),
            ))
            caption_index += 1

    timeline.sort(key=lambda item: (item[0], item[1].end))
    return [segment for _, segment in timeline], caption_index


def load_yaml_segments(yaml_path: Path, project_root: Path, input_folder: Path) -> dict[Path, list[YamlSegment]]:
    if not yaml_path.is_absolute():
        yaml_path = project_root / yaml_path
    if not yaml_path.exists():
        raise FileNotFoundError(f"YAML configuration not found: {yaml_path}")

    try:
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML syntax in {yaml_path}: {exc}") from exc
    if not isinstance(raw, dict) or not isinstance(raw.get("videos"), list):
        raise ValueError("YAML configuration must contain a 'videos' list")

    grouped: dict[Path, list[YamlSegment]] = {}
    for entry in raw["videos"]:
        if not isinstance(entry, dict):
            raise ValueError("Each videos entry must be a mapping")
        video_value = entry.get("video")
        segments = entry.get("segments")
        if not isinstance(video_value, str) or not video_value.strip():
            raise ValueError("Each videos entry requires a non-empty 'video' path")
        if not isinstance(segments, list):
            raise ValueError(f"Video '{video_value}' requires a 'segments' list")

        relative = Path(video_value)
        candidates = [relative] if relative.is_absolute() else [
            project_root / relative,
            input_folder / relative,
            yaml_path.parent / relative,
        ]
        video_path = next((candidate.resolve() for candidate in candidates if candidate.exists()), None)
        if video_path is None:
            raise FileNotFoundError(f"Source video not found for '{video_value}'")

        duration = get_video_duration(video_path)
        if duration <= 0:
            raise ValueError(f"Unsupported or unreadable video: {video_path}")

        parsed: list[YamlSegment] = []
        for segment in segments:
            if not isinstance(segment, dict):
                raise ValueError(f"Segments for '{video_value}' must be mappings")
            if "start" not in segment or "end" not in segment or "caption" not in segment:
                raise ValueError("Each YAML segment requires start, end, and caption")
            caption = segment["caption"]
            if not isinstance(caption, str) or not caption:
                raise ValueError("Segment caption must be a non-empty string")
            start = parse_timestamp(segment["start"])
            end = parse_timestamp(segment["end"])
            if start >= end:
                raise ValueError(f"Invalid segment {start:.3f}-{end:.3f}: start must be earlier than end")
            if start < 0 or end > duration:
                raise ValueError(
                    f"Segment {start:.3f}-{end:.3f} is outside video duration {duration:.3f}s: {video_path}"
                )
            parsed.append(YamlSegment(start, end, caption))

        parsed.sort(key=lambda segment: (segment.start, segment.end))
        for previous, current in zip(parsed, parsed[1:]):
            if current.start < previous.end:
                raise ValueError(
                    f"Overlapping YAML segments in {video_path}: "
                    f"{previous.start:.3f}-{previous.end:.3f} and {current.start:.3f}-{current.end:.3f}"
                )
        grouped.setdefault(video_path, []).extend(parsed)

    for video_path, parsed in grouped.items():
        parsed.sort(key=lambda segment: (segment.start, segment.end))
        for previous, current in zip(parsed, parsed[1:]):
            if current.start < previous.end:
                raise ValueError(
                    f"Overlapping YAML segments in {video_path}: "
                    f"{previous.start:.3f}-{previous.end:.3f} and {current.start:.3f}-{current.end:.3f}"
                )
    for video_path, segments in grouped.items():
        ordered = sorted(segments, key=lambda segment: (segment.start, segment.end))
        for previous, current in zip(ordered, ordered[1:]):
            if current.start < previous.end:
                raise ValueError(
                    f"Overlapping YAML segments in {video_path}: "
                    f"{previous.start:.3f}-{previous.end:.3f} and {current.start:.3f}-{current.end:.3f}"
                )
        grouped[video_path] = ordered

    return grouped


def run_gopro_yaml_flow(
    *,
    input_folder: Path,
    output_folder: Path,
    yaml_config: Path,
    project_root: Path,
    overlay_path: Path | None = None,
) -> tuple[int, int]:
    """Render every YAML and uncovered segment using the existing GoPro renderer."""
    grouped = load_yaml_segments(yaml_config, project_root, input_folder)
    music_dir = project_root / "assets" / "bgmusic" / "insta"
    music_tracks = (
        sorted(
            path for path in music_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
        )
        if music_dir.exists()
        else []
    )
    if not music_tracks:
        raise FileNotFoundError(f"No background music tracks found in {music_dir}")

    extensions = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
    videos = sorted(
        path.resolve()
        for path in input_folder.rglob("*")
        if path.is_file() and path.suffix.lower() in extensions
    )
    for explicit_video in grouped:
        if explicit_video not in videos:
            videos.append(explicit_video)
    videos = sorted(set(videos))

    if not videos:
        raise FileNotFoundError(f"No source videos found in {input_folder}")

    output_folder.mkdir(parents=True, exist_ok=True)
    renderer = Renderer(skip_smart_crop=True)
    cpu_renderer: Renderer | None = None
    gpu_render_failed = False
    caption_index = 0
    rendered_count = 0
    failed_count = 0
    music_index = 0

    for video_path in videos:
        duration = get_video_duration(video_path)
        if duration <= 0:
            failed_count += 1
            logger.error("unsupported_gopro_yaml_video", video=str(video_path))
            continue

        timeline, _ = build_timeline(duration, grouped.get(video_path, []), caption_index)
        video_info = detect_video(video_path)
        video_info = replace_video_category_gopro(video_info)
        video_name = f"{sanitize_filename(video_path.stem)}_style3"

        for segment in timeline:
            if segment.automatic:
                segment = replace(segment, caption=CAPTIONS[caption_index % len(CAPTIONS)])
            clip = Clip(
                start=segment.start,
                end=segment.end,
                duration=segment.end - segment.start,
                hook_text=segment.caption,
            )
            active_renderer = cpu_renderer or renderer
            music_track = music_tracks[music_index % len(music_tracks)]
            music_index += 1
            results = active_renderer.render_clips(
                video_path=video_path,
                clips=[clip],
                video_info=video_info,
                output_dir=output_folder,
                output_name=video_name,
                overlay_path=overlay_path,
                dynamic_caption=segment.caption,
                channel_type="gopro",
                gopro_layout="classic",
                bg_music_tracks=[music_track],
                bg_music_volume=BG_MUSIC_VOLUME,
                music_only_audio=True,
                bg_music_offset_seconds=0.0,
                show_cta=False,
            )
            if (
                not gpu_render_failed
                and renderer.gpu_available
                and (not results or not results[0].success)
            ):
                gpu_render_failed = True
                failure_detail = results[0].error if results else "renderer returned no result"
                logger.warning(
                    "gopro_yaml_gpu_render_failed_retrying_cpu",
                    video=str(video_path),
                    start=segment.start,
                    end=segment.end,
                    error=failure_detail,
                )
                cpu_renderer = Renderer(skip_smart_crop=True, force_cpu=True)
                results = cpu_renderer.render_clips(
                    video_path=video_path,
                    clips=[clip],
                    video_info=video_info,
                    output_dir=output_folder,
                    output_name=video_name,
                    overlay_path=overlay_path,
                    dynamic_caption=segment.caption,
                    channel_type="gopro",
                    gopro_layout="classic",
                    bg_music_tracks=[music_track],
                    bg_music_volume=BG_MUSIC_VOLUME,
                    music_only_audio=True,
                    bg_music_offset_seconds=0.0,
                    show_cta=False,
                )

            if results and results[0].success:
                rendered_count += 1
                if segment.automatic:
                    caption_index += 1
            else:
                failed_count += 1
                logger.error(
                    "gopro_yaml_segment_render_failed",
                    video=str(video_path),
                    start=segment.start,
                    end=segment.end,
                    error=results[0].error if results else "renderer returned no result",
                )
                if segment.automatic:
                    logger.warning(
                        "automatic_segment_failed_caption_not_advanced",
                        video=str(video_path),
                        start=segment.start,
                        end=segment.end,
                    )

    return rendered_count, failed_count


def replace_video_category_gopro(video_info):
    from dataclasses import replace
    from app.detector import VideoCategory

    return replace(video_info, category=VideoCategory.GOPRO)
