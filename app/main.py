"""
AI Video Shorts Automation Framework - Main CLI Entry Point.

Usage:
    python -m app.main process <video_path> [--channel <name>] [--max-clips <n>]
    python -m app.main vlog <vlog_folder> --channel <name>
    python -m app.main batch <directory> [--channel <name>]
    python -m app.main watch [--channel <name>]
    python -m app.main upload <video_path> [--channel <name>] [--title <title>]
    python -m app.main schedule <directory> [--channel <name>]
    python -m app.main retry-failed [--channel <name>] [--run-now]
    python -m app.main reset-schedule [--all]
    python -m app.main info <video_path>
"""

from __future__ import annotations

import re
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Optional

import typer
from rich.table import Table

from app.caption_generator import CaptionGenerator
from app.clip_selector import ClipSelector
from app.cleanup import move_files_to_trash
from app.detector import VideoCategory, detect_video
from app.longform import (
    LongformResult,
    discover_subfolders,
    generate_camera_recording_longform,
    generate_cooking_recording_longform,
    generate_cooking_shortform,
    generate_longform,
    sort_gopro_chronological,
)
from app.renderer import Renderer
from app.scheduler import Scheduler
from app.transcriber import Transcriber
from app.uploader import YouTubeUploader
from app.utils.config import ChannelConfig, EditingFlowConfig, get_config
from app.utils.files import (
    discover_channel_videos,
    ensure_ffmpeg,
    get_channel_output_dir,
    get_channel_video_name,
    get_output_dir,
    get_video_duration,
    sanitize_filename,
)
from app.utils.logging import console as rich_console, create_progress, get_logger, setup_logging
from app.utils.status_reporter import (
    get_tracker as _get_status_tracker,
    start_status_reporter as _start_status_reporter,
    stop_status_reporter as _stop_status_reporter,
)
from app.trending_audio_provider import TrendingAudioProvider
from app.trip_pipeline import create_hyperlapse_audio_variant, create_hyperlapse_merge
from app.vlog_pipeline import apply_music_only_audio, create_platform_exports, create_vlog_longform, discover_vlog_media

app = typer.Typer(
    name="shorts-ai",
    help="AI Video Shorts Automation Framework",
    rich_markup_mode="rich",
)
logger = get_logger(__name__)


def _extract_hook_line_for_clip(
    clip_start: float,
    clip_end: float,
    segments,
    preferred_keywords: list[str] | None = None,
) -> str:
    """Extract a concise, punchy hook line from transcript text overlapping a clip."""
    if not segments:
        return ""

    overlap_texts: list[str] = []
    for seg in segments:
        # Any overlap with clip window
        if seg.end < clip_start or seg.start > clip_end:
            continue
        text = (seg.text or "").strip()
        if text:
            overlap_texts.append(text)

    if not overlap_texts:
        return ""

    combined = " ".join(overlap_texts)
    combined = re.sub(r"\s+", " ", combined).strip()
    if not combined:
        return ""

    sentence_candidates = [
        s.strip(" -.,!?\"'\n\t")
        for s in re.split(r"[.!?\n]+", combined)
        if s.strip()
    ]
    if not sentence_candidates:
        sentence_candidates = [combined]

    keywords = [k.lower() for k in (preferred_keywords or []) if k]
    default_keywords = [
        "how", "why", "best", "secret", "mistake", "tip", "must", "important", "amazing", "beautiful", "adventure",
    ]
    keyword_pool = keywords + default_keywords

    def score_sentence(sentence: str) -> tuple[float, int]:
        words = sentence.split()
        word_count = len(words)
        if word_count < 3:
            return (-1.0, word_count)

        lowered = sentence.lower()
        keyword_hits = sum(1 for kw in keyword_pool if kw and kw in lowered)
        target_len_score = 1.0 - min(abs(word_count - 8) / 8.0, 1.0)
        punctuation_boost = 0.2 if any(tok in lowered for tok in ["how", "why", "watch", "look", "must"]) else 0.0
        score = (keyword_hits * 1.5) + (target_len_score * 2.0) + punctuation_boost
        return (score, word_count)

    best = max(sentence_candidates, key=lambda s: score_sentence(s))
    words = best.split()
    if len(words) > 10:
        best = " ".join(words[:10])

    return best.strip()


def _build_fallback_hook_line(
    preferred_keywords: list[str] | None = None,
    video_name: str = "",
) -> str:
    base = "Must watch this full vlog moment"
    if preferred_keywords:
        key = preferred_keywords[0].strip()
        if key:
            base = f"{key.title()} moment you should not miss"
    elif video_name:
        words = [w for w in re.split(r"[_\-\s]+", video_name) if w]
        if words:
            title = " ".join(words[:4]).title()
            base = f"Do not miss {title}"
    return base


def _count_source_videos(folder: Path, extensions: list[str]) -> int:
    """Count source video files in a folder recursively."""
    return sum(
        1
        for f in folder.rglob("*")
        if f.is_file() and f.suffix.lower() in extensions
    )


def _discover_local_bgm_tracks(subdir: str | None = None) -> list[Path]:
    """Find BGM files under assets/bgmusic (optionally in a subfolder)."""
    base = Path("assets") / "bgmusic"
    extensions = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg"}

    def _collect(folder: Path, recursive: bool) -> list[Path]:
        if not folder.exists():
            return []
        entries = folder.rglob("*") if recursive else folder.glob("*")
        return [p for p in sorted(entries) if p.is_file() and p.suffix.lower() in extensions]

    if subdir:
        tracks = _collect(base / subdir, recursive=True)
        if tracks:
            return tracks
        return _collect(base, recursive=False)

    return _collect(base, recursive=False)


def _longform_status(longform_path: Path) -> str:
    """Return longform integrity status: ok, corrupt, or missing."""
    if not longform_path.exists():
        return "missing"
    try:
        duration = get_video_duration(longform_path)
    except Exception:
        return "corrupt"
    return "ok" if duration > 0 else "corrupt"


def _count_raw_shorts(output_dir: Path, prefix: str) -> int:
    """Count generated raw shorts clips for a vlog folder prefix."""
    count = 0
    for p in output_dir.glob(f"{prefix}_*_part*.mp4"):
        if p.name.endswith("_yt.mp4") or p.name.endswith("_insta.mp4"):
            continue
        count += 1
    return count


def _classify_vlog_outcome(
    folder: Path,
    output_folder: str,
    extensions: list[str],
) -> dict[str, str | int]:
    """Classify a vlog folder by output integrity and completeness."""
    output_dir = Path(output_folder)
    prefix = sanitize_filename(folder.name)
    # New default: longform sits directly under output root with LONG_FORM suffix.
    longform_path = output_dir / f"{prefix}_LONG_FORM.mp4"
    # Backward compatibility for older output structure.
    if not longform_path.exists():
        legacy = output_dir / "longform" / f"{prefix}_vlog_longform.mp4"
        if legacy.exists():
            longform_path = legacy

    input_videos = _count_source_videos(folder, extensions)
    shorts = _count_raw_shorts(output_dir, prefix)
    lf = _longform_status(longform_path)

    if input_videos == 0:
        outcome = "NO_SOURCE_VIDEOS"
    elif lf == "ok" and shorts > 0:
        outcome = "SUCCESS"
    elif lf == "ok" and shorts == 0:
        outcome = "PARTIAL_SHORTS_MISSING"
    elif lf == "corrupt" and shorts > 0:
        outcome = "PARTIAL_LONGFORM_CORRUPT"
    elif lf == "corrupt" and shorts == 0:
        outcome = "FAILED_LONGFORM_CORRUPT"
    elif lf == "missing" and shorts > 0:
        outcome = "PARTIAL_LONGFORM_MISSING"
    else:
        outcome = "FAILED_OR_NOT_PROCESSED"

    return {
        "folder": folder.name,
        "prefix": prefix,
        "input_videos": input_videos,
        "shorts": shorts,
        "longform": lf,
        "outcome": outcome,
        "rerun": f'python3 -m app.main vlog "{folder}" --channel {{channel}} --no-upload',
    }


def _write_vlog_summary_report(channel: str, rows: list[dict[str, str | int]]) -> Path:
    """Write a deterministic TSV report for vlog audit/batch runs."""
    report_dir = Path("logs") / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = report_dir / f"vlog_summary_{channel}_{ts}.tsv"

    with report_path.open("w", encoding="utf-8") as f:
        f.write("outcome\tfolder\tinput_videos\tshorts\tlongform\trerun_command\n")
        for row in rows:
            rerun = str(row["rerun"]).replace("{channel}", channel)
            f.write(
                f"{row['outcome']}\t{row['folder']}\t{row['input_videos']}\t"
                f"{row['shorts']}\t{row['longform']}\t{rerun}\n"
            )

    return report_path


def _init() -> None:
    """Initialize the application."""
    config = get_config()
    setup_logging(log_dir="logs", level="INFO")

    if not ensure_ffmpeg():
        rich_console.print("[bold red]FFmpeg not found! Please install FFmpeg.[/bold red]")
        raise typer.Exit(1)


def _resolve_flow_or_exit(flow_id: str) -> EditingFlowConfig:
    config = get_config()
    flow_cfg = config.editing_flows.get(flow_id)
    if not flow_cfg:
        rich_console.print(f"[bold red]Editing flow not found: {flow_id}[/bold red]")
        if config.editing_flows:
            rich_console.print(f"  Available: {', '.join(sorted(config.editing_flows.keys()))}")
        raise typer.Exit(1)
    if not flow_cfg.enabled:
        rich_console.print(f"[yellow]Editing flow is disabled: {flow_id}[/yellow]")
        raise typer.Exit(0)
    return flow_cfg


def _resolve_overlay_path(socials_file: str) -> Path | None:
    if not socials_file:
        return None
    candidate = Path(socials_file)
    return candidate if candidate.exists() else None


def _discover_flow_videos(input_folder: str, extensions: list[str] | None = None) -> list[Path]:
    return discover_channel_videos(input_folder, extensions=extensions)


@contextmanager
def _temporary_flow_channel(
    flow_key: str,
    flow_cfg: EditingFlowConfig,
    *,
    channel_type: str,
    vlog_shorts_editing: str = "editing1",
):
    """Attach a temporary in-memory channel for reusing stable render paths."""
    config = get_config()
    temp_id = f"__flow__{flow_key}"
    prev = config.channels.get(temp_id)

    temp_channel = ChannelConfig(
        type=channel_type,
        name=flow_cfg.name or flow_key,
        youtube_url="",
        input_folder=flow_cfg.input_folder,
        output_folder=flow_cfg.output_folder,
        socials_file=flow_cfg.socials_file,
        social_footer="",
        intro_text=flow_cfg.intro_text,
        vlog_shorts_editing=vlog_shorts_editing,
        hook_keywords=flow_cfg.hook_keywords,
        upload_enabled=False,
    )

    config.channels[temp_id] = temp_channel
    try:
        yield temp_id, temp_channel
    finally:
        if prev is None:
            config.channels.pop(temp_id, None)
        else:
            config.channels[temp_id] = prev


@app.command(name="flows")
def list_editing_flows() -> None:
    """List all YAML-defined type-based editing flows."""
    _init()
    config = get_config()

    if not config.editing_flows:
        rich_console.print("[yellow]No editing flows configured in configs/editing_flows.yaml[/yellow]")
        raise typer.Exit(0)

    table = Table(title="Configured Editing Flows")
    table.add_column("Flow ID", style="cyan")
    table.add_column("Type", style="yellow")
    table.add_column("Input", style="green")
    table.add_column("Output", style="magenta")
    table.add_column("Enabled", style="bold")

    for flow_id, flow in sorted(config.editing_flows.items()):
        table.add_row(
            flow_id,
            flow.flow_type or flow_id,
            flow.input_folder,
            flow.output_folder,
            "yes" if flow.enabled else "no",
        )

    rich_console.print(table)


@app.command(name="run-flow")
def run_flow(
    flow: str = typer.Option(..., "--flow", "-f", help="Flow ID from configs/editing_flows.yaml"),
    max_clips: Optional[int] = typer.Option(None, "--max-clips", "-n", help="Max clips per video for short-form flows."),
    fast: bool = typer.Option(False, "--fast", help="Fast mode for transcription-based steps."),
    words_per_line: int = typer.Option(4, "--words-per-line", help="Subtitle words shown together for camera/tutorial long-form."),
    yaml_config: Optional[Path] = typer.Option(None, "--yaml-config", help="YAML segment configuration for YAML-driven flows."),
) -> None:
    """Run one type-based editing flow from YAML-defined input/output/socials paths."""
    _init()
    flow_cfg = _resolve_flow_or_exit(flow)

    input_path = Path(flow_cfg.input_folder)
    output_path = Path(flow_cfg.output_folder)
    output_path.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        rich_console.print(f"[bold red]Input folder not found: {input_path}[/bold red]")
        raise typer.Exit(1)

    overlay_path = _resolve_overlay_path(flow_cfg.socials_file)
    if flow_cfg.socials_file and overlay_path is None:
        rich_console.print(f"[yellow]Warning: socials file not found: {flow_cfg.socials_file}[/yellow]")

    flow_type = (flow_cfg.flow_type or flow).strip().lower()
    short_extensions = [".mp4", ".mov", ".avi", ".mkv", ".m4v"]

    rich_console.print("\n[bold cyan]Type-Based Flow Run[/bold cyan]")
    rich_console.print(f"  Flow:   {flow}")
    rich_console.print(f"  Type:   {flow_type}")
    rich_console.print(f"  Input:  {input_path}")
    rich_console.print(f"  Output: {output_path}")
    rich_console.print(f"  Social: {flow_cfg.socials_file or 'none'}")
    rich_console.print("=" * 60)

    shortform_types = {
        "camera_facing_short_form",
        "tutorial_short_form",
        "vlog_gopro_short_form_editing_style_1",
        "vlog_gopro_short_form_editing_style_2",
    }

    if flow_type == "krgd_vlogs_add_bgm":
        from app.bgm_overlay import run_bgm_overlay_flow

        insta_input  = input_path / "insta"
        yt_input     = input_path / "YT"
        insta_music  = Path("assets/bgmusic/insta")
        yt_music     = Path("assets/bgmusic/yt")
        insta_output = output_path / "insta"
        yt_output    = output_path / "YT"

        rich_console.print("[cyan]KRGD Vlogs — Add BGM[/cyan]")
        rich_console.print(f"  insta videos : {insta_input}  →  {insta_output}")
        rich_console.print(f"  YT videos    : {yt_input}  →  {yt_output}")
        rich_console.print(f"  insta music  : {insta_music}")
        rich_console.print(f"  YT music     : {yt_music}")
        rich_console.print()

        stats = run_bgm_overlay_flow(
            insta_input=insta_input,
            yt_input=yt_input,
            insta_music_dir=insta_music,
            yt_music_dir=yt_music,
            insta_output=insta_output,
            yt_output=yt_output,
        )

        rich_console.print("\n[bold green]Done.[/bold green] BGM overlay complete.")
        rich_console.print(
            f"  insta: {stats['insta_done']} rendered  |  "
            f"YT: {stats['yt_done']} rendered  |  "
            f"skipped: {stats['skipped']}  |  failed: {stats['failed']}"
        )
        return

    if flow_type == "vlog_gopro_music_only":
        with _temporary_flow_channel(
            flow_key=flow,
            flow_cfg=flow_cfg,
            channel_type="vlog",
            vlog_shorts_editing=(flow_cfg.vlog_shorts_editing or "both"),
        ) as (temp_channel_id, _):
            _run_vlog_workflow(
                vlog_folder=input_path,
                channel=temp_channel_id,
                max_clips=max_clips,
                fast=fast,
                no_upload=True,
                music_only=True,
            )

        rich_console.print("\n[bold green]Done.[/bold green] Music-only vlog flow completed.")
        return

    if flow_type == "vlog_gopro_music_only_shorts":
        # Collect videos from root AND all subfolders
        all_videos: list[Path] = []
        root_videos = _discover_flow_videos(flow_cfg.input_folder, extensions=short_extensions)
        all_videos.extend(root_videos)
        for subfolder in sorted([p for p in input_path.rglob("*") if p.is_dir()]):
            sub_videos = _discover_flow_videos(str(subfolder), extensions=short_extensions)
            all_videos.extend(sub_videos)

        # Skip already-rendered clips (skip if all parts for a video exist)
        def _already_rendered(video: Path) -> bool:
            key = sanitize_filename(video.stem).lower()
            existing = list(output_path.glob(f"{key}_style1_part*.mp4"))
            return len(existing) > 0

        videos_to_render = [v for v in all_videos if not _already_rendered(v)]
        videos_skipped = len(all_videos) - len(videos_to_render)

        if not all_videos:
            rich_console.print(f"[yellow]No videos found in {input_path} or its subfolders[/yellow]")
            raise typer.Exit(0)

        insta_bg_tracks = _discover_local_bgm_tracks("insta")
        if not insta_bg_tracks:
            rich_console.print(
                "[bold red]No background tracks found in assets/bgmusic/insta or assets/bgmusic.[/bold red]"
            )
            raise typer.Exit(1)

        rich_console.print(f"  Total videos found: {len(all_videos)}")
        if videos_skipped:
            rich_console.print(f"  [yellow]Already rendered (skipping): {videos_skipped}[/yellow]")
        rich_console.print(f"  To render: {len(videos_to_render)}")

        if not videos_to_render:
            rich_console.print("[green]All videos already rendered. Nothing to do.[/green]")
            raise typer.Exit(0)

        _get_status_tracker().begin_channel(flow, len(videos_to_render), unit_label="Videos")
        _reporter = _start_status_reporter()
        if _reporter is not None:
            rich_console.print("[cyan]Telegram reporter active for run-flow[/cyan]")

        try:
            with _temporary_flow_channel(
                flow_key=flow,
                flow_cfg=flow_cfg,
                channel_type="gopro",
                vlog_shorts_editing=(flow_cfg.vlog_shorts_editing or "both"),
            ) as (temp_channel_id, _):
                short_clips: list[Path] = []
                for idx, video in enumerate(videos_to_render, 1):
                    rich_console.print(f"\n[bold]({idx}/{len(videos_to_render)})[/bold] {video.name} [{video.parent.name[:40]}]")
                    out_files = process(
                        video_path=video,
                        channel=temp_channel_id,
                        max_clips=max_clips,
                        fast=fast,
                        no_captions=True,
                        no_upload=True,
                        skip_smart_crop=True,
                        caption_line1="DAILY VLOG",
                        caption_line2="KTM DUKE 390",
                        bg_music_tracks=insta_bg_tracks,
                        bg_music_volume=0.55,
                        music_only_audio=True,
                    )
                    short_clips.extend(out_files)
                    _get_status_tracker().unit_done(shorts_added=len(out_files))

                if not short_clips:
                    rich_console.print("[yellow]No shorts generated from source videos.[/yellow]")
                    raise typer.Exit(0)
        finally:
            _stop_status_reporter()

        rich_console.print("\n[bold green]Done.[/bold green] Music-only shorts flow completed.")
        rich_console.print(f"  Shorts rendered: {len(short_clips)}")
        return

    if flow_type == "vlog_gopro_short_form_editing_style_3":
        from app.gopro_yaml_flow import run_gopro_yaml_flow

        yaml_value = yaml_config or (Path(flow_cfg.yaml_config) if flow_cfg.yaml_config else None)
        if yaml_value is None:
            rich_console.print(
                "[bold red]Style 3 requires --yaml-config PATH[/bold red]"
            )
            raise typer.Exit(1)
        if not yaml_value.is_absolute():
            project_root = Path(__file__).resolve().parent.parent
            yaml_value = project_root / yaml_value

        try:
            rendered_count, failed_count = run_gopro_yaml_flow(
                input_folder=input_path,
                output_folder=output_path,
                yaml_config=yaml_value,
                project_root=Path(__file__).resolve().parent.parent,
                overlay_path=overlay_path,
            )
        except (FileNotFoundError, ValueError) as exc:
            rich_console.print(f"[bold red]{exc}[/bold red]")
            raise typer.Exit(1)

        rich_console.print(
            f"\n[bold green]Done.[/bold green] Generated {rendered_count} YAML/remaining-footage clips "
            f"({failed_count} failed)."
        )
        return

    if flow_type in shortform_types:
        # For vlog_gopro flows, scan all subfolders recursively
        if "vlog_gopro" in flow_type:
            all_videos: list[Path] = []
            root_videos = _discover_flow_videos(flow_cfg.input_folder, extensions=short_extensions)
            all_videos.extend(root_videos)
            for subfolder in sorted([p for p in input_path.rglob("*") if p.is_dir()]):
                sub_videos = _discover_flow_videos(str(subfolder), extensions=short_extensions)
                all_videos.extend(sub_videos)
            videos = all_videos
        else:
            # Non-vlog flows: scan root only
            videos = _discover_flow_videos(flow_cfg.input_folder, extensions=short_extensions)
        
        if not videos:
            rich_console.print(f"[yellow]No videos found in {input_path}[/yellow]")
            raise typer.Exit(0)

        _get_status_tracker().begin_channel(flow, len(videos), unit_label="Videos")
        _reporter = _start_status_reporter()
        if _reporter is not None:
            rich_console.print("[cyan]Telegram reporter active for run-flow[/cyan]")

        channel_type = "gopro" if "vlog_gopro" in flow_type else "tutorial"
        gopro_mode = "editing2" if flow_type.endswith("style_2") else "editing1"
        short_name_suffix = ""
        if flow_type == "vlog_gopro_short_form_editing_style_1":
            short_name_suffix = "_style1"
        elif flow_type == "vlog_gopro_short_form_editing_style_2":
            short_name_suffix = "_style2"

        try:
            with _temporary_flow_channel(
                flow_key=flow,
                flow_cfg=flow_cfg,
                channel_type=channel_type,
                vlog_shorts_editing=gopro_mode,
            ) as (temp_channel_id, _):
                rendered_count = 0
                for idx, video in enumerate(videos, 1):
                    rich_console.print(f"\n[bold]({idx}/{len(videos)})[/bold] {video.name}")
                    output_name_override = None
                    if short_name_suffix and channel_type == "gopro":
                        output_name_override = f"{sanitize_filename(video.stem)}{short_name_suffix}"
                    out_files = process(
                        video_path=video,
                        channel=temp_channel_id,
                        max_clips=max_clips,
                        fast=fast,
                        no_captions=False,
                        no_upload=True,
                        output_name_override=output_name_override,
                        caption_line1="DAILY VLOG - IT ENGINEER" if channel_type == "gopro" else "",
                        caption_line2="KTM DUKE 390" if channel_type == "gopro" else "",
                    )
                    rendered_count += len(out_files)
                    _get_status_tracker().unit_done(shorts_added=len(out_files))
        finally:
            _stop_status_reporter()

        rich_console.print(f"\n[bold green]Done.[/bold green] Generated {rendered_count} short clips.")
        return

    if flow_type == "vlog_gopro_long_form":
        subfolders = discover_subfolders(flow_cfg.input_folder)
        root_videos = _discover_flow_videos(flow_cfg.input_folder, extensions=short_extensions)
        if root_videos:
            subfolders.setdefault(sanitize_filename(input_path.name), root_videos)
        if not subfolders:
            rich_console.print(f"[yellow]No subfolders with videos found in {input_path}[/yellow]")
            raise typer.Exit(0)

        _get_status_tracker().begin_channel(flow, len(subfolders), unit_label="Folders")
        _reporter = _start_status_reporter()
        if _reporter is not None:
            rich_console.print("[cyan]Telegram reporter active for run-flow[/cyan]")

        try:
            success = 0
            for folder_name, videos in subfolders.items():
                out_file = output_path / f"{folder_name}_LONG_FORM.mp4"
                result = generate_longform(videos=videos, output_path=out_file, overlay_path=overlay_path)
                if result.success:
                    success += 1
                    rich_console.print(f"  [green]✓[/green] {out_file.name}")
                else:
                    rich_console.print(f"  [red]✗[/red] {out_file.name}")
                    for err in result.errors:
                        rich_console.print(f"    - {err}")
                _get_status_tracker().unit_done(long_added=1 if result.success else 0)
        finally:
            _stop_status_reporter()

        rich_console.print(f"\n[bold green]Done.[/bold green] Long-form outputs created: {success}/{len(subfolders)}")
        return

    if flow_type in {"camera_facing_long_form", "tutorial_long_form"}:
        videos = _discover_flow_videos(flow_cfg.input_folder, extensions=short_extensions)
        if not videos:
            rich_console.print(f"[yellow]No videos found in {input_path}[/yellow]")
            raise typer.Exit(0)

        success = 0
        suffix = "camera_longform" if flow_type == "camera_facing_long_form" else "tutorial_longform"
        for video in videos:
            out_name = f"{sanitize_filename(get_channel_video_name(video, flow_cfg.input_folder))}_{suffix}.mp4"
            out_file = output_path / out_name
            result = generate_camera_recording_longform(
                input_video=video,
                output_path=out_file,
                words_per_line=words_per_line,
                overlay_path=overlay_path,
            )
            if result.success:
                success += 1
                rich_console.print(f"  [green]✓[/green] {out_file.name}")
            else:
                rich_console.print(f"  [red]✗[/red] {out_file.name}")
                for err in result.errors:
                    rich_console.print(f"    - {err}")

        rich_console.print(f"\n[bold green]Done.[/bold green] Long-form outputs created: {success}/{len(videos)}")
        return

    if flow_type == "cooking_long_form":
        videos = _discover_flow_videos(flow_cfg.input_folder, extensions=short_extensions)
        if not videos:
            rich_console.print(f"[yellow]No videos found in {input_path}[/yellow]")
            raise typer.Exit(0)
        out_file = output_path / f"{sanitize_filename(input_path.name)}_cooking_longform.mp4"
        result = generate_cooking_recording_longform(
            input_videos=videos,
            output_path=out_file,
            overlay_path=overlay_path,
        )
        if not result.success:
            rich_console.print("[bold red]Cooking long-form render failed.[/bold red]")
            for err in result.errors:
                rich_console.print(f"  - {err}")
            raise typer.Exit(1)
        rich_console.print(f"\n[bold green]Done.[/bold green] {out_file}")
        return

    if flow_type == "cooking_short_form":
        videos = _discover_flow_videos(flow_cfg.input_folder, extensions=short_extensions)
        if not videos:
            rich_console.print(f"[yellow]No videos found in {input_path}[/yellow]")
            raise typer.Exit(0)
        out_file = output_path / f"{sanitize_filename(input_path.name)}_cooking_shortform.mp4"
        result = generate_cooking_shortform(
            input_videos=videos,
            output_path=out_file,
            overlay_path=overlay_path,
        )
        if not result.success:
            rich_console.print("[bold red]Cooking short-form render failed.[/bold red]")
            for err in result.errors:
                rich_console.print(f"  - {err}")
            raise typer.Exit(1)
        rich_console.print(f"\n[bold green]Done.[/bold green] {out_file}")
        return

    if flow_type == "hyperlapse_merge":
        photo_extensions = {".jpg", ".jpeg", ".png", ".webp", ".heic"}

        def _folder_has_direct_videos(folder: Path) -> bool:
            return any(
                p.is_file() and p.suffix.lower() in short_extensions
                for p in folder.iterdir()
            )

        def _folder_has_direct_media(folder: Path) -> bool:
            valid_exts = set(short_extensions) | photo_extensions
            return any(
                p.is_file() and p.suffix.lower() in valid_exts
                for p in folder.iterdir()
            )

        candidate_folders: list[Path] = []
        if _folder_has_direct_videos(input_path):
            candidate_folders.append(input_path)

        for folder in sorted([p for p in input_path.rglob("*") if p.is_dir()]):
            if _folder_has_direct_videos(folder):
                candidate_folders.append(folder)

        # Dedupe while preserving order.
        seen: set[Path] = set()
        candidate_folders = [f for f in candidate_folders if not (f in seen or seen.add(f))]

        if not candidate_folders:
            rich_console.print(f"[yellow]No videos found in {input_path}[/yellow]")
            raise typer.Exit(0)

        yt_dir = output_path / "yt"
        insta_dir = output_path / "insta"
        yt_dir.mkdir(parents=True, exist_ok=True)
        insta_dir.mkdir(parents=True, exist_ok=True)

        rendered = 0
        failed = 0
        for topic_index, folder in enumerate(candidate_folders):
            if not _folder_has_direct_media(folder):
                continue

            rel = folder.relative_to(input_path)
            topic_name = sanitize_filename(str(rel).replace("/", "_")) if rel.parts else sanitize_filename(input_path.name)
            base_file = output_path / f"_tmp_{topic_name}_hyperlapse_merge.mp4"
            out_yt = yt_dir / f"{topic_name}_hyperlapse_merge_yt.mp4"
            out_insta = insta_dir / f"{topic_name}_hyperlapse_merge_insta.mp4"

            rich_console.print(f"\n[bold]Hyperlapse topic:[/bold] {folder}")
            result = create_hyperlapse_merge(
                input_folder=folder,
                output_path=base_file,
                overlay_path=overlay_path,
                bgm_subdir=None,
            )
            if not result.success:
                failed += 1
                rich_console.print(f"  [red]✗[/red] {topic_name}")
                for err in result.errors:
                    rich_console.print(f"    - {err}")
                continue

            yt_ok, yt_err = create_hyperlapse_audio_variant(
                source_video=base_file,
                output_video=out_yt,
                bgm_subdir="yt",
                track_index_hint=topic_index,
                bg_volume=0.40,
            )
            insta_ok, insta_err = create_hyperlapse_audio_variant(
                source_video=base_file,
                output_video=out_insta,
                bgm_subdir="hyperlapse",
                track_index_hint=topic_index,
                bg_volume=0.50,
            )
            base_file.unlink(missing_ok=True)

            if not yt_ok:
                rich_console.print(f"    [yellow]YT BGM warning:[/yellow] {yt_err}")
            if not insta_ok:
                rich_console.print(f"    [yellow]Insta BGM warning:[/yellow] {insta_err}")

            rendered += 1
            rich_console.print(
                f"  [green]✓[/green] {out_yt.name}, {out_insta.name} "
                f"(videos: {result.videos_merged}, images: {result.images_merged})"
            )

        if rendered == 0:
            rich_console.print("[bold red]Hyperlapse merge render failed.[/bold red]")
            raise typer.Exit(1)

        rich_console.print(
            f"\n[bold green]Done.[/bold green] Hyperlapse outputs created: {rendered}"
            + (f" (failed: {failed})" if failed else "")
        )
        return

    rich_console.print(f"[bold red]Unsupported flow type: {flow_type}[/bold red]")
    raise typer.Exit(1)


@app.command()
def process(
    video_path: Path = typer.Argument(..., help="Path to the input video file."),
    channel: Optional[str] = typer.Option(None, "--channel", "-c", help="Channel name from config."),
    max_clips: Optional[int] = typer.Option(None, "--max-clips", "-n", help="Maximum clips to generate."),
    fast: bool = typer.Option(False, "--fast", "-f", help="Fast mode: use tiny model, skip word timestamps."),
    no_captions: bool = typer.Option(False, "--no-captions", help="Skip caption generation."),
    no_upload: bool = typer.Option(False, "--no-upload", help="Skip upload even if enabled."),
    render_workers: Optional[int] = None,
    output_name_override: Optional[str] = None,
    skip_smart_crop: bool = False,
    caption_line1: str = "",
    caption_line2: str = "",
    bg_music_tracks: Optional[list[Path]] = None,
    bg_music_volume: float = 0.55,
    music_only_audio: bool = False,
) -> list[Path]:
    """Process a single video and generate shorts/reels."""
    _init()
    config = get_config()

    if not video_path.exists():
        rich_console.print(f"[bold red]Video not found: {video_path}[/bold red]")
        raise typer.Exit(1)

    # Resolve channel config
    ch_config = config.channels.get(channel) if channel else None

    # Determine output directory and video name prefix
    if ch_config and ch_config.output_folder:
        output_dir = get_channel_output_dir(ch_config.output_folder)
        video_name = (
            sanitize_filename(output_name_override)
            if output_name_override
            else get_channel_video_name(video_path, ch_config.input_folder)
        )
    else:
        output_dir = get_output_dir(video_path, config.output.base_dir)
        video_name = sanitize_filename(output_name_override) if output_name_override else sanitize_filename(video_path.stem)

    rich_console.print(f"\n[bold cyan]Processing:[/bold cyan] {video_path.name}")
    if ch_config:
        rich_console.print(f"  Channel: {ch_config.name}")
    rich_console.print(f"  Output name: {video_name}")
    rich_console.print("=" * 60)

    # Step 1: Detect video properties
    rich_console.print("\n[bold]Step 1:[/bold] Analyzing video...")
    video_info = detect_video(video_path)

    # Prefer channel-configured type over path/aspect-ratio heuristics.
    # Treat vlog channels as gopro for clip-selection/render behavior.
    category_map = {
        "tutorial": VideoCategory.TUTORIAL,
        "vertical": VideoCategory.VERTICAL,
        "gopro": VideoCategory.GOPRO,
        "vlog": VideoCategory.GOPRO,
    }
    if ch_config and ch_config.type in category_map:
        configured_category = category_map[ch_config.type]
        if video_info.category != configured_category:
            logger.info(
                "video_category_overridden",
                detected=video_info.category.value,
                configured=configured_category.value,
                channel=channel,
                path=str(video_path),
            )
            video_info = replace(video_info, category=configured_category)

    rich_console.print(f"  Resolution: {video_info.width}x{video_info.height}")
    rich_console.print(f"  Duration: {video_info.duration:.1f}s ({video_info.duration / 60:.1f} min)")
    rich_console.print(f"  FPS: {video_info.fps}")
    rich_console.print(f"  Aspect Ratio: {video_info.aspect_ratio.value}")
    rich_console.print(f"  Category: {video_info.category.value}")

    # Step 2: Select clips
    rich_console.print("\n[bold]Step 2:[/bold] Selecting clips...")
    selector = ClipSelector(fast=fast)
    selection = selector.select_clips(video_path, video_info, max_clips=max_clips)

    rich_console.print(f"  Candidates analyzed: {selection.total_candidates}")
    rich_console.print(f"  Clips selected: {selection.selected_count}")

    if not selection.clips:
        rich_console.print("[yellow]No suitable clips found.[/yellow]")
        return []

    # Guard against selector edge-cases where clip bounds exceed source duration.
    valid_clips = []
    dropped_clips = 0
    max_duration = float(video_info.duration)
    for clip in selection.clips:
        clip.start = max(0.0, min(float(clip.start), max_duration))
        clip.end = max(clip.start, min(float(clip.end), max_duration))
        if (clip.end - clip.start) < 0.6:
            dropped_clips += 1
            continue
        valid_clips.append(clip)

    selection.clips = valid_clips
    if dropped_clips:
        logger.warning(
            "invalid_clips_dropped",
            video=str(video_path),
            dropped=dropped_clips,
            remaining=len(selection.clips),
        )
        rich_console.print(
            f"  [yellow]Dropped invalid clips:[/yellow] {dropped_clips} "
            f"(remaining: {len(selection.clips)})"
        )

    if not selection.clips:
        rich_console.print("[yellow]No valid clips remained after bounds checks.[/yellow]")
        return []

    # Step 3: Derive hook lines + optional captions
    subtitle_paths: dict[int, Path] = {}

    # Vlog/gopro shorts use the folder-name "<name> Part N" caption rendered from the
    # output filename. They do NOT burn transcribed word-subtitles, so the entire
    # transcription + hook-line + caption step is skipped (saves a full transcription pass).
    is_filename_caption_style = bool(ch_config and ch_config.type in ("vlog", "gopro"))

    if is_filename_caption_style:
        rich_console.print(
            "\n[bold]Step 3:[/bold] Skipping transcription/captions "
            "(caption = folder name + part)."
        )
    else:
        rich_console.print("\n[bold]Step 3:[/bold] Preparing hook lines and captions...")

        # Reuse transcription from clip selection when available.
        transcription = getattr(selector, '_last_transcription', None)
        if transcription is None:
            try:
                transcription = selector.transcriber.transcribe(video_path)
            except Exception as exc:
                logger.warning("hook_transcription_failed", video=str(video_path), error=str(exc))
                transcription = None

        hook_keywords = ch_config.hook_keywords if ch_config else []
        for clip in selection.clips:
            if clip.hook_text:
                continue

            hook_line = ""
            if transcription is not None:
                hook_line = _extract_hook_line_for_clip(
                    clip_start=clip.start,
                    clip_end=clip.end,
                    segments=transcription.segments,
                    preferred_keywords=hook_keywords,
                )

            if not hook_line:
                hook_line = _build_fallback_hook_line(
                    preferred_keywords=hook_keywords,
                    video_name=video_name,
                )

            clip.hook_text = hook_line

        if not no_captions and config.captions.enabled and transcription is not None:
            caption_gen = CaptionGenerator()
            for idx, clip in enumerate(selection.clips):
                sub_path = output_dir / f"{video_name}_part{idx + 1:03d}"
                srt_path = caption_gen.generate_srt(
                    transcription, sub_path,
                    clip_start=clip.start, clip_end=clip.end,
                )
                caption_gen.generate_ass(
                    transcription, sub_path,
                    clip_start=clip.start, clip_end=clip.end,
                )
                subtitle_paths[idx] = srt_path
            rich_console.print(f"  Generated {len(subtitle_paths)} subtitle files")
        elif not no_captions and config.captions.enabled:
            rich_console.print("  [yellow]Captions skipped due to transcription failure.[/yellow]")

    # Initialize renderer with channel-aware configuration
    # Get overlay/socials from channel config
    overlay_path: Path | None = None
    hook_text = ""
    channel_type = "tutorial"
    gopro_layout = "classic"
    gopro_editing_mode = "editing1"
    if ch_config:
        socials = ch_config.socials_file or ch_config.social_footer
        if socials:
            overlay_path = Path(socials)
        hook_text = ch_config.intro_text
        # Renderer currently supports tutorial/gopro layouts; map vlog -> gopro.
        channel_type = "gopro" if ch_config.type == "vlog" else ch_config.type
        raw_editing = (ch_config.vlog_shorts_editing or "editing1").strip().lower()
        if channel_type == "gopro":
            if raw_editing in ("both", "editing_both", "all", "dual"):
                gopro_editing_mode = "both"
                gopro_layout = "classic"
            elif raw_editing in ("editing2", "orange_70_15_15", "v2"):
                gopro_editing_mode = "editing2"
                gopro_layout = "orange_70_15_15"
            else:
                gopro_editing_mode = "editing1"
                gopro_layout = "classic"

    # Step 4: Render clips (now that channel_type is known)
    rich_console.print("\n[bold]Step 4:[/bold] Rendering clips...")
    # Skip SmartCrop initialization for gopro flows (not needed; already handled by channel_type logic)
    renderer = Renderer(skip_smart_crop=(skip_smart_crop or channel_type == "gopro"))

    max_workers = max(1, int(render_workers) if render_workers else int(getattr(config.processing, "max_workers", 4)))
    if channel_type == "gopro":
        # Keep GoPro renders stable at high quality by avoiding heavy parallel contention.
        max_workers = min(max_workers, 1)

    with create_progress() as progress:
        render_variants: list[tuple[str, str]] = [(video_name, gopro_layout)]
        if channel_type == "gopro" and gopro_editing_mode == "both":
            render_variants = [
                (f"{video_name}_style1", "classic"),
                (f"{video_name}_style2", "orange_70_15_15"),
            ]
        elif channel_type == "gopro" and gopro_editing_mode == "editing1" and not video_name.endswith("_style1"):
            render_variants = [(f"{video_name}_style1", "classic")]
        elif channel_type == "gopro" and gopro_editing_mode == "editing2" and not video_name.endswith("_style2"):
            render_variants = [(f"{video_name}_style2", "orange_70_15_15")]

        task = progress.add_task("Rendering clips...", total=len(selection.clips) * len(render_variants))
        results = []

        if len(render_variants) == 1:
            # Single-style render: process all selected clips in one renderer call
            # to avoid repeated setup and per-clip orchestration overhead.
            variant_name, variant_layout = render_variants[0]
            variant_results = renderer.render_clips(
                video_path=video_path,
                clips=selection.clips,
                video_info=video_info,
                output_dir=output_dir,
                output_name=variant_name,
                subtitle_paths=subtitle_paths if subtitle_paths else None,
                overlay_path=overlay_path,
                hook_text=hook_text,
                channel_type=channel_type,
                gopro_layout=variant_layout,
                caption_line1=caption_line1,
                caption_line2=caption_line2,
                bg_music_tracks=bg_music_tracks,
                bg_music_volume=bg_music_volume,
                music_only_audio=music_only_audio,
            )
            results.extend(variant_results)
            progress.advance(task, advance=len(selection.clips))
        else:
            # Render each style in a separate deterministic pass so part-numbering
            # is stable and both styles are always produced for every selected clip.
            for variant_name, variant_layout in render_variants:
                local_renderer = Renderer(skip_smart_crop=(skip_smart_crop or channel_type == "gopro"))
                variant_results = local_renderer.render_clips(
                    video_path=video_path,
                    clips=selection.clips,
                    video_info=video_info,
                    output_dir=output_dir,
                    output_name=variant_name,
                    subtitle_paths=subtitle_paths if subtitle_paths else None,
                    overlay_path=overlay_path,
                    hook_text=hook_text,
                    channel_type=channel_type,
                    gopro_layout=variant_layout,
                    caption_line1=caption_line1,
                    caption_line2=caption_line2,
                    bg_music_tracks=bg_music_tracks,
                    bg_music_volume=bg_music_volume,
                    music_only_audio=music_only_audio,
                )
                results.extend(variant_results)
                progress.advance(task, advance=len(selection.clips))

    # Summary
    successful = sum(1 for r in results if r.success)
    failed = len(results) - successful
    rich_console.print(f"\n[bold green]Complete![/bold green]")
    rich_console.print(f"  Output: {output_dir}/")
    rich_console.print(f"  Clips: {successful} rendered, {failed} failed")

    # Step 5: Upload (if enabled)
    if not no_upload and channel:
        if ch_config and ch_config.upload_enabled:
            rich_console.print("\n[bold]Step 5:[/bold] Scheduling uploads...")
            scheduler = Scheduler()
            video_files = [r.output_path for r in results if r.success]
            scheduler.schedule_uploads(
                video_paths=video_files,
                channel_name=channel,
                title_prefix=video_name,
            )
            rich_console.print(f"  Scheduled {len(video_files)} uploads")

    return [r.output_path for r in results if r.success]


def _run_vlog_workflow(
    vlog_folder: Path,
    channel: str,
    max_clips: Optional[int],
    fast: bool,
    no_upload: bool,
    music_only: bool = False,
) -> None:
    """
    Full vlog workflow:
    1) Discover timeline metadata for mixed media.
    2) Start long-form generation and short-form generation in parallel.
    3) Generate long-form captions when long-form is ready.
    4) Export platform variants using standard audio workflow.
    5) Upload YouTube exports and move generated files to trash only after successful upload.

    When ``music_only`` is True, raw audio is dropped from every output and
    replaced with background music: YouTube outputs use ``assets/bgmusic/yt``
    and Instagram outputs use ``assets/bgmusic/insta``.
    """
    _init()
    config = get_config()

    if not vlog_folder.exists() or not vlog_folder.is_dir():
        rich_console.print(f"[bold red]Vlog folder not found: {vlog_folder}[/bold red]")
        raise typer.Exit(1)

    ch_config = config.channels.get(channel)
    if not ch_config:
        rich_console.print(f"[bold red]Channel not found: {channel}[/bold red]")
        rich_console.print(f"  Available: {', '.join(config.channels.keys())}")
        raise typer.Exit(1)

    output_dir = get_channel_output_dir(ch_config.output_folder)
    output_dir.mkdir(parents=True, exist_ok=True)
    longform_name = f"{sanitize_filename(vlog_folder.name)}_LONG_FORM.mp4"
    longform_path = output_dir / longform_name

    longform_overlay_path: Path | None = None
    socials = ch_config.socials_file or ch_config.social_footer
    if socials:
        candidate = Path(socials)
        if candidate.exists():
            longform_overlay_path = candidate

    rich_console.print("\n[bold cyan]Vlog Workflow[/bold cyan]")
    rich_console.print(f"  Vlog folder: {vlog_folder}")
    rich_console.print(f"  Channel:     {ch_config.name} ({channel})")
    rich_console.print(f"  Long-form:   {longform_path}")
    if music_only:
        rich_console.print("  Audio:       [magenta]Music-only[/magenta] (YT: assets/bgmusic/yt, Insta: assets/bgmusic/insta)")
    rich_console.print("=" * 60)

    # Discover timeline metadata once; use it for both long-form and short-form flows.
    timeline_items = discover_vlog_media(vlog_folder)
    if not timeline_items:
        rich_console.print("[bold red]No media files found in vlog folder.[/bold red]")
        raise typer.Exit(1)

    source_videos = [item.path for item in timeline_items if item.kind == "video"]
    if not source_videos:
        rich_console.print("[bold red]No video files found for shorts generation.[/bold red]")
        raise typer.Exit(1)

    rich_console.print(f"\n[bold]Step 1:[/bold] Timeline discovered ({len(timeline_items)} items)")
    rich_console.print(f"  Videos for shorts: {len(source_videos)}")

    # Step 2: Run long-form and short-form pipelines independently in parallel.
    rich_console.print("\n[bold]Step 2:[/bold] Running long-form and short-form pipelines in parallel...")

    def _build_longform():
        return create_vlog_longform(
            vlog_folder=vlog_folder,
            output_path=longform_path,
            overlay_path=longform_overlay_path,
        )

    def _process_source_video(video_path: Path) -> list[Path]:
        return process(
            video_path=video_path,
            channel=channel,
            max_clips=max_clips,
            fast=fast,
            no_captions=False,
            no_upload=True,
            render_workers=1,
            output_name_override=vlog_folder.name,
        )

    short_clips: list[Path] = []
    short_errors = 0
    # Keep short renders serialized to preserve part ordering for shared vlog clip names.
    short_workers = 1

    with ThreadPoolExecutor(max_workers=short_workers + 1) as executor:
        longform_future = executor.submit(_build_longform)
        short_futures = [
            executor.submit(_process_source_video, video_path)
            for video_path in source_videos
        ]

        for future in as_completed(short_futures):
            try:
                short_clips.extend(future.result())
            except Exception as exc:
                short_errors += 1
                logger.error("vlog_short_video_failed", folder=str(vlog_folder), error=str(exc))

        longform_result = longform_future.result()

    if not longform_result.success:
        rich_console.print("[bold red]Long-form generation failed.[/bold red]")
        for err in longform_result.errors:
            rich_console.print(f"  - {err}")
        raise typer.Exit(1)

    rich_console.print(
        f"  [green]Long-form ready:[/green] {longform_result.output_path.name} "
        f"({len(longform_result.timeline)} timeline items)"
    )
    rich_console.print(
        f"  [green]Shorts from source videos:[/green] {len(short_clips)} clips"
        + (f" ({short_errors} source video(s) failed)" if short_errors else "")
    )

    # Music-only: replace long-form raw audio with the YouTube music pool.
    if music_only:
        if apply_music_only_audio(longform_result.output_path, bgm_subdir="yt"):
            rich_console.print("  [magenta]Long-form audio replaced with YT background music.[/magenta]")
        else:
            rich_console.print(
                "  [yellow]Long-form music swap skipped (no track in assets/bgmusic/yt).[/yellow]"
            )

    # Step 3: Generate captions for long-form output
    rich_console.print("\n[bold]Step 3:[/bold] Generating long-form captions...")
    try:
        longform_transcriber = Transcriber(
            model_name=("tiny" if fast else None),
            word_timestamps=not fast,
        )
        longform_transcription = longform_transcriber.transcribe(longform_result.output_path)

        longform_caption_base = longform_result.output_path.with_suffix("")
        longform_caption_gen = CaptionGenerator()
        srt_path = longform_caption_gen.generate_srt(
            longform_transcription,
            longform_caption_base,
        )
        ass_path = longform_caption_gen.generate_ass(
            longform_transcription,
            longform_caption_base,
            video_width=config.trip.output_width,
            video_height=config.trip.output_height,
        )
        rich_console.print(f"  Captions: {srt_path.name}, {ass_path.name}")
    except Exception as exc:
        logger.warning(
            "longform_caption_generation_failed",
            channel=channel,
            longform=str(longform_result.output_path),
            error=str(exc),
        )
        rich_console.print(f"  [yellow]Long-form captions skipped:[/yellow] {exc}")

    if not short_clips:
        rich_console.print("[yellow]No shorts generated from source videos.[/yellow]")
        raise typer.Exit(0)

    # Step 4: Platform-specific exports
    rich_console.print("\n[bold]Step 4:[/bold] Creating platform exports...")
    exports = create_platform_exports(short_clips=short_clips, output_dir=output_dir, music_only=music_only)

    rich_console.print(f"  YouTube exports:   {len(exports.youtube_exports)}")
    rich_console.print(f"  Instagram exports: {len(exports.instagram_exports)}")

    if exports.mixed_tracks:
        rich_console.print("  Audio mix details:")
        for item in exports.mixed_tracks:
            rich_console.print(f"    - {Path(item['clip']).name}")

    logger.info(
        "vlog_shorts_generation_complete",
        shorts_count=len(exports.source_shorts),
        youtube_count=len(exports.youtube_exports),
        instagram_count=len(exports.instagram_exports),
        output=str(output_dir),
    )

    # Step 5: Optional upload + cleanup
    if no_upload:
        rich_console.print("\n[bold yellow]Upload skipped due to --no-upload.[/bold yellow]")
        return

    if not ch_config.upload_enabled:
        rich_console.print("\n[bold yellow]Upload skipped (upload_enabled=false for channel).[/bold yellow]")
        return

    rich_console.print("\n[bold]Step 5:[/bold] Uploading YouTube exports...")
    logger.info("upload_started", channel=channel, count=len(exports.youtube_exports))

    uploader = YouTubeUploader(channel)
    try:
        uploader.authenticate()
    except Exception as exc:
        logger.error("upload_failed", channel=channel, error=str(exc))
        rich_console.print(f"[bold red]Upload authentication failed:[/bold red] {exc}")
        raise typer.Exit(1)

    upload_results = []
    for video_file in exports.youtube_exports:
        result = uploader.upload(
            video_path=video_file,
            title=video_file.stem,
            description="",
            privacy_status=ch_config.youtube.privacy_status,
        )
        upload_results.append(result)

    success_count = sum(1 for r in upload_results if r.success)
    fail_count = len(upload_results) - success_count

    if fail_count == 0:
        logger.info("upload_completed", channel=channel, uploaded=success_count)
        rich_console.print(f"  [green]Uploaded:[/green] {success_count}/{len(upload_results)}")

        if config.trip.cleanup_after_upload:
            rich_console.print("\n[bold]Step 6:[/bold] Moving generated files to trash...")
            generated_files = [
                longform_result.output_path,
                *exports.source_shorts,
                *exports.youtube_exports,
                *exports.instagram_exports,
            ]
            moved, errors = move_files_to_trash(generated_files)
            rich_console.print(f"  Moved to trash: {len(moved)}")
            if errors:
                rich_console.print(f"  [yellow]Trash move errors: {len(errors)}[/yellow]")
            logger.info("cleanup_complete", moved=len(moved), errors=len(errors))
        else:
            logger.info("cleanup_skipped", reason="cleanup_after_upload_disabled")
            rich_console.print("[yellow]Cleanup skipped (cleanup_after_upload=false).[/yellow]")
    else:
        logger.error("upload_failed", channel=channel, uploaded=success_count, failed=fail_count)
        logger.info("cleanup_skipped", reason="upload_failure")
        rich_console.print(
            f"[bold red]Upload incomplete:[/bold red] {success_count} succeeded, {fail_count} failed. "
            "Cleanup skipped to preserve generated assets for retry."
        )


@app.command(name="vlog")
def vlog(
    vlog_folder: Path = typer.Argument(..., help="Vlog folder containing mixed media files."),
    channel: str = typer.Option(..., "--channel", "-c", help="Channel name from config."),
    max_clips: Optional[int] = typer.Option(None, "--max-clips", "-n", help="Maximum clips to generate from long-form."),
    fast: bool = typer.Option(False, "--fast", "-f", help="Fast mode for shorts generation."),
    no_upload: bool = typer.Option(False, "--no-upload", help="Skip YouTube uploads."),
) -> None:
    """Process any vlog folder containing phone videos/photos and other mixed media."""
    _run_vlog_workflow(
        vlog_folder=vlog_folder,
        channel=channel,
        max_clips=max_clips,
        fast=fast,
        no_upload=no_upload,
    )


@app.command(name="vlog-music")
def vlog_music(
    vlog_folder: Path = typer.Argument(..., help="Vlog folder to process with music-only audio (no raw audio)."),
    channel: str = typer.Option(..., "--channel", "-c", help="Channel name from config."),
    max_clips: Optional[int] = typer.Option(None, "--max-clips", "-n", help="Maximum clips to generate from long-form."),
    fast: bool = typer.Option(False, "--fast", "-f", help="Fast mode for shorts generation."),
    no_upload: bool = typer.Option(False, "--no-upload", help="Skip YouTube uploads."),
) -> None:
    """Music-only vlog workflow: drop raw audio, use background music for every output.

    YouTube outputs (long-form, shorts) pull music from assets/bgmusic/yt;
    Instagram reels pull music from assets/bgmusic/insta. Use this for folders where
    you do not want the original recorded audio.
    """
    _run_vlog_workflow(
        vlog_folder=vlog_folder,
        channel=channel,
        max_clips=max_clips,
        fast=fast,
        no_upload=no_upload,
        music_only=True,
    )


@app.command(name="trip")
def trip(
    trip_folder: Path = typer.Argument(..., help="Deprecated alias for vlog folder containing mixed media files."),
    channel: str = typer.Option(..., "--channel", "-c", help="Channel name from config."),
    max_clips: Optional[int] = typer.Option(None, "--max-clips", "-n", help="Maximum clips to generate from long-form."),
    fast: bool = typer.Option(False, "--fast", "-f", help="Fast mode for shorts generation."),
    no_upload: bool = typer.Option(False, "--no-upload", help="Skip YouTube uploads."),
) -> None:
    """Backward-compatible alias for the vlog command."""
    rich_console.print("[yellow]Note: Use 'vlog' command; 'trip' remains as a backward-compatible alias.[/yellow]")
    _run_vlog_workflow(
        vlog_folder=trip_folder,
        channel=channel,
        max_clips=max_clips,
        fast=fast,
        no_upload=no_upload,
    )


@app.command(name="refresh-trending-audio")
def refresh_trending_audio(
    limit: int = typer.Option(25, "--limit", "-n", help="Number of audio tracks to ingest."),
) -> None:
    """Refresh local trending audio manifests from the configured provider."""
    _init()
    provider = TrendingAudioProvider()

    if not provider.is_enabled():
        rich_console.print("[yellow]Trending provider is disabled in configs/app.yaml[/yellow]")
        raise typer.Exit(0)

    summary = provider.refresh(limit=max(1, limit))
    rich_console.print("[bold green]Trending audio refreshed[/bold green]")
    rich_console.print(f"  Provider:  {summary.provider}")
    rich_console.print(f"  Total:     {summary.total_tracks}")
    rich_console.print(f"  Instagram: {summary.instagram_tracks}")
    rich_console.print(f"  YouTube:   {summary.youtube_tracks}")
    rich_console.print(f"  Manifest:  {summary.instagram_manifest}")
    rich_console.print(f"  Manifest:  {summary.youtube_manifest}")


@app.command()
def batch(
    directory: Path = typer.Argument(None, help="Directory containing videos to process."),
    channel: Optional[str] = typer.Option(None, "--channel", "-c", help="Channel name (auto-discovers videos from channel input folder)."),
    max_clips: Optional[int] = typer.Option(None, "--max-clips", "-n", help="Max clips per video."),
    fast: bool = typer.Option(False, "--fast", "-f", help="Fast mode: use tiny model, skip word timestamps."),
    extensions: str = typer.Option("mp4,mov,avi,mkv", "--ext", help="Video extensions to process."),
) -> None:
    """
    Batch process all videos in a directory or channel.

    If --channel is specified, recursively discovers all videos in the channel's
    input folder (supports nested subfolders like trip_01/, trip_02/).

    Output is flat per channel:
        output/krgd_vlogs/trip_01_video1_part001.mp4
    """
    _init()
    config = get_config()

    ext_list = [f".{e.strip()}" for e in extensions.split(",")]

    # Determine video list
    if channel:
        ch_config = config.channels.get(channel)
        if not ch_config:
            rich_console.print(f"[bold red]Channel not found: {channel}[/bold red]")
            rich_console.print(f"  Available: {', '.join(config.channels.keys())}")
            raise typer.Exit(1)

        # For vlog channels, batch mode must be longform-first, then shorts.
        if ch_config.type == "vlog":
            input_path = Path(ch_config.input_folder)
            subfolders = sorted([d for d in input_path.iterdir() if d.is_dir()]) if input_path.exists() else []

            if not subfolders:
                rich_console.print(f"[yellow]No vlog subfolders found in {ch_config.input_folder}/[/yellow]")
                raise typer.Exit(0)

            rich_console.print(f"\n[bold cyan]Channel:[/bold cyan] {ch_config.name}")
            rich_console.print(f"[bold cyan]Input:[/bold cyan]   {ch_config.input_folder}/")
            rich_console.print(f"[bold cyan]Output:[/bold cyan]  {ch_config.output_folder}/")
            rich_console.print(f"[bold cyan]Mode:[/bold cyan]    vlog longform -> shorts")
            rich_console.print(f"[bold cyan]Folders:[/bold cyan] {len(subfolders)} found")
            rich_console.print("=" * 60)

            _get_status_tracker().begin_channel(ch_config.name, len(subfolders), unit_label="Folders")
            _start_status_reporter()

            results: list[dict[str, str | int]] = []
            for idx, subfolder in enumerate(subfolders, 1):
                rich_console.print(f"\n[bold]({idx}/{len(subfolders)})[/bold] {subfolder.name}")
                try:
                    _run_vlog_workflow(
                        vlog_folder=subfolder,
                        channel=channel,
                        max_clips=max_clips,
                        fast=fast,
                        no_upload=True,
                    )
                except SystemExit as e:
                    logger.error("batch_vlog_failed", channel=channel, folder=str(subfolder), error=f"typer_exit:{e}")
                except Exception as e:
                    rich_console.print(f"  [red]Error: {e}[/red]")
                    logger.error("batch_vlog_failed", channel=channel, folder=str(subfolder), error=str(e))

                row = _classify_vlog_outcome(
                    folder=subfolder,
                    output_folder=ch_config.output_folder,
                    extensions=ext_list,
                )
                results.append(row)

                _get_status_tracker().unit_done(
                    long_added=1 if str(row["longform"]) == "ok" else 0,
                    shorts_added=int(row["shorts"]) if str(row["shorts"]).isdigit() else 0,
                )

                rich_console.print(
                    "  [bold]Folder result:[/bold] "
                    f"{row['outcome']} | input_videos={row['input_videos']} | "
                    f"shorts={row['shorts']} | longform={row['longform']}"
                )

            success_count = sum(1 for r in results if r["outcome"] == "SUCCESS")
            partial_count = sum(1 for r in results if str(r["outcome"]).startswith("PARTIAL"))
            fail_count = len(results) - success_count - partial_count

            report_path = _write_vlog_summary_report(channel=channel, rows=results)

            summary_table = Table(title="Vlog Folder Summary")
            summary_table.add_column("Outcome", style="bold")
            summary_table.add_column("Folder")
            summary_table.add_column("Input")
            summary_table.add_column("Shorts")
            summary_table.add_column("Longform")
            for row in results:
                summary_table.add_row(
                    str(row["outcome"]),
                    str(row["folder"]),
                    str(row["input_videos"]),
                    str(row["shorts"]),
                    str(row["longform"]),
                )

            rich_console.print("\n")
            rich_console.print(summary_table)
            rich_console.print(f"\n[bold green]Batch complete![/bold green]")
            rich_console.print(
                f"  Vlog folders — Success: {success_count} | Partial: {partial_count} | Failed: {fail_count}"
            )
            rich_console.print(f"  Report: {report_path}")

            rerun_rows = [r for r in results if r["outcome"] != "SUCCESS"]
            if rerun_rows:
                rich_console.print("\n[bold yellow]Rerun commands for non-success folders:[/bold yellow]")
                for row in rerun_rows:
                    cmd = str(row["rerun"]).replace("{channel}", channel)
                    rich_console.print(f"  {cmd}")
            _stop_status_reporter()
            return

        videos = discover_channel_videos(ch_config.input_folder, ext_list)
        if not videos:
            rich_console.print(f"[yellow]No videos found in {ch_config.input_folder}/[/yellow]")
            raise typer.Exit(0)

        rich_console.print(f"\n[bold cyan]Channel:[/bold cyan] {ch_config.name}")
        rich_console.print(f"[bold cyan]Input:[/bold cyan]   {ch_config.input_folder}/")
        rich_console.print(f"[bold cyan]Output:[/bold cyan]  {ch_config.output_folder}/")
        rich_console.print(f"[bold cyan]Socials:[/bold cyan] {ch_config.socials_file}")
        rich_console.print(f"[bold cyan]Videos:[/bold cyan]  {len(videos)} found")
        rich_console.print("=" * 60)

    elif directory:
        if not directory.exists():
            rich_console.print(f"[bold red]Directory not found: {directory}[/bold red]")
            raise typer.Exit(1)

        videos = sorted(
            f for f in directory.rglob("*")
            if f.is_file() and f.suffix.lower() in ext_list
        )
        if not videos:
            rich_console.print(f"[yellow]No video files found in {directory}[/yellow]")
            raise typer.Exit(0)

        rich_console.print(f"\n[bold cyan]Batch Processing:[/bold cyan] {len(videos)} videos")
        rich_console.print("=" * 60)
    else:
        rich_console.print("[bold red]Specify either a directory or --channel[/bold red]")
        raise typer.Exit(1)

    success_count = 0
    fail_count = 0

    _channel_display = ch_config.name if (channel and ch_config) else "Batch"
    _get_status_tracker().begin_channel(_channel_display, len(videos), unit_label="Videos")
    _start_status_reporter()

    for idx, video in enumerate(videos, 1):
        rich_console.print(f"\n[bold]({idx}/{len(videos)})[/bold] {video.name}")
        try:
            rendered = process(
                video_path=video,
                channel=channel,
                max_clips=max_clips,
                fast=fast,
                no_captions=False,
                no_upload=True,  # Don't upload during batch, schedule separately
            )
            if rendered:
                success_count += 1
        except SystemExit:
            pass  # typer.Exit from process (e.g. no clips found)
        except Exception as e:
            rich_console.print(f"  [red]Error: {e}[/red]")
            logger.error("batch_video_failed", video=str(video), error=str(e))
            fail_count += 1
            _get_status_tracker().unit_done()
            continue

        _get_status_tracker().unit_done(
            shorts_added=len(rendered) if isinstance(rendered, (list, tuple)) else (1 if rendered else 0)
        )

    rich_console.print(f"\n[bold green]Batch complete![/bold green]")
    rich_console.print(f"  Shorts — Processed: {success_count} | Failed: {fail_count}")

    # Auto-generate long-form videos for gopro channels
    if channel and ch_config and ch_config.type == "gopro":
        rich_console.print(f"\n[bold cyan]Generating long-form videos for {channel}...[/bold cyan]")
        try:
            longform(channel=channel, subfolder=None, no_overlay=False)
        except SystemExit:
            pass
        except Exception as e:
            rich_console.print(f"  [red]Long-form error: {e}[/red]")

    _stop_status_reporter()


@app.command(name="audit-vlog")
def audit_vlog(
    channel: str = typer.Option(..., "--channel", "-c", help="Vlog channel name to audit."),
    extensions: str = typer.Option("mp4,mov,avi,mkv", "--ext", help="Video extensions to evaluate in input folders."),
) -> None:
    """Audit vlog folder processing status without running any rendering."""
    _init()
    config = get_config()

    ch_config = config.channels.get(channel)
    if not ch_config:
        rich_console.print(f"[bold red]Channel not found: {channel}[/bold red]")
        rich_console.print(f"  Available: {', '.join(config.channels.keys())}")
        raise typer.Exit(1)

    if ch_config.type != "vlog":
        rich_console.print(f"[bold red]Channel is not type='vlog': {channel}[/bold red]")
        raise typer.Exit(1)

    input_path = Path(ch_config.input_folder)
    if not input_path.exists():
        rich_console.print(f"[bold red]Input folder not found: {input_path}[/bold red]")
        raise typer.Exit(1)

    subfolders = sorted([d for d in input_path.iterdir() if d.is_dir()])
    if not subfolders:
        rich_console.print(f"[yellow]No vlog subfolders found in {input_path}[/yellow]")
        raise typer.Exit(0)

    ext_list = [f".{e.strip()}" for e in extensions.split(",")]
    rows = [
        _classify_vlog_outcome(folder=s, output_folder=ch_config.output_folder, extensions=ext_list)
        for s in subfolders
    ]

    success_count = sum(1 for r in rows if r["outcome"] == "SUCCESS")
    partial_count = sum(1 for r in rows if str(r["outcome"]).startswith("PARTIAL"))
    fail_count = len(rows) - success_count - partial_count

    table = Table(title=f"Vlog Audit: {channel}")
    table.add_column("Outcome", style="bold")
    table.add_column("Folder")
    table.add_column("Input")
    table.add_column("Shorts")
    table.add_column("Longform")
    for row in rows:
        table.add_row(
            str(row["outcome"]),
            str(row["folder"]),
            str(row["input_videos"]),
            str(row["shorts"]),
            str(row["longform"]),
        )

    report_path = _write_vlog_summary_report(channel=channel, rows=rows)

    rich_console.print(table)
    rich_console.print(
        f"\n[bold cyan]Summary:[/bold cyan] Success={success_count}, Partial={partial_count}, Failed={fail_count}"
    )
    rich_console.print(f"[bold cyan]Report:[/bold cyan] {report_path}")

    rerun_rows = [r for r in rows if r["outcome"] != "SUCCESS"]
    if rerun_rows:
        rich_console.print("\n[bold yellow]Rerun commands:[/bold yellow]")
        for row in rerun_rows:
            cmd = str(row["rerun"]).replace("{channel}", channel)
            rich_console.print(f"  {cmd}")


@app.command(name="batch-all")
def batch_all(
    max_clips: Optional[int] = typer.Option(None, "--max-clips", "-n", help="Max clips per video."),
    fast: bool = typer.Option(False, "--fast", "-f", help="Fast mode: use tiny model, skip word timestamps."),
    extensions: str = typer.Option("mp4,mov,avi,mkv", "--ext", help="Video extensions to process."),
) -> None:
    """
    Batch process ALL channels with smart routing:
    - type='vlog': Process mixed-media subfolders (long-form first, then shorts)
    - type='gopro': Process individual videos, auto-generate long-form per subfolder
    - type='tutorial'|other: Process individual videos (shorts only)
    """
    _init()
    config = get_config()

    if not config.channels:
        rich_console.print("[yellow]No channels configured in channels.yaml[/yellow]")
        raise typer.Exit(0)

    rich_console.print(f"\n[bold cyan]Batch All — Smart processing {len(config.channels)} channels[/bold cyan]")
    rich_console.print("=" * 60)

    _start_status_reporter()

    vlog_success = 0
    vlog_fail = 0
    shorts_success = 0
    shorts_fail = 0

    for ch_id, ch_config in config.channels.items():
        if not ch_config.input_folder:
            rich_console.print(f"\n[dim]Channel: {ch_id} — no input folder configured, skipping[/dim]")
            continue

        input_path = Path(ch_config.input_folder)
        if not input_path.exists():
            rich_console.print(f"\n[dim]Channel: {ch_id} — input folder not found, skipping[/dim]")
            continue

        # ==================== VLOG WORKFLOW ====================
        if ch_config.type == "vlog":
            # Discover all subfolders as mixed-media vlog folders
            subfolders = sorted([d for d in input_path.iterdir() if d.is_dir()])
            if not subfolders:
                rich_console.print(f"\n[dim]Channel: {ch_id} (vlog) — no subfolders found, skipping[/dim]")
                continue

            rich_console.print(f"\n[bold magenta]{'─' * 60}[/bold magenta]")
            rich_console.print(f"[bold magenta]Channel: {ch_config.name} ({ch_id}) [TYPE: VLOG][/bold magenta]")
            rich_console.print(f"  Input:     {ch_config.input_folder}/")
            rich_console.print(f"  Subfolders: {len(subfolders)}")
            rich_console.print(f"[bold magenta]{'─' * 60}[/bold magenta]")

            _get_status_tracker().begin_channel(ch_config.name, len(subfolders), unit_label="Folders")

            for idx, subfolder in enumerate(subfolders, 1):
                rich_console.print(f"\n  [bold]({idx}/{len(subfolders)})[/bold] {subfolder.name}")
                try:
                    _run_vlog_workflow(
                        vlog_folder=subfolder,
                        channel=ch_id,
                        max_clips=max_clips,
                        fast=fast,
                        no_upload=True,
                    )
                    vlog_success += 1
                except SystemExit:
                    pass
                except Exception as e:
                    rich_console.print(f"    [red]Error: {e}[/red]")
                    logger.error("batch_all_vlog_failed", channel=ch_id, folder=str(subfolder), error=str(e))
                    vlog_fail += 1
                    _get_status_tracker().unit_done()
                    continue

                _row = _classify_vlog_outcome(
                    folder=subfolder,
                    output_folder=ch_config.output_folder,
                    extensions=[f".{e.strip()}" for e in extensions.split(",")],
                )
                _get_status_tracker().unit_done(
                    long_added=1 if str(_row["longform"]) == "ok" else 0,
                    shorts_added=int(_row["shorts"]) if str(_row["shorts"]).isdigit() else 0,
                )

        # ==================== REGULAR WORKFLOW (gopro | tutorial | other) ====================
        else:
            ext_list = [f".{e.strip()}" for e in extensions.split(",")]
            videos = discover_channel_videos(ch_config.input_folder, ext_list)

            if not videos:
                rich_console.print(f"\n[dim]Channel: {ch_id} ({ch_config.type}) — no videos found, skipping[/dim]")
                continue

            rich_console.print(f"\n[bold magenta]{'─' * 60}[/bold magenta]")
            rich_console.print(f"[bold magenta]Channel: {ch_config.name} ({ch_id}) [TYPE: {ch_config.type.upper()}][/bold magenta]")
            rich_console.print(f"  Input:  {ch_config.input_folder}/")
            rich_console.print(f"  Videos: {len(videos)}")
            rich_console.print(f"[bold magenta]{'─' * 60}[/bold magenta]")

            _get_status_tracker().begin_channel(ch_config.name, len(videos), unit_label="Videos")

            for idx, video in enumerate(videos, 1):
                rich_console.print(f"\n  [bold]({idx}/{len(videos)})[/bold] {video.name}")
                try:
                    rendered = process(
                        video_path=video,
                        channel=ch_id,
                        max_clips=max_clips,
                        fast=fast,
                        no_captions=False,
                        no_upload=True,
                    )
                    if rendered:
                        shorts_success += 1
                except SystemExit:
                    pass
                except Exception as e:
                    rich_console.print(f"    [red]Error: {e}[/red]")
                    logger.error("batch_all_shorts_failed", channel=ch_id, video=str(video), error=str(e))
                    shorts_fail += 1
                    _get_status_tracker().unit_done()
                    continue

                _get_status_tracker().unit_done(
                    shorts_added=len(rendered) if isinstance(rendered, (list, tuple)) else (1 if rendered else 0)
                )

    # ==================== SUMMARY ====================
    rich_console.print(f"\n[bold green]{'=' * 60}[/bold green]")
    rich_console.print(f"[bold green]All channels done![/bold green]")
    if vlog_success + vlog_fail > 0:
        rich_console.print(f"  Vlogs  — Processed: {vlog_success} | Failed: {vlog_fail}")
    if shorts_success + shorts_fail > 0:
        rich_console.print(f"  Shorts — Processed: {shorts_success} | Failed: {shorts_fail}")

    # Auto-generate long-form videos for gopro channels
    longform_channels = [
        (ch_id, ch) for ch_id, ch in config.channels.items()
        if ch.type == "gopro" and ch.input_folder
    ]
    if longform_channels:
        rich_console.print(f"\n[bold cyan]{'─' * 60}[/bold cyan]")
        rich_console.print(f"[bold cyan]Generating long-form videos for {len(longform_channels)} gopro channel(s)...[/bold cyan]")
        for ch_id, _ in longform_channels:
            try:
                longform(channel=ch_id, subfolder=None, no_overlay=False)
            except SystemExit:
                pass
            except Exception as e:
                rich_console.print(f"  [red]Long-form error ({ch_id}): {e}[/red]")

    _stop_status_reporter()


@app.command()
def watch(
    channel: Optional[str] = typer.Option(None, "--channel", "-c", help="Channel name."),
    directory: Optional[Path] = typer.Option(None, "--dir", "-d", help="Directory to watch."),
    fast: bool = typer.Option(False, "--fast", "-f", help="Fast mode."),
) -> None:
    """Watch a directory for new videos and process them automatically."""
    _init()
    config = get_config()

    from watchdog.events import FileSystemEventHandler
    from watchdog.observers import Observer

    # Determine watch directory from channel or explicit path
    if channel:
        ch_config = config.channels.get(channel)
        if ch_config and ch_config.input_folder:
            watch_dir = Path(ch_config.input_folder)
        else:
            watch_dir = Path(config.input.base_dir)
    else:
        watch_dir = directory or Path(config.input.base_dir)

    if not watch_dir.exists():
        watch_dir.mkdir(parents=True, exist_ok=True)

    rich_console.print(f"[bold cyan]Watching:[/bold cyan] {watch_dir}")
    if channel:
        rich_console.print(f"[bold cyan]Channel:[/bold cyan] {channel}")
    rich_console.print("Press Ctrl+C to stop.\n")

    class VideoHandler(FileSystemEventHandler):
        def on_created(self, event):
            if event.is_directory:
                return
            path = Path(event.src_path)
            if path.suffix.lower() in (".mp4", ".mov", ".avi", ".mkv"):
                rich_console.print(f"[bold green]New video detected:[/bold green] {path.name}")
                try:
                    process(
                        video_path=path,
                        channel=channel,
                        max_clips=None,
                        fast=fast,
                        no_captions=False,
                        no_upload=False,
                    )
                except Exception as e:
                    rich_console.print(f"[red]Processing failed: {e}[/red]")

    observer = Observer()
    observer.schedule(VideoHandler(), str(watch_dir), recursive=config.watcher.recursive)
    observer.start()

    try:
        import time
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
        rich_console.print("\n[bold]Watcher stopped.[/bold]")

    observer.join()


@app.command()
def upload(
    video_path: Path = typer.Argument(..., help="Path to the video to upload."),
    channel: str = typer.Option(..., "--channel", "-c", help="Channel name."),
    title: Optional[str] = typer.Option(None, "--title", "-t", help="Video title."),
    description: Optional[str] = typer.Option("", "--description", "-d", help="Video description."),
    privacy: str = typer.Option("private", "--privacy", "-p", help="Privacy status."),
) -> None:
    """Upload a single video to YouTube."""
    _init()

    if not video_path.exists():
        rich_console.print(f"[bold red]Video not found: {video_path}[/bold red]")
        raise typer.Exit(1)

    rich_console.print(f"[bold cyan]Uploading:[/bold cyan] {video_path.name}")

    uploader = YouTubeUploader(channel)
    uploader.authenticate()

    result = uploader.upload(
        video_path=video_path,
        title=title or video_path.stem,
        description=description or "",
        privacy_status=privacy,
    )

    if result.success:
        rich_console.print(f"[bold green]Uploaded![/bold green] {result.url}")
    else:
        rich_console.print(f"[bold red]Upload failed:[/bold red] {result.error}")
        raise typer.Exit(1)


@app.command()
def schedule(
    directory: Path = typer.Argument(..., help="Directory with clips to schedule."),
    channel: str = typer.Option(..., "--channel", "-c", help="Channel name."),
    interval: int = typer.Option(24, "--interval", "-i", help="Hours between uploads."),
    title_prefix: Optional[str] = typer.Option(None, "--prefix", help="Title prefix."),
) -> None:
    """Schedule uploads for all clips in a directory."""
    _init()

    if not directory.exists():
        rich_console.print(f"[bold red]Directory not found: {directory}[/bold red]")
        raise typer.Exit(1)

    videos = sorted(directory.glob("*.mp4"))
    if not videos:
        rich_console.print("[yellow]No MP4 files found.[/yellow]")
        raise typer.Exit(0)

    scheduler = Scheduler()
    scheduled = scheduler.schedule_uploads(
        video_paths=videos,
        channel_name=channel,
        title_prefix=title_prefix or directory.name,
        interval_hours=interval,
    )

    table = Table(title="Scheduled Uploads")
    table.add_column("File", style="cyan")
    table.add_column("Publish At", style="green")
    table.add_column("Status", style="yellow")

    for s in scheduled:
        table.add_row(
            s.video_path.name,
            s.publish_at.strftime("%Y-%m-%d %H:%M UTC"),
            s.status,
        )

    rich_console.print(table)


@app.command()
def info(
    video_path: Path = typer.Argument(..., help="Path to the video file."),
) -> None:
    """Display detailed information about a video file."""
    _init()

    if not video_path.exists():
        rich_console.print(f"[bold red]Video not found: {video_path}[/bold red]")
        raise typer.Exit(1)

    video_info = detect_video(video_path)

    table = Table(title=f"Video Info: {video_path.name}")
    table.add_column("Property", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Path", str(video_info.path))
    table.add_row("Resolution", f"{video_info.width}x{video_info.height}")
    table.add_row("FPS", f"{video_info.fps:.2f}")
    table.add_row("Duration", f"{video_info.duration:.1f}s ({video_info.duration / 60:.1f} min)")
    table.add_row("Aspect Ratio", video_info.aspect_ratio.value)
    table.add_row("Category", video_info.category.value)
    table.add_row("Video Codec", video_info.codec)
    table.add_row("Audio Codec", video_info.audio_codec)
    table.add_row("Bitrate", f"{video_info.bitrate / 1000:.0f} kbps")
    table.add_row("File Size", f"{video_info.file_size / 1024 / 1024:.1f} MB")

    rich_console.print(table)


@app.command()
def execute_schedule() -> None:
    """Execute all pending scheduled uploads."""
    _init()

    scheduler = Scheduler()
    pending = scheduler.get_pending_count()

    if pending == 0:
        rich_console.print("[yellow]No pending uploads.[/yellow]")
        raise typer.Exit(0)

    rich_console.print(f"[bold]Executing {pending} pending uploads...[/bold]")
    results = scheduler.execute_pending()

    successful = sum(1 for r in results if r.success)
    rich_console.print(f"\n[bold green]Done![/bold green] {successful}/{len(results)} uploaded successfully.")


@app.command(name="retry-failed")
def retry_failed(
    channel: Optional[str] = typer.Option(None, "--channel", "-c", help="Retry failed uploads for one channel only."),
    run_now: bool = typer.Option(False, "--run-now", help="Immediately execute the requeued uploads."),
) -> None:
    """Requeue failed uploads and optionally execute them now."""
    _init()

    scheduler = Scheduler()
    requeued, missing = scheduler.requeue_failed(channel_name=channel)

    if requeued == 0:
        scope = f" for channel '{channel}'" if channel else ""
        rich_console.print(f"[yellow]No failed uploads to requeue{scope}.[/yellow]")
        if missing:
            rich_console.print(f"[yellow]Skipped {missing} failed upload(s) with missing source files.[/yellow]")
        if not run_now:
            raise typer.Exit(0)

    if requeued:
        rich_console.print(f"[bold green]Requeued {requeued} failed upload(s).[/bold green]")
    if missing:
        rich_console.print(f"[yellow]Skipped {missing} failed upload(s) with missing source files.[/yellow]")

    if not run_now:
        pending = scheduler.get_pending_count(channel_name=channel)
        rich_console.print(f"[bold]Pending now:[/bold] {pending}")
        rich_console.print("Run [bold]python3 -m app.main execute-schedule[/bold] to upload them.")
        return

    pending = scheduler.get_pending_count(channel_name=channel)
    if pending == 0:
        rich_console.print("[yellow]No pending uploads after requeue.[/yellow]")
        raise typer.Exit(0)

    rich_console.print(f"[bold]Executing {pending} pending upload(s)...[/bold]")
    results = scheduler.execute_pending(channel_name=channel)
    successful = sum(1 for r in results if r.success)
    rich_console.print(f"\n[bold green]Done![/bold green] {successful}/{len(results)} uploaded successfully.")


@app.command(name="reset-schedule")
def reset_schedule(
    all: bool = typer.Option(
        False,
        "--all",
        help="Also clear upload history (temp/upload_history.json).",
    ),
) -> None:
    """Clear all scheduled uploads (and optionally upload history)."""
    _init()

    scheduler = Scheduler()
    removed = len(scheduler.schedule.uploads)
    scheduler.schedule.uploads = []
    scheduler._save_schedule()

    rich_console.print(
        f"[bold green]Schedule reset complete.[/bold green] Removed {removed} scheduled upload(s)."
    )

    if all:
        channels = scheduler.upload_history.get("channels", {})
        history_count = 0
        for channel_data in channels.values():
            history_count += len(channel_data.get("uploads", []))

        scheduler.upload_history = {"channels": {}}
        scheduler._save_upload_history()
        rich_console.print(
            f"[bold green]Upload history cleared.[/bold green] Removed {history_count} history record(s)."
        )


@app.command(name="channels")
def list_channels() -> None:
    """List all configured channels and their video counts."""
    _init()
    config = get_config()

    if not config.channels:
        rich_console.print("[yellow]No channels configured.[/yellow]")
        raise typer.Exit(0)

    table = Table(title="Configured Channels")
    table.add_column("#", style="dim")
    table.add_column("Channel ID", style="cyan")
    table.add_column("Name", style="bold")
    table.add_column("Type", style="yellow")
    table.add_column("Input Folder", style="green")
    table.add_column("Videos", style="magenta", justify="right")
    table.add_column("Socials", style="dim")

    for idx, (ch_id, ch) in enumerate(config.channels.items(), 1):
        videos = discover_channel_videos(ch.input_folder) if ch.input_folder else []
        socials_status = "✓" if ch.socials_file and Path(ch.socials_file).exists() else "✗"
        table.add_row(
            str(idx),
            ch_id,
            ch.name,
            ch.type,
            ch.input_folder,
            str(len(videos)),
            socials_status,
        )

    rich_console.print(table)
    rich_console.print(
        "\n[dim]Usage: python -m app.main batch --channel <channel_id> --fast --max-clips 5[/dim]"
    )


@app.command()
def longform(
    channel: str = typer.Option("krgd_vlogs", "--channel", "-c", help="Channel name (must be gopro type)."),
    subfolder: Optional[str] = typer.Option(None, "--subfolder", "-s", help="Process only a specific subfolder."),
    no_overlay: bool = typer.Option(False, "--no-overlay", help="Skip social watermark overlay."),
) -> None:
    """
    Generate long-form vlog videos by merging all clips in each subfolder.

    For each subfolder in the channel's input directory, all videos are merged
    into one continuous 16:9 landscape video in chronological order with a
    social branding watermark in the top-left corner.
    """
    _init()
    config = get_config()
    import time as _time

    ch_config = config.channels.get(channel)
    if not ch_config:
        rich_console.print(f"[bold red]Channel not found: {channel}[/bold red]")
        rich_console.print(f"  Available: {', '.join(config.channels.keys())}")
        raise typer.Exit(1)

    if not ch_config.input_folder:
        rich_console.print(f"[bold red]Channel {channel} has no input_folder configured[/bold red]")
        raise typer.Exit(1)

    # Discover subfolders
    subfolders = discover_subfolders(ch_config.input_folder)
    if subfolder:
        if subfolder not in subfolders:
            rich_console.print(f"[bold red]Subfolder not found: {subfolder}[/bold red]")
            rich_console.print(f"  Available: {', '.join(subfolders.keys())}")
            raise typer.Exit(1)
        subfolders = {subfolder: subfolders[subfolder]}

    if not subfolders:
        rich_console.print(f"[yellow]No subfolders with videos found in {ch_config.input_folder}/[/yellow]")
        raise typer.Exit(0)

    # Overlay setup
    overlay_path: Path | None = None
    if not no_overlay and ch_config.socials_file:
        overlay_path = Path(ch_config.socials_file)
        if not overlay_path.exists():
            rich_console.print(f"[yellow]Warning: Socials file not found: {overlay_path}[/yellow]")
            overlay_path = None

    # Output directory
    output_base = Path(ch_config.output_folder) / "longform"
    output_base.mkdir(parents=True, exist_ok=True)

    rich_console.print(f"\n[bold cyan]Long-form Video Generation[/bold cyan]")
    rich_console.print(f"  Channel:    {ch_config.name} ({channel})")
    rich_console.print(f"  Input:      {ch_config.input_folder}/")
    rich_console.print(f"  Output:     {output_base}/")
    rich_console.print(f"  Subfolders: {len(subfolders)}")
    rich_console.print(f"  Overlay:    {'Yes' if overlay_path else 'No'}")
    rich_console.print("=" * 60)

    # Process each subfolder
    total_start = _time.time()
    results: list[tuple[str, LongformResult]] = []
    total_input_videos = 0
    total_skipped: list[str] = []
    duplicates: list[str] = []
    shorts_created = 0

    for folder_name, videos in subfolders.items():
        rich_console.print(f"\n[bold magenta]Subfolder: {folder_name}[/bold magenta]")
        rich_console.print(f"  Videos: {len(videos)}")

        # Check for duplicates (same file size + name pattern)
        seen_sizes: dict[int, str] = {}
        for v in videos:
            sz = v.stat().st_size
            if sz in seen_sizes and sz > 1024 * 1024:  # >1MB with same size
                duplicates.append(f"{v.name} ≈ {seen_sizes[sz]}")
            seen_sizes[sz] = v.name

        total_input_videos += len(videos)
        output_file = output_base / f"{folder_name}_full.mp4"

        rich_console.print(f"  Output: {output_file.name}")
        rich_console.print(f"  Sorting chronologically...")

        sorted_vids = sort_gopro_chronological(videos)
        for idx, v in enumerate(sorted_vids, 1):
            rich_console.print(f"    {idx:2d}. {v.name}")

        rich_console.print(f"  Rendering long-form video...")
        result = generate_longform(
            videos=videos,
            output_path=output_file,
            overlay_path=overlay_path,
        )
        results.append((folder_name, result))

        if result.success:
            rich_console.print(
                f"  [green]✓ Done![/green] "
                f"{result.output_duration / 60:.1f} min, "
                f"{result.file_size / 1024 / 1024:.0f} MB, "
                f"took {result.processing_time:.0f}s"
            )
        else:
            rich_console.print(f"  [red]✗ Failed![/red]")
            for err in result.errors:
                rich_console.print(f"    {err}")

        total_skipped.extend(result.skipped)

    total_time = _time.time() - total_start

    # Count existing shorts in output folder
    shorts_dir = Path(ch_config.output_folder)
    if shorts_dir.exists():
        shorts_created = len(list(shorts_dir.glob("*_part*.mp4")))

    # ─── DETAILED REPORT ─────────────────────────────────────────
    _print_longform_report(
        channel_name=ch_config.name,
        channel_id=channel,
        total_input_videos=total_input_videos,
        results=results,
        total_skipped=total_skipped,
        duplicates=duplicates,
        shorts_created=shorts_created,
        total_time=total_time,
        output_base=output_base,
    )


@app.command(name="camera-longform")
def camera_longform(
    video_path: Path = typer.Argument(..., help="Input camera-recording video file."),
    channel: Optional[str] = typer.Option(None, "--channel", "-c", help="Optional channel for output folder routing."),
    output_path: Optional[Path] = typer.Option(None, "--output", "-o", help="Optional explicit output video path."),
    silence_threshold_db: float = typer.Option(-40.0, "--silence-threshold-db", help="Silence detection threshold (dB)."),
    silence_min_seconds: float = typer.Option(0.003, "--silence-min-seconds", help="Minimum silence duration to chop."),
    words_per_line: int = typer.Option(4, "--words-per-line", help="Subtitle words shown at once (4-5 recommended)."),
) -> None:
    """Long-form camera recording flow with smooth zoom, silence chopping, and burned subtitles."""
    _init()
    config = get_config()

    if not video_path.exists():
        rich_console.print(f"[bold red]Video not found: {video_path}[/bold red]")
        raise typer.Exit(1)

    ch_config = config.channels.get(channel) if channel else None
    overlay_path: Path | None = None
    if ch_config:
        socials = ch_config.socials_file or ch_config.social_footer
        if socials:
            candidate = Path(socials)
            if candidate.exists():
                overlay_path = candidate
            else:
                rich_console.print(f"[yellow]Warning: socials file not found: {candidate}[/yellow]")

    if output_path is None:
        if ch_config and ch_config.output_folder:
            out_dir = Path(ch_config.output_folder) / "longform_camera"
        else:
            out_dir = Path(config.output.base_dir) / "camera_longform"
        out_dir.mkdir(parents=True, exist_ok=True)
        output_path = out_dir / f"{sanitize_filename(video_path.stem)}_camera_longform.mp4"
    else:
        output_path.parent.mkdir(parents=True, exist_ok=True)

    rich_console.print("\n[bold cyan]Camera Long-form Rendering[/bold cyan]")
    rich_console.print(f"  Input:  {video_path}")
    rich_console.print(f"  Output: {output_path}")
    rich_console.print("  Profile: 1080x1920 @ 30fps, smooth zoom loop, burned EN captions")
    rich_console.print("=" * 60)

    result = generate_camera_recording_longform(
        input_video=video_path,
        output_path=output_path,
        silence_threshold_db=silence_threshold_db,
        silence_min_duration=silence_min_seconds,
        words_per_line=words_per_line,
        overlay_path=overlay_path,
    )

    if not result.success:
        rich_console.print("[bold red]Camera long-form render failed.[/bold red]")
        for err in result.errors:
            rich_console.print(f"  - {err}")
        raise typer.Exit(1)

    rich_console.print("[bold green]Camera long-form render complete.[/bold green]")
    rich_console.print(f"  Duration: {result.output_duration:.1f}s")
    rich_console.print(f"  Size: {result.file_size / 1024 / 1024:.1f} MB")
    if result.errors:
        rich_console.print("  [yellow]Warnings:[/yellow]")
        for err in result.errors:
            rich_console.print(f"    - {err}")


@app.command(name="cooking-longform")
def cooking_longform(
    input_path: Path = typer.Argument(..., help="Input cooking video file or folder containing multiple clips."),
    channel: Optional[str] = typer.Option(None, "--channel", "-c", help="Optional channel for output folder routing."),
    output_path: Optional[Path] = typer.Option(None, "--output", "-o", help="Optional explicit output video path."),
    silence_threshold_db: float = typer.Option(-40.0, "--silence-threshold-db", help="Silence detection threshold (dB)."),
    silence_min_seconds: float = typer.Option(0.003, "--silence-min-seconds", help="Minimum silence duration to chop."),
    no_speech_gap_seconds: float = typer.Option(2.0, "--no-speech-gap-seconds", help="Chop no-English-speech gaps at or above this duration."),
    max_target_minutes: float = typer.Option(15.0, "--max-target-minutes", help="Soft cap target duration by trimming extra dead space."),
) -> None:
    """Cooking long-form flow with chronological merge, silence trimming, smooth zoom, and crisp audio."""
    _init()
    config = get_config()

    if not input_path.exists():
        rich_console.print(f"[bold red]Input path not found: {input_path}[/bold red]")
        raise typer.Exit(1)

    if input_path.is_dir():
        videos = sorted(
            f for f in input_path.rglob("*")
            if f.is_file() and f.suffix.lower() in {".mp4", ".mov", ".mkv", ".avi", ".m4v"}
        )
    else:
        videos = [input_path]

    if not videos:
        rich_console.print("[bold red]No video files found in the input path.[/bold red]")
        raise typer.Exit(1)

    ch_config = config.channels.get(channel) if channel else None
    overlay_path: Path | None = None
    if ch_config:
        socials = ch_config.socials_file or ch_config.social_footer
        if socials:
            candidate = Path(socials)
            if candidate.exists():
                overlay_path = candidate
            else:
                rich_console.print(f"[yellow]Warning: socials file not found: {candidate}[/yellow]")

    if output_path is None:
        if ch_config and ch_config.output_folder:
            out_dir = Path(ch_config.output_folder) / "longform_cooking"
        else:
            out_dir = Path(config.output.base_dir) / "cooking_longform"
        out_dir.mkdir(parents=True, exist_ok=True)
        base_name = sanitize_filename(input_path.stem if input_path.is_file() else input_path.name)
        output_path = out_dir / f"{base_name}_cooking_longform.mp4"
    else:
        output_path.parent.mkdir(parents=True, exist_ok=True)

    rich_console.print("\n[bold cyan]Cooking Long-form Rendering[/bold cyan]")
    rich_console.print(f"  Inputs: {len(videos)} clip(s)")
    rich_console.print(f"  Output: {output_path}")
    rich_console.print("  Profile: 1080x1920 @ 30fps, smooth zoom loop, silence + no-speech trimming")
    rich_console.print("=" * 60)

    result = generate_cooking_recording_longform(
        input_videos=videos,
        output_path=output_path,
        silence_threshold_db=silence_threshold_db,
        silence_min_duration=silence_min_seconds,
        no_speech_gap_seconds=no_speech_gap_seconds,
        max_target_minutes=max_target_minutes,
        overlay_path=overlay_path,
    )

    if not result.success:
        rich_console.print("[bold red]Cooking long-form render failed.[/bold red]")
        for err in result.errors:
            rich_console.print(f"  - {err}")
        raise typer.Exit(1)

    rich_console.print("[bold green]Cooking long-form render complete.[/bold green]")
    rich_console.print(f"  Duration: {result.output_duration:.1f}s")
    rich_console.print(f"  Size: {result.file_size / 1024 / 1024:.1f} MB")
    if result.errors:
        rich_console.print("  [yellow]Warnings:[/yellow]")
        for err in result.errors:
            rich_console.print(f"    - {err}")


@app.command(name="cooking-shortform")
def cooking_shortform(
    input_path: Path = typer.Argument(..., help="Input cooking video file or folder containing multiple clips."),
    channel: Optional[str] = typer.Option(None, "--channel", "-c", help="Optional channel for output folder routing."),
    output_path: Optional[Path] = typer.Option(None, "--output", "-o", help="Optional explicit output video path."),
    silence_threshold_db: float = typer.Option(-40.0, "--silence-threshold-db", help="Silence detection threshold (dB)."),
    silence_min_seconds: float = typer.Option(0.003, "--silence-min-seconds", help="Minimum silence duration to chop."),
    no_speech_gap_seconds: float = typer.Option(2.0, "--no-speech-gap-seconds", help="Chop no-English-speech gaps at or above this duration."),
    min_target_seconds: float = typer.Option(90.0, "--min-target-seconds", help="Preferred minimum output length in seconds."),
    max_target_seconds: float = typer.Option(120.0, "--max-target-seconds", help="Maximum output length in seconds."),
) -> None:
    """Cooking short-form flow with chronological merge, strong trimming, smooth zoom, and crisp audio."""
    _init()
    config = get_config()

    if not input_path.exists():
        rich_console.print(f"[bold red]Input path not found: {input_path}[/bold red]")
        raise typer.Exit(1)

    if input_path.is_dir():
        videos = sorted(
            f for f in input_path.rglob("*")
            if f.is_file() and f.suffix.lower() in {".mp4", ".mov", ".mkv", ".avi", ".m4v"}
        )
    else:
        videos = [input_path]

    if not videos:
        rich_console.print("[bold red]No video files found in the input path.[/bold red]")
        raise typer.Exit(1)

    ch_config = config.channels.get(channel) if channel else None
    overlay_path: Path | None = None
    if ch_config:
        socials = ch_config.socials_file or ch_config.social_footer
        if socials:
            candidate = Path(socials)
            if candidate.exists():
                overlay_path = candidate
            else:
                rich_console.print(f"[yellow]Warning: socials file not found: {candidate}[/yellow]")

    if output_path is None:
        if ch_config and ch_config.output_folder:
            out_dir = Path(ch_config.output_folder) / "shortform_cooking"
        else:
            out_dir = Path(config.output.base_dir) / "cooking_shortform"
        out_dir.mkdir(parents=True, exist_ok=True)
        base_name = sanitize_filename(input_path.stem if input_path.is_file() else input_path.name)
        output_path = out_dir / f"{base_name}_cooking_shortform.mp4"
    else:
        output_path.parent.mkdir(parents=True, exist_ok=True)

    rich_console.print("\n[bold cyan]Cooking Short-form Rendering[/bold cyan]")
    rich_console.print(f"  Inputs: {len(videos)} clip(s)")
    rich_console.print(f"  Output: {output_path}")
    rich_console.print("  Profile: 1920x1080 @ 30fps, smooth zoom loop, silence + no-speech trimming")
    rich_console.print(f"  Target duration: {min_target_seconds:.0f}-{max_target_seconds:.0f}s")
    rich_console.print("=" * 60)

    result = generate_cooking_shortform(
        input_videos=videos,
        output_path=output_path,
        silence_threshold_db=silence_threshold_db,
        silence_min_duration=silence_min_seconds,
        no_speech_gap_seconds=no_speech_gap_seconds,
        min_target_seconds=min_target_seconds,
        max_target_seconds=max_target_seconds,
        overlay_path=overlay_path,
    )

    if not result.success:
        rich_console.print("[bold red]Cooking short-form render failed.[/bold red]")
        for err in result.errors:
            rich_console.print(f"  - {err}")
        raise typer.Exit(1)

    rich_console.print("[bold green]Cooking short-form render complete.[/bold green]")
    rich_console.print(f"  Duration: {result.output_duration:.1f}s")
    rich_console.print(f"  Size: {result.file_size / 1024 / 1024:.1f} MB")
    if result.errors:
        rich_console.print("  [yellow]Warnings:[/yellow]")
        for err in result.errors:
            rich_console.print(f"    - {err}")


def _print_longform_report(
    channel_name: str,
    channel_id: str,
    total_input_videos: int,
    results: list[tuple[str, LongformResult]],
    total_skipped: list[str],
    duplicates: list[str],
    shorts_created: int,
    total_time: float,
    output_base: Path,
) -> None:
    """Print detailed processing report to terminal."""
    successful = [r for _, r in results if r.success]
    failed = [r for _, r in results if not r.success]

    total_input_dur = sum(r.input_duration for _, r in results)
    total_output_dur = sum(r.output_duration for _, r in results if r.success)
    total_size = sum(r.file_size for _, r in results if r.success)

    rich_console.print("\n")
    rich_console.print("[bold cyan]" + "═" * 60 + "[/bold cyan]")
    rich_console.print("[bold cyan]           PROCESSING REPORT[/bold cyan]")
    rich_console.print("[bold cyan]" + "═" * 60 + "[/bold cyan]")

    # Channel info
    rich_console.print(f"\n  [bold]Channel:[/bold]               {channel_name} ({channel_id})")

    # Input stats
    rich_console.print(f"\n  [bold]── Input ──[/bold]")
    rich_console.print(f"  Videos detected:         {total_input_videos}")
    rich_console.print(f"  Videos processed:        {sum(r.input_count for _, r in results)}")
    rich_console.print(f"  Skipped/failed files:    {len(total_skipped)}")
    rich_console.print(f"  Duplicates detected:     {len(duplicates)}")
    rich_console.print(f"  Total input duration:    {total_input_dur / 60:.1f} min ({total_input_dur / 3600:.2f} hrs)")

    # Output stats
    rich_console.print(f"\n  [bold]── Output ──[/bold]")
    rich_console.print(f"  Short-form videos:       {shorts_created}")
    rich_console.print(f"  Long-form videos:        {len(successful)} created, {len(failed)} failed")
    rich_console.print(f"  Total output duration:   {total_output_dur / 60:.1f} min ({total_output_dur / 3600:.2f} hrs)")
    rich_console.print(f"  Total output size:       {total_size / 1024 / 1024:.0f} MB ({total_size / 1024 / 1024 / 1024:.2f} GB)")

    # Processing stats
    rich_console.print(f"\n  [bold]── Performance ──[/bold]")
    rich_console.print(f"  Total processing time:   {total_time:.0f}s ({total_time / 60:.1f} min)")
    if total_input_dur > 0:
        speed = total_input_dur / total_time
        rich_console.print(f"  Processing speed:        {speed:.1f}x realtime")

    # Output files
    rich_console.print(f"\n  [bold]── Output Files ──[/bold]")
    for folder_name, result in results:
        status = "[green]✓[/green]" if result.success else "[red]✗[/red]"
        rich_console.print(f"  {status} {result.output_path}")
        if result.success:
            rich_console.print(f"      Duration: {result.output_duration / 60:.1f} min | Size: {result.file_size / 1024 / 1024:.0f} MB")

    # Warnings
    if total_skipped or duplicates:
        rich_console.print(f"\n  [bold]── Warnings ──[/bold]")
        for s in total_skipped:
            rich_console.print(f"  [yellow]⚠ Skipped: {s}[/yellow]")
        for d in duplicates:
            rich_console.print(f"  [yellow]⚠ Possible duplicate: {d}[/yellow]")

    # Errors
    all_errors = []
    for _, r in results:
        all_errors.extend(r.errors)
    if all_errors:
        rich_console.print(f"\n  [bold]── Errors ──[/bold]")
        for e in all_errors:
            rich_console.print(f"  [red]✗ {e}[/red]")

    rich_console.print("\n[bold cyan]" + "═" * 60 + "[/bold cyan]")


if __name__ == "__main__":
    app()
