"""
BGM Overlay Tool — add background music to pre-edited short clips.

Usage (called from main.py run-flow):
    python -m app.main run-flow --flow krgd_vlogs_add_bgm

Logic:
- Videos in input/insta/ → music from assets/bgmusic/insta/
- Videos in input/YT/    → music from assets/bgmusic/yt/
- Music is consumed sequentially across clips:
    clip 1 → song_A[0:30], clip 2 → song_A[30:60], clip 3 → song_A[60:90] …
    once a song is exhausted, move to song_B, and so on.
    After the last song, cycle back to song_A[0:30].
- One FFmpeg pass per clip (no re-encode of video stream, AAC audio remixed).
- Output files are written to output_folder; existing files are skipped (safe resume).
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from dataclasses import dataclass, field
from typing import Iterator

from app.utils.logging import get_logger
from app.utils.files import get_video_duration

logger = get_logger(__name__)

AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm"}


# ---------------------------------------------------------------------------
# Music scheduler
# ---------------------------------------------------------------------------

@dataclass
class MusicScheduler:
    """Tracks which song + offset we are at globally across all clips.

    Each call to next_segment() returns (track_path, start_offset_seconds)
    and advances the internal cursor by clip_duration seconds.
    """
    tracks: list[Path]
    _cursor_track: int = field(default=0, init=False)
    _cursor_offset: float = field(default=0.0, init=False)

    def next_segment(self, clip_duration: float) -> tuple[Path, float]:
        """Return (track, start_offset) for the next clip and advance cursor."""
        if not self.tracks:
            raise ValueError("No music tracks available")

        track = self.tracks[self._cursor_track % len(self.tracks)]
        offset = self._cursor_offset

        # Advance cursor
        track_duration = _get_audio_duration(track)
        remaining = track_duration - self._cursor_offset

        if remaining >= clip_duration:
            # Still plenty left in this track
            self._cursor_offset += clip_duration
        else:
            # Move to next track, start from 0
            self._cursor_track = (self._cursor_track + 1) % len(self.tracks)
            self._cursor_offset = 0.0

        return track, offset


def _get_audio_duration(path: Path) -> float:
    """Return duration of an audio file in seconds."""
    try:
        return get_video_duration(path)
    except Exception:
        # Fallback via ffprobe
        result = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            capture_output=True,
            text=True,
        )
        return float(result.stdout.strip() or "0")


# ---------------------------------------------------------------------------
# FFmpeg overlay
# ---------------------------------------------------------------------------

def _build_bgm_overlay_cmd(
    video_path: Path,
    music_track: Path,
    music_offset: float,
    output_path: Path,
    bg_volume: float = 0.70,
    audio_bitrate: str = "256k",
) -> list[str]:
    """Build an FFmpeg command that:
    - Copies the video stream (no re-encode)
    - Seeks into the music track at music_offset
    - Loops the music if needed (stream_loop -1)
    - Replaces original audio with BGM only
    - Stops at the shorter of video/audio (-shortest)
    """
    cmd = ["ffmpeg", "-y"]

    # Input 1: video (with its original audio, which we will drop)
    cmd += ["-i", str(video_path)]

    # Input 2: music track seeked to the correct offset
    if music_offset > 0:
        cmd += ["-ss", f"{music_offset:.3f}"]
    cmd += ["-stream_loop", "-1", "-i", str(music_track)]

    # Filter: process BGM audio only
    filter_complex = (
        f"[1:a]highpass=f=40,volume={bg_volume:.3f},alimiter=limit=0.95[aout]"
    )
    cmd += [
        "-filter_complex", filter_complex,
        "-map", "0:v",       # original video stream (copied as-is)
        "-map", "[aout]",    # BGM audio
        "-c:v", "copy",      # no video re-encode — fast!
        "-c:a", "aac",
        "-b:a", audio_bitrate,
        "-ar", "48000",
        "-ac", "2",
        "-shortest",
        str(output_path),
    ]
    return cmd


# ---------------------------------------------------------------------------
# Main entry point called from run-flow
# ---------------------------------------------------------------------------

def run_bgm_overlay_flow(
    insta_input: Path,
    yt_input: Path,
    insta_music_dir: Path,
    yt_music_dir: Path,
    insta_output: Path,
    yt_output: Path,
    bg_volume: float = 0.70,
) -> dict[str, int]:
    """Process all videos in insta_input and yt_input, adding BGM.

    Returns a summary dict: {"insta_done": N, "yt_done": N, "skipped": N, "failed": N}
    """
    insta_output.mkdir(parents=True, exist_ok=True)
    yt_output.mkdir(parents=True, exist_ok=True)

    insta_tracks = _collect_tracks(insta_music_dir)
    yt_tracks = _collect_tracks(yt_music_dir)

    if not insta_tracks:
        raise FileNotFoundError(f"No music tracks found in {insta_music_dir}")
    if not yt_tracks:
        raise FileNotFoundError(f"No music tracks found in {yt_music_dir}")

    logger.info("bgm_overlay_start",
                insta_videos=len(_collect_videos(insta_input)),
                yt_videos=len(_collect_videos(yt_input)),
                insta_tracks=len(insta_tracks),
                yt_tracks=len(yt_tracks))

    stats = {"insta_done": 0, "yt_done": 0, "skipped": 0, "failed": 0}

    insta_sched = MusicScheduler(tracks=insta_tracks)
    yt_sched = MusicScheduler(tracks=yt_tracks)

    stats["insta_done"], stats["skipped"], _f = _process_folder(
        insta_input, insta_output, insta_sched, bg_volume, label="insta"
    )
    stats["failed"] += _f

    yt_done, skipped2, _f2 = _process_folder(
        yt_input, yt_output, yt_sched, bg_volume, label="YT"
    )
    stats["yt_done"] = yt_done
    stats["skipped"] += skipped2
    stats["failed"] += _f2

    return stats


def _collect_tracks(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted(
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    )


def _collect_videos(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )


def _process_folder(
    input_folder: Path,
    output_folder: Path,
    scheduler: MusicScheduler,
    bg_volume: float,
    label: str,
) -> tuple[int, int, int]:
    """Process all videos in input_folder. Returns (done, skipped, failed)."""
    videos = _collect_videos(input_folder)
    done = skipped = failed = 0

    for idx, video in enumerate(videos, 1):
        out_path = output_folder / video.name
        if out_path.exists():
            logger.info("bgm_skip_existing", video=video.name, label=label)
            # Still advance the scheduler so music positions stay consistent
            # on resume (we don't know the exact duration without probing, use 30s default)
            try:
                clip_dur = get_video_duration(video)
            except Exception:
                clip_dur = 30.0
            scheduler.next_segment(clip_dur)
            skipped += 1
            continue

        try:
            clip_dur = get_video_duration(video)
        except Exception:
            logger.warning("bgm_duration_probe_failed", video=video.name)
            clip_dur = 30.0

        track, offset = scheduler.next_segment(clip_dur)

        cmd = _build_bgm_overlay_cmd(
            video_path=video,
            music_track=track,
            music_offset=offset,
            output_path=out_path,
            bg_volume=bg_volume,
        )

        logger.info(
            "bgm_overlay_rendering",
            label=label,
            idx=idx,
            total=len(videos),
            video=video.name,
            track=track.name,
            offset_s=round(offset, 1),
        )

        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            logger.error(
                "bgm_overlay_failed",
                video=video.name,
                stderr=result.stderr[-500:],
            )
            out_path.unlink(missing_ok=True)
            failed += 1
        else:
            size_mb = out_path.stat().st_size / (1024 * 1024)
            logger.info("bgm_overlay_done",
                        video=video.name, size_mb=round(size_mb, 1),
                        track=track.name, offset_s=round(offset, 1))
            done += 1

    return done, skipped, failed
