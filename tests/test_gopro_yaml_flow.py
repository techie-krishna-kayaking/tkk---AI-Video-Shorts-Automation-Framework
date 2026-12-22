from pathlib import Path

from app.gopro_yaml_flow import (
    CAPTIONS,
    YamlSegment,
    build_timeline,
    load_yaml_segments,
    parse_timestamp,
    split_interval_27_seconds,
    split_uncovered_intervals,
)


def test_parse_timestamp_formats():
    assert parse_timestamp("00:00:15") == 15.0
    assert parse_timestamp("01:10") == 70.0
    assert parse_timestamp("1:02:03") == 3723.0


def test_uncovered_intervals_cover_gaps_independently():
    uncovered = split_uncovered_intervals([(15.0, 28.0), (70.0, 85.0)], 100.0)
    assert uncovered == [(0.0, 15.0), (28.0, 70.0), (85.0, 100.0)]


def test_split_keeps_final_short_segment():
    assert split_interval_27_seconds(10.0, 70.0) == [
        (10.0, 37.0),
        (37.0, 64.0),
        (64.0, 70.0),
    ]


def test_build_timeline_preserves_coverage_and_round_robin():
    yaml_segments = [
        YamlSegment(15.0, 28.0, "Dynamic caption"),
        YamlSegment(70.0, 85.0, "Second caption"),
    ]
    timeline, next_index = build_timeline(100.0, yaml_segments)

    yaml_items = [item for item in timeline if not item.automatic]
    assert [item.caption for item in yaml_items] == ["Dynamic caption", "Second caption"]

    auto_items = [item for item in timeline if item.automatic]
    assert [item.caption for item in auto_items[:3]] == CAPTIONS[:3]
    assert len(auto_items) >= 3
    assert next_index == len(auto_items)

    covered = [(item.start, item.end) for item in timeline]
    assert sum(end - start for start, end in covered) == 100.0


def test_round_robin_wraps_after_40_segments():
    timeline, next_index = build_timeline(1080.0, [], 38)
    auto_items = [item for item in timeline if item.automatic]
    assert auto_items[0].caption == CAPTIONS[38]
    assert auto_items[1].caption == CAPTIONS[39]
    assert auto_items[2].caption == CAPTIONS[0]
    assert next_index == 78


def test_load_yaml_allows_overlapping_segments_for_same_video(tmp_path: Path, monkeypatch):
    video = tmp_path / "video.mp4"
    video.write_bytes(b"not-a-real-video")
    monkeypatch.setattr("app.gopro_yaml_flow.get_video_duration", lambda _: 120.0)
    yaml_path = tmp_path / "segments.yaml"
    yaml_path.write_text(
        "videos:\n"
        "  - video: \"video.mp4\"\n"
        "    segments:\n"
        "      - start: \"00:01:10\"\n"
        "        end: \"00:01:20\"\n"
        "        caption: \"First clip\"\n"
        "      - start: \"00:01:15\"\n"
        "        end: \"00:01:40\"\n"
        "        caption: \"Overlapping clip\"\n",
        encoding="utf-8",
    )

    segments = load_yaml_segments(yaml_path, tmp_path, tmp_path)

    assert [(segment.start, segment.end, segment.caption) for segment in segments[video.resolve()]] == [
        (70.0, 80.0, "First clip"),
        (75.0, 100.0, "Overlapping clip"),
    ]
