import yaml

from app import gopro_yaml_flow
from app.gopro_yaml_flow import (
    CAPTIONS,
    YamlSegment,
    build_timeline,
    load_yaml_segments,
    split_interval_27_seconds,
    split_uncovered_intervals,
)


def test_split_uncovered_intervals_keeps_separate_gaps():
    intervals = split_uncovered_intervals([(15, 28), (25, 35), (40, 50)], 60)
    assert intervals == [(0, 15), (35, 40), (50, 60)]


def test_split_interval_keeps_final_partial_segment():
    assert split_interval_27_seconds(10, 68) == [(10, 37), (37, 64), (64, 68)]


def test_timeline_without_yaml_covers_full_video():
    timeline, next_index = build_timeline(60, [], 0)
    assert [(segment.start, segment.end) for segment in timeline] == [(0, 27), (27, 54), (54, 60)]
    assert [segment.caption for segment in timeline] == CAPTIONS[:3]
    assert next_index == 3


def test_yaml_segments_priority_and_27_second_gaps():
    segments = [
        YamlSegment(15, 28, "Dynamic"),
        YamlSegment(40, 50, "Dynamic 2"),
    ]
    timeline, next_index = build_timeline(60, segments, 38)
    assert next_index == 41
    assert [(segment.start, segment.end, segment.automatic) for segment in timeline] == [
        (0, 15, True),
        (15, 28, False),
        (28, 40, True),
        (40, 50, False),
        (50, 60, True),
    ]


def test_overlapping_yaml_clips_are_preserved_but_auto_coverage_uses_their_union():
    segments = [
        YamlSegment(70, 80, "First clip"),
        YamlSegment(75, 100, "Overlapping clip"),
    ]

    timeline, next_index = build_timeline(120, segments)

    yaml_items = [segment for segment in timeline if not segment.automatic]
    automatic_items = [segment for segment in timeline if segment.automatic]
    assert [(item.start, item.end, item.caption) for item in yaml_items] == [
        (70, 80, "First clip"),
        (75, 100, "Overlapping clip"),
    ]
    assert [(item.start, item.end) for item in automatic_items] == [(0, 27), (27, 54), (54, 70), (100, 120)]
    assert next_index == len(automatic_items)


def test_yaml_does_not_consume_round_robin_index():
    segments = [YamlSegment(10, 20, "YAML")]
    timeline, next_index = build_timeline(20, segments, 39)
    assert next_index == 40
    assert timeline[0].caption == CAPTIONS[39]
    assert timeline[1].caption == "YAML"


def test_same_timestamps_in_different_videos_are_not_overlapping(tmp_path, monkeypatch):
    first_video = tmp_path / "input" / "ride_a.mp4"
    second_video = tmp_path / "input" / "ride_b.mp4"
    first_video.parent.mkdir()
    first_video.touch()
    second_video.touch()
    config_path = tmp_path / "segments.yaml"
    config_path.write_text(
        yaml.safe_dump({
            "videos": [
                {
                    "video": "input/ride_a.mp4",
                    "segments": [{"start": "00:01:00", "end": "00:01:36", "caption": "Video A"}],
                },
                {
                    "video": "input/ride_b.mp4",
                    "segments": [{"start": "00:01:00", "end": "00:01:36", "caption": "Video B"}],
                },
            ]
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(gopro_yaml_flow, "get_video_duration", lambda _: 120.0)

    segments = load_yaml_segments(config_path, tmp_path, first_video.parent)

    assert len(segments) == 2
    assert segments[first_video.resolve()][0].caption == "Video A"
    assert segments[second_video.resolve()][0].caption == "Video B"
