from app.gopro_yaml_flow import (
    CAPTIONS,
    YamlSegment,
    build_timeline,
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


def test_yaml_does_not_consume_round_robin_index():
    segments = [YamlSegment(10, 20, "YAML")]
    timeline, next_index = build_timeline(20, segments, 39)
    assert next_index == 40
    assert timeline[0].caption == CAPTIONS[39]
    assert timeline[1].caption == "YAML"
