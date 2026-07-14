from avatar_orchestrator.visemes import approximate_italian_visemes, rhubarb_cues_to_visemes


def test_rhubarb_closed_mouth_maps_to_closed_avatar_viseme():
    cues = rhubarb_cues_to_visemes([{"start": 0.125, "value": "A"}])

    assert cues[0].time_ms == 125
    assert cues[0].viseme == "closed"
    assert cues[0].weight > 0.9


def test_italian_fallback_has_monotonic_timings():
    cues = approximate_italian_visemes("Ciao mondo")

    assert len(cues) > 1
    assert [cue.time_ms for cue in cues] == sorted(cue.time_ms for cue in cues)
