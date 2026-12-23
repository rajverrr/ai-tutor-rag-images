"""Unit tests for image metadata embedding and single-best selection logic."""

import json

from app import images


def test_pick_image_selects_best_match_and_respects_gates(monkeypatch):
    monkeypatch.setenv("FAKE_MODELS", "1")
    from app import config as C

    monkeypatch.setattr(C, "FAKE_MODELS", True)

    with open("data/images.json", "r", encoding="utf-8") as f:
        items = json.load(f)
    vecs = images.build_image_index(items)

    # Grounded vocal cords question -> img_003
    picked = images.pick_image(
        "How do human vocal cords produce voice?",
        "Air from the lungs vibrates the vocal cords inside the larynx.",
        items,
        vecs,
        grounded=True,
        min_sim=0.1,
    )
    assert picked is not None
    assert picked["id"] == "img_003"
    assert picked["url"] == "/static/images/VocalCordsDiagram.png"

    # Grounded reflection/echo question -> img_006
    picked_echo = images.pick_image(
        "Explain reflection of sound using two tubes and echo",
        "Sound bounces off a wall at equal angle of incidence and angle of reflection.",
        items,
        vecs,
        grounded=True,
        min_sim=0.1,
    )
    assert picked_echo is not None
    assert picked_echo["id"] == "img_006"

    # Refusal must NEVER show an image.
    assert (
        images.pick_image(
            "How does a school bell vibrate?",
            "I couldn't find that in this chapter.",
            items,
            vecs,
            grounded=False,
            min_sim=0.0,
        )
        is None
    )

    # Impossible threshold must return None (wrong image is worse than no image).
    assert (
        images.pick_image(
            "What is a wave?",
            "A wave transfers energy.",
            items,
            vecs,
            grounded=True,
            min_sim=0.99,
        )
        is None
    )
