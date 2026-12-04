from metalrl.types import PromptItem, Trajectory
from metalrl.verifier.svg import SVGVerifier, extract_svg, render_svg_to_rgb

_RED_CIRCLE_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
    '<rect width="100" height="100" fill="#ffffff"/>'
    '<circle cx="50" cy="50" r="35" fill="#e63946"/>'
    "</svg>"
)

_BLUE_SQUARE_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
    '<rect width="100" height="100" fill="#ffffff"/>'
    '<rect x="15" y="15" width="70" height="70" fill="#1d3557"/>'
    "</svg>"
)


def test_extract_svg_from_fenced_text() -> None:
    raw = f"Here is the SVG:\n```svg\n{_RED_CIRCLE_SVG}\n```"
    assert extract_svg(raw) == _RED_CIRCLE_SVG
    assert extract_svg("no svg here") is None


def test_svg_verifier_ranks_exact_match_highest() -> None:
    target_rgb = render_svg_to_rgb(_RED_CIRCLE_SVG, size=128)
    assert target_rgb is not None

    prompt = PromptItem(
        prompt_id="circle",
        prompt_text="<image> SVG:",
        prompt_tokens=[1],
        ground_truth=target_rgb,
    )
    verifier = SVGVerifier(render_size=128)

    t_exact = Trajectory("circle", [1], [2], _RED_CIRCLE_SVG, [-0.1])
    t_wrong = Trajectory("circle", [1], [2], _BLUE_SQUARE_SVG, [-0.1])
    t_broken = Trajectory("circle", [1], [2], "<svg><broken", [-0.1])

    r_exact = verifier.score(prompt, t_exact)
    r_wrong = verifier.score(prompt, t_wrong)
    r_broken = verifier.score(prompt, t_broken)

    assert r_exact > 0.99
    assert 0.1 < r_wrong < r_exact
    assert r_broken == 0.0
    assert t_exact.metadata["valid_svg"] == 1.0
    assert t_broken.metadata["valid_svg"] == 0.0
