"""Review point splitting: list formats, continuation lines, headers, references, prose."""
from papermentor.aspects.split import split_points
from papermentor.aspects.tagger import validate


def test_numbered_list_with_continuation():
    text = "1. Missing baselines such as CQL.\n> quoted claim from the paper\n2. Only toy datasets are used here."
    assert split_points(text) == ["1. Missing baselines such as CQL. > quoted claim from the paper",
                                  "2. Only toy datasets are used here."]


def test_headers_and_references_are_not_points():
    text = ("I discuss the weaknesses of this paper below.\n### Claims:\n- The main theorem assumes convexity without saying so.\n"
            "- No comparison to recent diffusion baselines.\n--- References: [1] Smith et al. 2023")
    points = split_points(text)
    assert len(points) == 2
    assert points[0].startswith("I discuss") and "convexity" in points[0]   # header kept as context, not its own point
    assert not any("References" in p for p in points)


def test_prose_and_empty():
    assert split_points("The paper is clearly written and the idea is interesting.") == [
        "The paper is clearly written and the idea is interesting."]
    assert split_points("") == [] and split_points(None) == []


def test_validate_repairs_model_output():
    points = [{"id": "W1"}, {"id": "W2"}, {"id": "W3"}]
    tags = validate({"W1": ["baselines", "made_up", "scope", "novelty"], "W2": [], "W9": ["clarity"]}, points)
    assert tags == {"W1": ["baselines", "scope"], "W2": ["other"], "W3": ["other"]}


def test_reference_word_inside_a_real_point_is_kept():
    text = "- Reference frame selection is not justified or ablated.\n- No runtime comparison with baselines.\n**References:** [1] Smith 2023"
    assert split_points(text) == ["- Reference frame selection is not justified or ablated.",
                                  "- No runtime comparison with baselines."]


def test_last_json_object_takes_the_self_corrected_answer():
    from papermentor.llm.client import last_json_object
    reply = '{"W1": ["related work"]}\n\nWait: not a valid aspect. Corrected output:\n\n{"W1": ["novelty"]}'
    assert last_json_object(reply) == {"W1": ["novelty"]}
    assert last_json_object('{"S1": ["clarity"]}') == {"S1": ["clarity"]}
    assert last_json_object("") is None and last_json_object("no json here") is None
