"""Regression tests for the deterministic uncited-claim gate.

These lock in the fixes for the failure mode that aborted whole topics in the
main-table runs: methodological prose being rejected as an uncited factual
claim, and sentences being split apart inside decimals and abbreviations.
"""

from __future__ import annotations

import pytest

from seer.pipeline.citations import find_uncited_material_claims


def flagged(text: str) -> bool:
    return bool(find_uncited_material_claims(text, limit=1))


# --------------------------------------------------------------------------
# Must stay flagged: real uncited empirical claims.
# --------------------------------------------------------------------------

TRUE_POSITIVES = [
    "The model reached 94.2% accuracy on the held-out test split, outperforming the previous best system.",
    "A randomised trial of 1,200 participants found that the intervention reduced body weight by 3.4 kg over 24 weeks.",
    "Sparse attention decreased inference latency by 41% while leaving perplexity unchanged.",
    "Three independent studies reported that the effect disappears once baseline severity is controlled for.",
    "Dense retrieval improved recall@20 from 0.62 to 0.79 on this benchmark.",
    "Gaussian splatting renders a typical indoor scene at 134 frames per second on a single consumer GPU.",
    "该随机对照研究发现，干预组在为期二十四周的随访中体重平均下降了 3.4 公斤，而对照组几乎没有变化。",
]


@pytest.mark.parametrize("claim", TRUE_POSITIVES)
def test_uncited_empirical_claims_are_still_flagged(claim: str) -> None:
    assert flagged(claim)


@pytest.mark.parametrize("claim", TRUE_POSITIVES)
def test_the_same_claims_pass_once_cited(claim: str) -> None:
    """Drafts place the citation inside the sentence, before the terminal stop."""
    cited = f"{claim[:-1]} [12]{claim[-1]}"
    assert not flagged(cited)


# --------------------------------------------------------------------------
# Must not be flagged: prose that asserts nothing empirical. Each of these was
# rejected in production and cost the enclosing topic its section.
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "sentence",
    [
        # Digits belonging to a model/format name, not a measurement.
        "A 3DGS image is the output of three coupled decisions - which primitives touch a pixel,"
        " in what order they are blended, and which of them are permitted to contribute.",
        "Alternation appears in this literature as a specific architectural commitment rather than"
        " a slogan: the 2D generator and the 3D model are run in sequence more than once.",
        "GPT-4 and Qwen2.5 are both covered by this taxonomy, which organises systems by the"
        " interface they expose rather than by the parameter count they advertise.",
        # Cross-references carry digits but assert nothing.
        "And routing cost - the all-to-all traffic that the assignment induces - belongs to"
        " dispatch and expert parallelism (Section 2.1.5).",
        "The two regimes introduced above are compared in Sections 3.1 and 3.3 before the"
        " discussion turns to the interface between them.",
        # Normative / definitional / explicitly non-measured framing.
        "A gate need not fix k: it can be defined to activate every expert whose score exceeds"
        " a threshold, or to activate experts until a per-token compute budget is exhausted.",
        "A severity study should therefore state which construct it operationalizes, report the"
        " distribution and range of the regressor, and avoid interpreting a slope as a dose response.",
        "An informative food substitution trial would need masked provision, a study food that is"
        " the dominant source of free sugars in the diet, and measurement of compliance.",
        "As a synthesis of the evidence above rather than a measured result, the most defensible"
        " reading is that decomposition pays off where attention mass is low-rank.",
    ],
)
def test_methodological_prose_is_not_flagged(sentence: str) -> None:
    assert not flagged(sentence)


# --------------------------------------------------------------------------
# Sentence segmentation.
# --------------------------------------------------------------------------

def test_decimals_do_not_split_sentences() -> None:
    """`P<.001` used to split, yielding the fragment `001), and VAT fell ...`."""
    text = (
        "Body weight fell by 2.1 kg (P<.001), and VAT fell from 123 cm3 to 110 cm3 (P<.01) "
        "in the pooled analysis."
    )
    claims = find_uncited_material_claims(text, limit=100)
    assert len(claims) == 1
    assert claims[0].startswith("Body weight fell")


def test_abbreviations_do_not_split_sentences() -> None:
    text = (
        "Follow-up imaging protocols differ across cohorts, e.g. echo-planar versus spiral "
        "readouts, which changes the measured 12% dropout rate reported for this contrast."
    )
    claims = find_uncited_material_claims(text, limit=100)
    assert len(claims) == 1
    assert "e.g." in claims[0]


def test_semicolon_keeps_the_clause_with_its_citation() -> None:
    """A semicolon joins clauses; the citation at the end covers the whole sentence."""
    text = (
        "A prescribed surplus is realised only to the extent that the recipient fails to offset "
        "it through reduced spontaneous intake; the compensation is therefore part of the "
        "treatment contrast [31]."
    )
    assert not flagged(text)


def test_fragments_starting_on_closing_punctuation_are_skipped() -> None:
    text = '"over what interval does it exist, and how sharply does it switch on and off?" '
    assert not flagged(text)


# --------------------------------------------------------------------------
# Behaviour that must not change.
# --------------------------------------------------------------------------

def test_local_mode_uses_local_citation_tokens() -> None:
    claim = "Sparse attention decreased inference latency by 41% on this benchmark"
    assert flagged(f"{claim}.")
    assert not find_uncited_material_claims(f"{claim} [L3].", local=True, limit=1)
    # A local token does not satisfy the global matcher.
    assert find_uncited_material_claims(f"{claim} [L3].", local=False, limit=1)


def test_a_citation_after_the_full_stop_does_not_cover_the_sentence() -> None:
    """Documents a boundary: the stop ends the sentence, so a trailing token is
    attached to the next one. Drafts never emit this shape -- across three real
    survey bodies there are 3385 in-sentence tokens and zero trailing ones."""
    claim = "Sparse attention decreased inference latency by 41% on this benchmark."
    assert find_uncited_material_claims(f"{claim} [L3]", local=True, limit=1)


def test_headings_tables_and_code_blocks_are_ignored() -> None:
    text = (
        "# 3.2 Reported accuracy of 94.2% across datasets\n"
        "| system | accuracy |\n"
        "| --- | --- |\n"
        "```\nmodel.eval()  # 94.2% accuracy reported here\n```\n"
    )
    assert find_uncited_material_claims(text, limit=10) == []


def test_limit_is_respected() -> None:
    body = "\n".join(
        f"System {chr(65 + i)} reached an accuracy of {90 + i}.5% on the shared evaluation split."
        for i in range(8)
    )
    assert len(find_uncited_material_claims(body, limit=3)) == 3


# --------------------------------------------------------------------------
# Strong vs weak signal tiers.
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "sentence",
    [
        # A single topical noun is vocabulary, not a reported finding.
        "FlashAttention illustrates how much hand co-design effort a single high-performance"
        " kernel can absorb before the abstraction stops paying for itself.",
        "Causal load balance is the second organizing question, and systems address it in two ways.",
        "A third variant, abstinence or reduced-play follow-up without any treatment, targets"
        " naturalistic reversibility rather than treatment efficacy.",
    ],
)
def test_a_lone_weak_signal_does_not_trip_the_gate(sentence: str) -> None:
    assert not flagged(sentence)


def test_two_weak_signals_together_still_trip_the_gate() -> None:
    assert flagged(
        "Both accuracy and downstream performance degrade once the router is frozen, and the"
        " gap widens with depth across the configurations we examined."
    )


def test_hyphenated_change_words_are_not_treated_as_findings() -> None:
    assert not flagged(
        "The reduced-play arm and the increased-exposure arm differ in the question they ask"
        " of participants, not merely in their intensity of contact."
    )
    # The same verb used as a verb still counts.
    assert flagged(
        "The intervention reduced spontaneous intake among participants assigned to the"
        " substitution arm over the full follow-up window."
    )
