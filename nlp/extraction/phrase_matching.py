
"""Extraction des compétences par correspondance exacte avec spaCy."""

from dataclasses import dataclass

from spacy.matcher import PhraseMatcher

from extraction.reference_loader import SkillReference
from preprocessing.tokenization import load_nlp


@dataclass(frozen=True)
class ExactSkillMatch:
    """Représente une compétence détectée par correspondance exacte."""

    skill_id: str
    canonical_label: str
    matched_text: str
    start_char: int
    end_char: int


def extract_exact_matches(
    text: str,
    language: str,
    references: list[SkillReference],
) -> list[ExactSkillMatch]:
    """Détecte les compétences du référentiel dans un texte.

    La recherche est insensible à la casse et utilise les libellés
    canoniques ainsi que leurs alias.
    """
    if not isinstance(text, str):
        raise TypeError("text doit être une chaîne de caractères")

    if language not in {"fr", "en"}:
        raise ValueError("language doit être 'fr' ou 'en'")

    if not isinstance(references, list):
        raise TypeError("references doit être une liste")

    if not text.strip() or not references:
        return []

    nlp = load_nlp(language)
    matcher = PhraseMatcher(nlp.vocab, attr="LOWER")

    canonical_labels = {}

    for reference in references:
        if not isinstance(reference, SkillReference):
            raise TypeError("Chaque élément doit être un SkillReference")

        canonical_labels[reference.skill_id] = reference.canonical_label

        patterns = [
            nlp.make_doc(form)
            for form in (reference.canonical_label, *reference.aliases)
            if form.strip()
        ]

        if patterns:
            matcher.add(reference.skill_id, patterns)

    doc = nlp.make_doc(text)
    matches = matcher(doc)

    detected_matches = []

    for match_id, start, end in matches:
        span = doc[start:end]
        skill_id = nlp.vocab.strings[match_id]

        detected_matches.append(
            ExactSkillMatch(
                skill_id=skill_id,
                canonical_label=canonical_labels[skill_id],
                matched_text=span.text,
                start_char=span.start_char,
                end_char=span.end_char,
            )
        )

    return sorted(
        detected_matches,
        key=lambda match: (match.start_char, match.end_char),
    )
