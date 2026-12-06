
"""Pipeline hybride d'extraction des compétences : M1 + M2."""

from extraction.candidate_generation import generate_candidate_ngrams
from extraction.embeddings import load_embedding_model, encode_texts
from extraction.similarity import cosine_similarity_matrix
from extraction.matching import select_best_matches
from extraction.phrase_matching import extract_exact_matches
from extraction.reference_loader import (
    SkillReference,
    prepare_reference_lists,
)
from extraction.matching import SkillMatch, select_best_matches
from preprocessing.cleaning import clean_text


def extract_skills(
    text: str,
    language: str,
    references: list[SkillReference],
    threshold: float = 0.75,
    model=None,
):
    """Extrait les compétences d'un texte en combinant deux méthodes.

    La première méthode (M1) repère les libellés et alias présents
    explicitement dans le texte. La seconde (M2) compare sémantiquement les
    expressions candidates restantes aux références à l'aide d'embeddings.
    Une compétence déjà détectée par M1 est exclue de la recherche M2 afin
    d'éviter les doublons et de privilégier la correspondance exacte.

    Paramètres :
        text: Texte dans lequel rechercher des compétences.
        language: Langue du texte, actuellement ``"fr"`` ou ``"en"``.
        references: Compétences de référence et formes alternatives à détecter.
        threshold: Score minimal requis pour accepter une correspondance
            sémantique. Les correspondances exactes de M1 ne dépendent pas de
            ce seuil.
        model: Modèle d'embeddings déjà chargé, facultatif. S'il n'est pas
            fourni, le modèle par défaut est chargé au moment de l'extraction.

    Renvoie :
        Liste de correspondances ``SkillMatch`` acceptées. Les résultats
        exacts sont inclus avec un score de ``1.0``; les résultats sémantiques
        ne sont inclus que si leur score dépasse le seuil.

    Exceptions :
        TypeError: Si ``text`` n'est pas une chaîne de caractères.
        ValueError: Si la langue ou le seuil ne respecte pas les valeurs
            acceptées.
    """

    if not isinstance(text, str):
        raise TypeError("text doit être une chaîne de caractères")

    if not text.strip():
        return []

    if language not in {"fr", "en"}:
        raise ValueError("language doit être 'fr' ou 'en'")

    if not 0 <= threshold <= 1:
        raise ValueError("threshold doit être compris entre 0 et 1")

    cleaned_text = clean_text(text)

    # M1 recherche d'abord les libellés et alias explicitement présents.
    # Cette étape évite de faire dépendre les correspondances évidentes
    # du modèle d'embeddings ou d'un score de similarité.
    exact_matches = extract_exact_matches(
        cleaned_text,
        language,
        references,
    )

    # Conserver les identifiants détectés pour retirer ces compétences des
    # références de M2, et les formes détectées pour ignorer les mêmes
    # expressions lorsqu'elles sont générées comme candidates.
    exact_skill_ids = {match.skill_id for match in exact_matches}
    exact_forms = {match.matched_text.casefold() for match in exact_matches}

    # Convertir les détections exactes dans le format partagé par les deux
    # méthodes afin que l'appelant reçoive une seule liste homogène.
    results = [
        SkillMatch(
            candidate=match.matched_text,
            skill_id=match.skill_id,
            canonical_label=match.canonical_label,
            matched_form=match.matched_text,
            similarity=1.0,
            accepted=True,
        )
        for match in exact_matches
    ]

    # M2 génère des expressions candidates, puis écarte celles qui ont déjà
    # été identifiées textuellement par M1.
    candidates = generate_candidate_ngrams(cleaned_text, language)

    remaining_candidates = [
        candidate
        for candidate in candidates
        if candidate.text.casefold() not in exact_forms
    ]

    if not remaining_candidates:
        return results

    candidate_texts = [candidate.text for candidate in remaining_candidates]

    skill_ids, labels, canonical_labels = prepare_reference_lists(references)

    # Ne comparer les candidates qu'aux compétences encore absentes des
    # résultats exacts; plusieurs alias peuvent toutefois pointer vers un
    # même identifiant de compétence.
    reference_indices = [
        index
        for index, skill_id in enumerate(skill_ids)
        if skill_id not in exact_skill_ids
    ]

    if not reference_indices:
        return results

    filtered_skill_ids = [skill_ids[index] for index in reference_indices]
    filtered_labels = [labels[index] for index in reference_indices]
    filtered_canonical_labels = [
        canonical_labels[index] for index in reference_indices
    ]

    if model is None:
        model = load_embedding_model()

    candidate_embeddings = encode_texts(candidate_texts, model)
    reference_embeddings = encode_texts(filtered_labels, model)

    similarities = cosine_similarity_matrix(
        candidate_embeddings,
        reference_embeddings,
    )

    semantic_matches = select_best_matches(
        candidates=candidate_texts,
        reference_skill_ids=filtered_skill_ids,
        reference_labels=filtered_labels,
        similarities=similarities,
        threshold=threshold,
        reference_canonical_labels=filtered_canonical_labels,
    )

    results.extend(
        match for match in semantic_matches if match.accepted
    )

    return results
