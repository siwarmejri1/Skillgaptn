
"""Génération de candidats en n-grammes grammaticaux pour l'extraction M2."""

from dataclasses import dataclass

from preprocessing.tokenization import load_nlp, TECHNICAL_TERMS


MIN_NGRAM_SIZE = 1
MAX_NGRAM_SIZE = 4
VALID_POS = {"NOUN", "PROPN", "X"}


@dataclass(frozen=True)
class CandidateNgram:
    """Représente un candidat en n-grammes et sa forme normalisée.

    Attributs :
        text: Forme telle qu'elle apparaît dans le texte source.
        lemma: Lemme composé des lemmes des tokens, convertis en minuscules.
    """

    text: str
    lemma: str


def _is_valid_candidate(tokens: list) -> bool:
    """Vérifie qu'un n-gramme contient une information grammaticale utile."""

    # Un candidat vide ne peut contenir aucune information exploitable.
    if not tokens:
        return False

    # Écarter les groupes ponctués évite de produire des candidats incomplets
    # ou dominés par des signes de ponctuation.
    if any(token.is_punct for token in tokens):
        return False

    # Un groupe composé uniquement de mots outils apporte peu d'information
    # utile pour identifier une compétence.
    if all(token.is_stop for token in tokens):
        return False

    # Retenir les groupes contenant au moins un nom, nom propre ou token inconnu,
    # ainsi que les termes techniques configurés explicitement.
    has_relevant_token = any(
        token.pos_ in VALID_POS
        or token.text in TECHNICAL_TERMS
        for token in tokens
    )

    return has_relevant_token


def generate_candidate_ngrams(
    text: str,
    language: str,
    min_n: int = MIN_NGRAM_SIZE,
    max_n: int = MAX_NGRAM_SIZE,
) -> list[CandidateNgram]:
    """Génère les candidats en n-grammes uniques d'un texte.

    Les n-grammes sont construits séparément dans chaque phrase, de ``min_n``
    à ``max_n`` tokens. Les candidats qui partagent le même lemme ne sont
    conservés qu'une seule fois.

    Paramètres :
        text: Texte à analyser.
        language: Code de langue utilisé pour charger le modèle spaCy.
        min_n: Nombre minimal de tokens dans un candidat.
        max_n: Nombre maximal de tokens dans un candidat.

    Renvoie :
        Liste des candidats valides, dans leur ordre d'apparition.

    Exceptions :
        TypeError : si ``text`` n'est pas une chaîne de caractères.
        ValueError : si ``min_n`` est inférieur à 1 ou si ``max_n`` est
            inférieur à ``min_n``.
    """
    # Vérifier la plage avant de créer les n-grammes afin d'éviter une
    # génération vide ou une fenêtre de taille invalide.
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    if min_n < 1 or max_n < min_n:
        raise ValueError("Invalid n-gram size range")

    nlp = load_nlp(language)
    doc = nlp(text)

    candidates = []
    seen_lemmas = set()

    # Chaque phrase est traitée séparément pour empêcher un candidat de
    # traverser une frontière de phrase.
    for sentence in doc.sents:
        sentence_tokens = [
            token for token in sentence
            if not token.is_space
        ]

        # Faire varier la taille de fenêtre permet de générer des mots seuls et
        # des expressions de plusieurs tokens jusqu'à la limite configurée.
        for n in range(min_n, max_n + 1):
            for start in range(len(sentence_tokens) - n + 1):
                tokens = sentence_tokens[start:start + n]

                if not _is_valid_candidate(tokens):
                    continue

                candidate_text = " ".join(
                    token.text for token in tokens
                )
                candidate_lemma = " ".join(
                    token.lemma_.lower() for token in tokens
                )

                # Dédupliquer sur le lemme plutôt que sur la graphie regroupe
                # les variantes fléchies d'une même expression.
                if candidate_lemma in seen_lemmas:
                    continue

                seen_lemmas.add(candidate_lemma)

                candidates.append(
                    CandidateNgram(
                        text=candidate_text,
                        lemma=candidate_lemma,
                    )
                )

    return candidates
