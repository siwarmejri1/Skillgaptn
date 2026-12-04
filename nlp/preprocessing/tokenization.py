
"""Outils de tokenisation et de lemmatisation."""

from dataclasses import dataclass
from functools import lru_cache

import spacy
from spacy.language import Language
from spacy.symbols import ORTH


# Modèle spaCy à charger pour chaque langue prise en charge.
SPACY_MODELS = {
    "fr": "fr_core_news_md",
    "en": "en_core_web_md",
}

# Ces expressions techniques sont enregistrées comme tokens indivisibles.
TECHNICAL_TERMS = [
    "C++",
    "C#",
    ".NET",
    "Node.js",
    "CI/CD",
    "scikit-learn",
    "Power BI",
    "SQL"
]


@dataclass(frozen=True)
class TokenInfo:
    """Regroupe les différentes représentations produites pour un token.

    Attributs :
        original: Forme telle qu'elle apparaît dans le texte source.
        surface: Forme originale convertie en minuscules.
        lemma: Lemme calculé par le modèle spaCy, converti en minuscules.
    """

    original: str
    surface: str
    lemma: str


@lru_cache(maxsize=2)
def load_nlp(language: str) -> Language:
    """
    Charge le modèle spaCy adapté et protège les termes techniques.

    Paramètres :
        language: Code de langue du texte : « fr » ou « en ».

    Renvoie :
        Pipeline spaCy configuré pour la langue demandée.

    Exceptions :
        ValueError : si la langue n'est pas prise en charge.
        OSError : si le modèle spaCy demandé n'est pas installé.
    """
    if language not in SPACY_MODELS:
        raise ValueError("language must be 'fr' or 'en'")

    # Le cache du décorateur réutilise le pipeline déjà chargé pour cette
    # langue, car le chargement d'un modèle spaCy est coûteux.
    nlp = spacy.load(SPACY_MODELS[language])

    # Ajouter des exceptions au tokenizer évite de découper ces termes
    # techniques selon leur ponctuation ou leurs espaces.
    for term in TECHNICAL_TERMS:
        nlp.tokenizer.add_special_case(
            term,
            [{ORTH: term}],
        )

    return nlp


def tokenize_and_lemmatize(
    text: str,
    language: str,
) -> list[TokenInfo]:
    """
    Découpe un texte en tokens et renvoie leur forme ainsi que leur lemme.

    Paramètres :
        text: Texte à traiter.
        language: Code de langue du texte : « fr » ou « en ».

    Renvoie :
        Liste de ``TokenInfo`` ; les tokens composés uniquement d'espaces sont
        exclus.

    Exceptions :
        TypeError : si ``text`` n'est pas une chaîne de caractères.
        ValueError : si la langue n'est pas prise en charge.
        OSError : si le modèle spaCy demandé n'est pas installé.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    # Charger le pipeline correspondant à la langue, puis obtenir les tokens
    # annotés par spaCy avec leur lemme.
    nlp = load_nlp(language)
    doc = nlp(text)

    # Conserver la forme source pour l'affichage et les versions minuscules pour
    # faciliter les comparaisons ultérieures ; éliminer les espaces seuls.
    return [
        TokenInfo(
            original=token.text,
            surface=token.text.lower(),
            lemma=token.lemma_.lower(),
        )
        for token in doc
        if not token.is_space
    ]
