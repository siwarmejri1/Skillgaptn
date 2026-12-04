
"""Outils de détection de langue pour le pipeline NLP SkillGap TN."""

from dataclasses import dataclass

from langdetect import DetectorFactory, LangDetectException, detect_langs


# La graine fixe rend les résultats reproductibles entre plusieurs exécutions.
DetectorFactory.seed = 0

# Seules ces langues sont acceptées comme détections fiables par ce module.
SUPPORTED_LANGUAGES = {"fr", "en"}
# Le français est utilisé par défaut lorsque la détection n'est pas exploitable.
DEFAULT_LANGUAGE = "fr"
# Les textes trop courts fournissent généralement trop peu d'indices fiables.
MIN_TEXT_LENGTH = 20
# Une prédiction doit atteindre cette probabilité pour être retenue.
DEFAULT_MIN_CONFIDENCE = 0.70


@dataclass(frozen=True)
class LanguageDetectionResult:
    """Résultat immuable d'une opération de détection de langue.

    Attributs :
        language: Code de langue retenu (« fr » ou « en »).
        confidence: Probabilité associée à la meilleure prédiction, entre 0 et 1.
        used_default: Indique si la langue retenue est la langue de repli.
    """

    language: str
    confidence: float
    used_default: bool


def detect_language(
    text: str,
    default_language: str = DEFAULT_LANGUAGE,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
) -> LanguageDetectionResult:
    """
    Détermine si un texte est principalement rédigé en français ou en anglais.

    Les textes trop courts, les langues non prises en charge, les prédictions
    sous le seuil de confiance et les échecs de détection utilisent la langue
    de repli configurée. Dans les cas où une prédiction existe, son niveau de
    confiance est conservé dans le résultat, même si elle est rejetée.

    Paramètres :
        text: Texte dont la langue doit être déterminée.
        default_language: Langue utilisée si la détection n'est pas fiable.
            Les valeurs acceptées sont « fr » et « en ».
        min_confidence: Probabilité minimale requise pour accepter une
            détection. La valeur doit être comprise entre 0 et 1, bornes incluses.

    Renvoie :
        Un ``LanguageDetectionResult`` contenant la langue retenue, le niveau
        de confiance de la prédiction et l'indication de l'utilisation du repli.

    Exceptions :
        TypeError : si ``text`` n'est pas une chaîne de caractères.
        ValueError : si la langue de repli n'est pas prise en charge ou si le
            seuil de confiance est en dehors de l'intervalle [0, 1].
    """
    # Valider les paramètres avant tout traitement pour signaler immédiatement
    # les erreurs d'appel au lieu de produire un résultat de repli trompeur.
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    if default_language not in SUPPORTED_LANGUAGES:
        raise ValueError(
            "default_language must be 'fr' or 'en'"
        )

    if not 0.0 <= min_confidence <= 1.0:
        raise ValueError(
            "min_confidence must be between 0 and 1"
        )

    # Les espaces en bordure ne contribuent pas au contenu linguistique et ne
    # doivent pas artificiellement faire dépasser la longueur minimale.
    normalized_text = text.strip()

    if len(normalized_text) < MIN_TEXT_LENGTH:
        # Sans assez de texte, la confiance n'est pas calculée et vaut zéro.
        return LanguageDetectionResult(
            language=default_language,
            confidence=0.0,
            used_default=True,
        )

    try:
        predictions = detect_langs(normalized_text)

    except LangDetectException:
        # La bibliothèque peut échouer si le contenu ne permet pas de détecter
        # une langue ; dans ce cas, on signale explicitement l'usage du repli.
        return LanguageDetectionResult(
            language=default_language,
            confidence=0.0,
            used_default=True,
        )

    if not predictions:
        # Protéger l'accès à predictions[0] si le détecteur ne renvoie aucun
        # candidat, tout en appliquant la même règle de repli.
        return LanguageDetectionResult(
            language=default_language,
            confidence=0.0,
            used_default=True,
        )

    # detect_langs classe les candidats par probabilité : le premier est donc
    # celui qu'il faut comparer aux langues prises en charge et au seuil requis.
    best_prediction = predictions[0]
    detected_language = best_prediction.lang
    confidence = float(best_prediction.prob)

    if (
        detected_language not in SUPPORTED_LANGUAGES
        or confidence < min_confidence
    ):
        # La prédiction est conservée à titre informatif, mais la langue de
        # sortie devient la valeur de repli si elle est invalide ou trop faible.
        return LanguageDetectionResult(
            language=default_language,
            confidence=confidence,
            used_default=True,
        )

    return LanguageDetectionResult(
        language=detected_language,
        confidence=confidence,
        used_default=False,
    )
