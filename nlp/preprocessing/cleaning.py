
"""Utilitaires de nettoyage de texte pour le pipeline NLP ."""

import re
import unicodedata
from html.parser import HTMLParser


# Ces balises délimitent généralement un bloc ou un retour à la ligne.
# Les séparer évite de coller le texte de deux éléments HTML voisins.
BLOCK_TAGS = {
    "address", "article", "br", "div", "footer", "h1", "h2", "h3",
    "h4", "h5", "h6", "header", "li", "ol", "p", "section", "ul"
}

# Motifs des coordonnées à retirer du texte avant les étapes NLP suivantes.
# Les URL sont reconnues avec ou sans schéma HTTP(S), sans tenir compte de la
# casse.
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
# L'adresse complète est ciblée afin de ne pas supprimer les autres mots
# alentour.
EMAIL_PATTERN = re.compile(
    r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
    re.IGNORECASE
)
# Le motif accepte les séparateurs courants des numéros, mais évite les suites
# directement intégrées à un mot grâce aux assertions autour du numéro.
PHONE_PATTERN = re.compile(
    r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)"
)


class _HTMLTextParser(HTMLParser):
    """Extrait le texte lisible du HTML en préservant les limites des blocs."""

    def __init__(self) -> None:
        """Initialise l'analyseur HTML et le tampon des fragments extraits."""
        # Active le décodage automatique des références HTML, comme « &amp; ».
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_starttag(
        self,
        tag: str,
        attrs: list[tuple[str, str | None]]
    ) -> None:
        """Ajoute un séparateur avant le contenu d'une balise de bloc."""
        # Un séparateur avant le texte conserve la frontière même si deux blocs
        # sont écrits côte à côte dans le HTML source.
        if tag.lower() in BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        """Ajoute un séparateur après le contenu d'une balise de bloc."""
        if tag.lower() in BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        """Ajoute au tampon le texte situé entre les balises HTML."""
        self.parts.append(data)

    def get_text(self) -> str:
        """Assemble les fragments et les renvoie dans leur ordre d'origine."""
        return "".join(self.parts)


def normalize_unicode(text: str) -> str:
    """
    Uniformise certains caractères Unicode pour rendre le texte plus cohérent.

    Paramètres :
        text: Texte brut à normaliser.

    Renvoie :
        Texte avec une représentation Unicode uniformisée, des apostrophes
        et des guillemets harmonisés, et des espaces insécables remplacées.
    """
    # NFKC regroupe les formes Unicode de compatibilité en représentations
    # canoniques, ce qui facilite les comparaisons et les traitements ultérieurs.
    normalized = unicodedata.normalize("NFKC", text)

    # Ces variantes typographiques sont ramenées aux signes ASCII usuels afin
    # d'éviter que des caractères visuellement proches restent distincts.
    apostrophe_variants = {
        "\u2018": "'",
        "\u2019": "'",
        "\u02bc": "'",
        "\u201c": '"',
        "\u201d": '"',
    }

    for original, replacement in apostrophe_variants.items():
        normalized = normalized.replace(original, replacement)

    # Un espace insécable se comporte autrement qu'une espace ordinaire pour
    # certains traitements ; on la convertit donc explicitement.
    return normalized.replace("\u00a0", " ")


def html_to_text(text: str) -> str:
    """
    Extrait le texte lisible d'une chaîne contenant éventuellement du HTML.

    Les balises de bloc définies dans :data:`BLOCK_TAGS` deviennent des
    séparateurs de ligne. Cela aide à distinguer les éléments de liste et les
    sections d'une offre ou d'un CV après l'extraction.

    Paramètres :
        text: Texte pouvant contenir du balisage HTML.

    Renvoie :
        Texte extrait sans les balises HTML, avec des séparateurs entre blocs.
    """
    parser = _HTMLTextParser()
    # feed analyse le contenu ; close finalise l'analyseur et traite tout texte
    # restant éventuellement mis en attente.
    parser.feed(text)
    parser.close()

    return parser.get_text()


def remove_contact_information(text: str) -> str:
    """
    Retire les URL, adresses électroniques et numéros de téléphone du texte.

    Paramètres :
        text: Texte dont les coordonnées doivent être retirées.

    Renvoie :
        Texte dans lequel les coordonnées reconnues sont remplacées par des
        espaces.
    """
    # Chaque motif est remplacé par une espace plutôt que par une chaîne vide,
    # pour éviter de fusionner les mots qui entouraient l'information retirée.
    text = URL_PATTERN.sub(" ", text)
    text = EMAIL_PATTERN.sub(" ", text)
    text = PHONE_PATTERN.sub(" ", text)

    return text


def normalize_whitespace(text: str) -> str:
    """
    Réduit les espaces superflues tout en conservant les lignes non vides.

    Les suites d'espaces et de tabulations deviennent une espace. Les espaces
    de début et de fin sont supprimées sur chaque ligne, puis les lignes vides
    sont écartées ; les frontières entre lignes non vides sont conservées.

    Paramètres :
        text: Texte contenant des espaces ou des retours à la ligne irréguliers.

    Renvoie :
        Texte aux espaces uniformisés, avec les limites de ligne préservées.
    """
    normalized_lines = []

    for line in text.splitlines():
        # Ne normaliser que les espaces horizontales : le découpage en lignes
        # reste ainsi indépendant et les paragraphes ne sont pas concaténés.
        normalized_line = re.sub(r"[ \t]+", " ", line).strip()

        if normalized_line:
            normalized_lines.append(normalized_line)

    return "\n".join(normalized_lines)


def clean_text(text: str) -> str:
    """
    Applique l'ensemble des étapes de nettoyage au texte fourni.

    Le traitement uniformise d'abord Unicode, extrait ensuite le texte HTML,
    retire les coordonnées détectées, puis normalise les espaces. Cet ordre
    permet notamment de nettoyer de la même façon le texte provenant du HTML
    et le texte brut.

    Les expressions techniques comme C++, C#, .NET, Node.js et CI/CD ne sont
    pas filtrées par une étape de suppression de ponctuation.

    Paramètres :
        text: Texte brut d'une offre d'emploi ou d'un CV.

    Renvoie :
        Texte nettoyé, prêt pour les étapes de prétraitement suivantes.

    Exceptions :
        TypeError : si ``text`` n'est pas une chaîne de caractères.
    """
    # Vérifier le type avant d'appeler les méthodes de chaîne rend l'erreur
    # explicite au lieu de laisser échouer une étape plus loin dans le pipeline.
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    # Éviter les étapes d'analyse pour une entrée vide ou composée d'espaces.
    if not text.strip():
        return ""

    # L'ordre est intentionnel : normaliser avant l'extraction HTML, puis retirer
    # les coordonnées du texte extrait, et enfin uniformiser ses séparateurs.
    text = normalize_unicode(text)
    text = html_to_text(text)
    text = remove_contact_information(text)
    text = normalize_whitespace(text)

    return text
