
"""Outils pour détecter les sections d'un CV."""

from preprocessing.section_detection import normalize_header


# Chaque catégorie regroupe les titres possibles en français et en anglais.
CV_SECTION_ALIASES: dict[str, set[str]] = {
    "skills": {
        "competences",
        "competences techniques",
        "competences informatiques",
        "savoir faire",
        "skills",
        "technical skills",
        "core skills",
        "key skills",
    },
    "experience": {
        "experience",
        "experiences",
        "experience professionnelle",
        "experiences professionnelles",
        "parcours professionnel",
        "work experience",
        "professional experience",
        "employment history",
    },
    "education": {
        "formation",
        "formations",
        "formation academique",
        "parcours academique",
        "etudes",
        "education",
        "academic background",
        "education and training",
    },
    "projects": {
        "projets",
        "projets personnels",
        "projets academiques",
        "realisations",
        "projects",
        "personal projects",
        "academic projects",
    },
    "languages": {
        "langues",
        "langues parlees",
        "competences linguistiques",
        "languages",
        "spoken languages",
        "language skills",
    },
}

# Catégorie utilisée avant le premier titre reconnu, ou si aucun n'est trouvé.
DEFAULT_CV_SECTION = "other"


def identify_cv_section(header: str) -> str | None:
    """
    Identifie la catégorie d'une section de CV à partir de son titre.

    Paramètres :
        header: Titre d'origine de la section.

    Renvoie :
        Nom canonique de la catégorie, ou ``None`` si le titre est inconnu.
    """
    normalized_header = normalize_header(header)

    for section_name, aliases in CV_SECTION_ALIASES.items():
        # Appliquer la même normalisation au titre et aux alias permet de les
        # comparer sans tenir compte des accents ni des différences de casse.
        normalized_aliases = {
            normalize_header(alias) for alias in aliases
        }

        if normalized_header in normalized_aliases:
            return section_name

    return None


def detect_cv_sections(text: str) -> dict[str, str]:
    """
    Sépare le texte d'un CV en sections reconnues.

    Le texte avant le premier titre reconnu est placé dans « other ». Un titre
    inconnu est conservé comme texte dans la section courante.

    Les sections répétées sont regroupées en conservant l'ordre de leurs lignes.

    Paramètres :
        text: Texte nettoyé du CV.

    Renvoie :
        Dictionnaire associant chaque catégorie reconnue à son contenu.

    Exceptions :
        TypeError : si ``text`` n'est pas une chaîne de caractères.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    if not text.strip():
        return {}

    sections: dict[str, list[str]] = {}
    current_section = DEFAULT_CV_SECTION
    recognized_heading = False

    # L'analyse ligne par ligne maintient la catégorie à laquelle rattacher
    # chaque texte jusqu'à la rencontre d'un nouveau titre connu.
    for line in text.splitlines():
        stripped_line = line.strip()

        if not stripped_line:
            continue

        detected_section = identify_cv_section(stripped_line)

        if detected_section is not None:
            # Le titre reconnu devient la section courante et n'est pas inclus
            # dans son contenu.
            current_section = detected_section
            recognized_heading = True
            sections.setdefault(current_section, [])
            continue

        sections.setdefault(current_section, []).append(stripped_line)

    if not recognized_heading:
        # Sans titre connu, aucun découpage fiable n'est possible : préserver
        # l'intégralité du CV dans la catégorie générique « other ».
        return {DEFAULT_CV_SECTION: text.strip()}

    # Réunir les lignes accumulées sous une même catégorie ; les sections sans
    # contenu (par exemple un titre suivi directement d'un autre titre) sont
    # ignorées.
    return {
        section_name: "\n".join(content)
        for section_name, content in sections.items()
        if content
    }
