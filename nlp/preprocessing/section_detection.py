
"""Outils de détection des sections des offres d'emploi SkillGap TN."""

import re
import unicodedata


# Catégories canoniques et variantes françaises ou anglaises de leurs titres.
SECTION_ALIASES: dict[str, set[str]] = {
    "company": {
        "presentation de l'entreprise",
        "a propos de l'entreprise",
        "a propos de nous",
        "qui sommes nous",
        "about us",
        "about the company",
        "company presentation",
        "company overview",
    },
    "missions": {
        "missions",
        "responsabilites",
        "responsabilites principales",
        "vos missions",
        "votre mission",
        "role",
        "job responsibilities",
        "responsibilities",
        "main responsibilities",
        "duties",
        "your role",
    },
    "required_profile": {
        "profil recherche",
        "profil requis",
        "profil souhaite",
        "profil",
        "votre profil",
        "requirements",
        "required profile",
        "candidate profile",
        "your profile",
        "qualifications",
    },
    "required_skills": {
        "competences requises",
        "competences techniques",
        "competences",
        "connaissances requises",
        "competences attendues",
        "technical skills",
        "required skills",
        "skills",
        "technical requirements",
        "must have skills",
    },
    "benefits": {
        "avantages",
        "ce que nous offrons",
        "nous offrons",
        "notre offre",
        "benefits",
        "what we offer",
        "we offer",
        "perks",
    },
}

DEFAULT_SECTION = "description"


def normalize_header(header: str) -> str:
    """
    Normalise un titre de section pour faciliter sa comparaison aux alias.

    Paramètres :
        header: Titre de section d'origine.

    Renvoie :
        Titre normalisé, prêt à être comparé aux variantes connues.
    """
    # La décomposition NFKD sépare les lettres de leurs accents ; les marques
    # diacritiques sont ensuite retirées pour rapprocher, par exemple, « rôle »
    # de l'alias « role ».
    normalized = unicodedata.normalize("NFKD", header)
    normalized = "".join(
        char for char in normalized
        if not unicodedata.combining(char)
    )

    # Uniformiser la casse, les espaces et la ponctuation finale évite que des
    # différences de présentation empêchent la reconnaissance d'un titre.
    normalized = normalized.lower().strip()
    normalized = re.sub(r"[:\-–—]+$", "", normalized.strip())
    normalized = re.sub(r"\s+", " ", normalized)

    return normalized.strip()


def identify_section(header: str) -> str | None:
    """
    Identifie la catégorie canonique correspondant à un titre de section.

    Paramètres :
        header: Ligne susceptible de constituer un titre de section.

    Renvoie :
        Nom canonique de la section si un alias correspond, sinon ``None``.
    """
    normalized_header = normalize_header(header)

    for section_name, aliases in SECTION_ALIASES.items():
        # Normaliser les alias avec la même règle que le titre pour que la
        # comparaison porte sur des formes équivalentes.
        normalized_aliases = {
            normalize_header(alias) for alias in aliases
        }

        if normalized_header in normalized_aliases:
            return section_name

    return None


def detect_sections(text: str) -> dict[str, str]:
    """
    Sépare une offre d'emploi en sections à partir de ses titres reconnus.

    Chaque titre reconnu ouvre une nouvelle section. Le texte précédant le
    premier titre reconnu est associé à la catégorie « description ». Les
    sections répétées sont regroupées dans leur ordre d'apparition.

    Si aucun titre n'est reconnu, tout le texte est renvoyé dans une seule
    section « description ».

    Paramètres :
        text: Description d'emploi nettoyée.

    Renvoie :
        Dictionnaire associant chaque nom canonique de section à son contenu.

    Exceptions :
        TypeError : si ``text`` n'est pas une chaîne de caractères.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    if not text.strip():
        return {}

    sections: dict[str, list[str]] = {}
    current_section = DEFAULT_SECTION
    recognized_heading = False

    # Le traitement ligne par ligne permet de reconnaître les titres sans
    # modifier leur contenu ni l'ordre des éléments de l'offre.
    for line in text.splitlines():
        stripped_line = line.strip()

        if not stripped_line:
            continue

        detected_section = identify_section(stripped_line)

        if detected_section is not None:
            # Le titre sert de séparateur et n'est pas ajouté au contenu de la
            # section ; les occurrences répétées réutilisent la même entrée.
            current_section = detected_section
            recognized_heading = True
            sections.setdefault(current_section, [])
            continue

        sections.setdefault(current_section, []).append(stripped_line)

    if not recognized_heading:
        # Préserver le texte complet quand aucune heuristique de titre ne
        # permet de le répartir de façon fiable.
        return {
            DEFAULT_SECTION: text.strip()
        }

    # Les listes accumulées regroupent les sections répétées en conservant
    # l'ordre des lignes ; les sections sans contenu sont omises.
    return {
        section_name: "\n".join(content)
        for section_name, content in sections.items()
        if content
    }
