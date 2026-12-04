
from pydoc import text

from extraction.skill_extractor import extract_skills
from extraction.reference_loader import load_skill_references
from extraction.candidate_generation import generate_candidate_ngrams
from preprocessing.tokenization import load_nlp

def test_extract_skills_with_empty_text():
    references = load_skill_references("data/skills_test.csv")

    results = extract_skills(
        text="",
        language="fr",
        references=references,
    )

    assert results == []


def test_extract_multiple_skills():
    """Vérifie la détection de plusieurs compétences."""

    references = load_skill_references("data/skills_test.csv")

    text = (
        "Nous recherchons un Data Analyst maîtrisant Python, SQL, "
        "Power BI, Microsoft Excel et Pandas. "
        "Le candidat doit avoir des compétences en analyse de données "
        "et en visualisation des données."
    )


    nlp = load_nlp("fr")
    doc = nlp(text)

    print("\nAnalyse grammaticale des termes :")

    for token in doc:
        if token.text.casefold() in {"sql", "python", "pandas"}:
            print(
            f"Terme : {token.text} | "
            f"POS : {token.pos_} | "
            f"Lemme : {token.lemma_} | "
            f"Stop word : {token.is_stop}"
        )

    candidates = generate_candidate_ngrams(text, "fr")

    print("\nCandidats générés :")

    for candidate in candidates:
       print(candidate.text)

    print("\nSQL est-il généré ?")
    print(any(candidate.text.casefold() == "sql" for candidate in candidates))

    results = extract_skills(
        text=text,
        language="fr",
        references=references,
        threshold=0.75,
    )

    detected_skill_ids = {result.skill_id for result in results}

    expected_skill_ids = {
        "SK003",
        "SK004",
        "SK009",
        "SK011",
        "SK012",
    }

    print("\nToutes les compétences détectées :")

    for result in results:
        print(
            f"{result.skill_id} | "
            f"{result.canonical_label} | "
            f"{result.candidate} | "
            f"{result.similarity:.3f}"
        )

    print("\nIdentifiants détectés :", sorted(detected_skill_ids))
    print("Identifiants attendus :", sorted(expected_skill_ids))
    print(
        "Identifiants manquants :",
        sorted(expected_skill_ids - detected_skill_ids),
    )

    assert expected_skill_ids.issubset(detected_skill_ids)
