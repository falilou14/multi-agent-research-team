from multi_agent_research_team.retrieval import (
    BM25,
    PassageIndex,
    chunk_text,
    clean_page,
    rrf,
    split_sentences,
    tokenize,
)


def test_decoupe_en_phrases_y_compris_les_sauts_de_ligne():
    text = "Première phrase. Deuxième ! « Troisième ? » Quatrième\n## Titre\nSuite."

    assert split_sentences(text) == [
        "Première phrase.", "Deuxième !", "« Troisième ? »", "Quatrième", "## Titre", "Suite.",
    ]  # fmt: skip


def test_un_passage_ne_coupe_jamais_une_phrase():
    sentences = [f"Phrase numéro {i} qui parle de Mariama Bâ et de son roman." for i in range(40)]

    chunks = chunk_text(" ".join(sentences), max_chars=200)

    for chunk in chunks:
        assert len(chunk) <= 200
        # Chaque passage est fait de phrases ENTIÈRES.
        assert all(p.strip() + "." in sentences for p in chunk.split(".") if p.strip())


def test_le_fait_a_cheval_sur_une_frontiere_est_entier_dans_un_passage():
    # Le livre dans une phrase, la date dans la suivante : le cas du cours.
    filler = "Texte sans rapport avec la question posée par l'utilisateur. " * 6
    text = filler + "Mariama Bâ publie Une si longue lettre. Le roman paraît en 1979. " + filler

    chunks = chunk_text(text, max_chars=200)

    assert any("Une si longue lettre" in c and "1979" in c for c in chunks)


def test_chevauchement_chaque_passage_reprend_la_derniere_phrase_du_precedent():
    text = " ".join(f"Phrase {i} assez longue pour remplir le passage." for i in range(12))

    chunks = chunk_text(text, max_chars=150)

    for previous, current in zip(chunks, chunks[1:], strict=False):
        last_sentence = split_sentences(previous)[-1]
        assert current.startswith(last_sentence)


def test_une_phrase_geante_est_coupee_quand_meme():
    chunks = chunk_text("x" * 1200, max_chars=500)

    assert [len(c) for c in chunks] == [500, 500, 200]


def test_texte_vide():
    assert chunk_text("") == []


def test_nettoyage_garde_le_texte_des_liens_et_jette_les_urls():
    # Format réel du raw_content Tavily (Wikipédia, 19 nov.).
    raw = '| Lieu | [Dakar](https://fr.wikipedia.org/wiki/Dakar "Dakar") | ![logo](https://x.org/a.png)'

    assert clean_page(raw) == "| Lieu | Dakar | logo"


# Comme une vraie page sur le livre : le titre revient PARTOUT. L'IDF est
# relatif à la collection -- dans un corpus où le titre n'apparaît qu'une
# fois, "une si longue" serait aussi rare que "1979" (1er essai de ce test).
PASSAGES = [
    "Une si longue lettre est un roman épistolaire en français.",
    "Dans Une si longue lettre, Ramatoulaye écrit à son amie en exil.",
    "Le roman de Mariama Bâ paraît en 1979 aux Nouvelles Éditions africaines.",
    "Une si longue lettre est traduit en anglais sous le titre So Long a Letter.",
    "Une si longue lettre est étudiée en classe au Sénégal.",
]


def test_un_mot_rare_pese_plus_qu_un_mot_present_partout():
    bm25 = BM25(PASSAGES)

    assert bm25.idf["1979"] > bm25.idf["lettre"] > bm25.idf["en"]


def test_bm25_retrouve_le_passage_de_la_date():
    bm25 = BM25(PASSAGES)

    assert bm25.rank("Mariama Bâ publie Une si longue lettre en 1979")[0] == 2


def test_accents_et_majuscules_sont_ignores():
    assert tokenize("Mariama BÂ, Sénégal") == ["mariama", "ba", "senegal"]
    assert BM25(PASSAGES).rank("mariama ba")[0] == 2


def test_aucun_mot_commun_aucun_resultat():
    # La limite de BM25 : une traduction n'a aucun mot commun avec l'original.
    assert BM25(["Une si longue lettre"]).rank("So Long a Letter") == []


def test_rrf_le_consensus_bat_l_enthousiasme():
    # X : 1er pour BM25, 50e pour les embeddings. Y : 3e et 4e (question du cours).
    x, y = 100, 200
    by_words = [x, 1, y] + list(range(2, 60))
    by_meaning = list(range(2, 5)) + [y] + list(range(5, 50)) + [x]

    assert by_words.index(x) == 0 and by_meaning.index(x) == 49
    assert by_words.index(y) == 2 and by_meaning.index(y) == 3
    fused = rrf([by_words, by_meaning])
    assert fused.index(y) < fused.index(x)


def fake_embedder(meanings):
    """Faux modèle : chaque texte est rattaché à un 'sens' (axe), sans réseau."""
    import numpy as np

    axes = sorted(set(meanings.values()))

    def embed(texts):
        vectors = np.zeros((len(texts), len(axes)))
        for row, text in enumerate(texts):
            vectors[row, axes.index(meanings[text])] = 1.0
        return vectors

    return embed


def test_l_hybride_remonte_dans_le_top_k_une_preuve_dans_une_autre_langue():
    # Le cas DIFFICILE : aucun chiffre ni nom propre en commun. (Avec "1979"
    # dans l'affirmation, BM25 trouvait déjà la preuve : un chiffre est rare
    # -- IDF élevé -- et identique dans toutes les langues. 2e essai du test.)
    # Sans "à" : sans accent il devient "a", l'article anglais -- un faux ami
    # créé par notre normalisation (3e essai du test). Sans gravité ("a" est
    # partout, IDF quasi nul), mais il faussait la démonstration.
    proof = "Le roman prend la forme d'une lettre écrite pour une amie."
    distractors = [
        "The novel was first studied in many schools.",
        "The novel was adapted for the screen.",
        "The book is often written about in reviews.",
        "The novel is a classic of the literature of the region.",
        "The author was a teacher before writing the book.",
        "The book was the first winner of the award.",
    ]
    passages = distractors + [proof]
    claim = "The book is written as a letter to a friend."
    meanings = {p: "autre" for p in distractors} | {proof: "forme", claim: "forme"}
    index = PassageIndex(passages, fake_embedder(meanings))

    # BM25 seul : aucun mot commun, la preuve n'est même pas classée.
    assert len(passages) - 1 not in index.bm25.rank(claim)
    # Avec le sens, elle entre dans les passages montrés au Vérificateur
    # grâce à la place réservée au n°1 de chaque chercheur. (RRF seul la
    # perdait contre 4 passages anglais vus par les deux chercheurs.)
    assert proof in index.search(claim)


def test_index_vide():
    assert PassageIndex([], fake_embedder({})).search("q") == []


def test_le_numero_un_de_chaque_chercheur_a_une_place_reservee():
    passages = [f"The book chapter {i} is about the novel." for i in range(10)]
    passages.append("Texte en français sans aucun mot commun.")
    meanings = {p: "autre" for p in passages[:-1]} | {passages[-1]: "x", "q x": "x"}
    meanings["The book novel"] = "x"
    index = PassageIndex(passages, fake_embedder(meanings))

    found = index.search("The book novel", top_k=2)

    assert passages[-1] in found  # n°1 du sens, invisible pour les mots
    assert found[0] == passages[index.bm25.rank("The book novel")[0]]  # n°1 des mots
