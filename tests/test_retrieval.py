from multi_agent_research_team.retrieval import chunk_text, clean_page, split_sentences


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
