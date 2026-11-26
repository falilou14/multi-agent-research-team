from fakes import ALLOW, BrokenModel, FakeSearch, fake_model, search_call, verdict_call
from langchain_core.messages import AIMessage

from multi_agent_research_team.research_agent import build_research_agent
from multi_agent_research_team.state import Verdict
from multi_agent_research_team.team import (
    extract_cited_urls,
    foreign_script_words,
    make_research_node,
    make_verifier_node,
    make_writer_node,
)
from multi_agent_research_team.tools import make_search_tool

SRC_A = {"url": "https://a.com", "title": "A", "content": "fait A"}


def test_le_noeud_recherche_ne_verse_au_dossier_que_notes_et_sources():
    llm = fake_model([search_call("q1", "c1"), AIMessage("- fait A [https://a.com]")])
    agent = build_research_agent(llm, [make_search_tool(FakeSearch({"q1": [SRC_A]}))])
    research = make_research_node(agent)

    update = research({"question": "question ?"})

    # Ni messages, ni tool calls : seulement le produit fini.
    assert update == {"notes": "- fait A [https://a.com]", "sources": [SRC_A], "searches": 1}


def test_le_redacteur_ne_voit_que_question_et_notes_et_ecrit_le_rapport():
    llm = fake_model([AIMessage("# Rapport\nFait A [https://a.com]")])
    writer = make_writer_node(llm)

    raw_source = {"url": "https://a.com", "title": "A", "content": "TEXTE BRUT DE LA PAGE"}

    update = writer(
        {"question": "question ?", "notes": "- fait A [https://a.com]", "sources": [raw_source]}
    )

    assert update == {"report": "# Rapport\nFait A [https://a.com]", "revisions": 0}
    seen = llm.inputs[0][-1].content  # le message envoyé à Gemini
    assert "question ?" in seen
    assert "- fait A [https://a.com]" in seen
    assert "TEXTE BRUT DE LA PAGE" not in seen  # les sources brutes ne lui sont pas montrées


SOURCES = [
    {"url": "https://a.com", "title": "A", "content": "LangGraph a été créé en 2023."},
    {"url": "https://b.com", "title": "B", "content": "Texte de B, jamais cité."},
]


def test_extraction_des_urls_citees():
    report = "Fait 1 [https://a.com]. Fait 2 [https://a.com, https://b.com/page]."

    assert extract_cited_urls(report) == {"https://a.com", "https://b.com/page"}


def test_niveau1_une_url_inventee_est_rejetee_sans_appeler_le_llm():
    llm = fake_model([])  # aucune réponse scriptée : un appel ferait échouer le test
    verifier = make_verifier_node(llm)

    update = verifier({"report": "Fait [https://inventee.com]", "sources": SOURCES})

    assert update["verdict"].approved is False
    assert "https://inventee.com" in update["verdict"].unsupported_claims[0]
    assert llm.calls == []


def test_sans_citation_un_aveu_d_ignorance_est_accepte():
    # Fausse alarme mesurée le 2 nov : "rien trouvé" était rejeté faute d'URL.
    llm = fake_model([verdict_call(True)])
    verifier = make_verifier_node(llm)

    update = verifier({"report": "Les notes ne permettent pas de répondre.", "sources": SOURCES})

    assert update["verdict"].approved is True
    seen = llm.inputs[0]
    assert "ne cite AUCUNE source" in seen[0].content  # consigne dédiée, pas VERIFIER_PROMPT
    assert "Texte de B" not in seen[-1].content  # rien à comparer : sources non envoyées


def test_sans_citation_un_fait_nu_reste_rejete():
    claim = "Zorblax a fait 12 millions d'euros en 2025."
    verifier = make_verifier_node(fake_model([verdict_call(False, [claim])]))

    update = verifier({"report": claim, "sources": SOURCES})

    assert update["verdict"] == Verdict(approved=False, unsupported_claims=[claim])


def test_zero_source_reponse_fixe_sans_redacteur_ni_verificateur():
    from multi_agent_research_team.team import NO_SOURCES_REPORT, build_team

    research_llm = fake_model([search_call("q1", "c1"), AIMessage("Rien trouvé.")])
    research_agent = build_research_agent(research_llm, [make_search_tool(FakeSearch({}))])
    team_llm = fake_model([ALLOW])  # un appel au Rédacteur ou au Vérificateur ferait échouer
    team = build_team(research_agent, team_llm)

    steps = list(team.stream({"question": "q"}, stream_mode="updates"))
    final = {}
    for step in steps:
        for update in step.values():
            final.update(update or {})

    trajectory = [node for step in steps for node in step if node != "supervisor"]
    assert trajectory == ["guard", "research", "no_sources"]
    assert final["report"] == NO_SOURCES_REPORT
    assert final["verdict"].approved is True
    assert len(team_llm.calls) == 1  # le Gardien seulement


def test_niveau2_le_llm_juge_avec_le_texte_complet_des_seules_sources_citees():
    claim = "LangGraph a été créé en 2024 [https://a.com]"
    llm = fake_model([verdict_call(False, [claim])])
    verifier = make_verifier_node(llm)

    update = verifier({"report": claim, "sources": SOURCES})

    assert update["verdict"] == Verdict(approved=False, unsupported_claims=[claim])
    seen = llm.inputs[0][-1].content
    assert "LangGraph a été créé en 2023." in seen  # texte complet de la source citée
    assert "Texte de B" not in seen  # source non citée : pas envoyée


REJECTED = Verdict(approved=False, unsupported_claims=["affirmation fausse"])


def dossier(**tabs):
    # guard="allowed" : le Gardien est déjà passé (testé à part, test_guard.py).
    return {"question": "q", "guard": "allowed", **tabs}


def test_route_suit_les_onglets_remplis():
    from langgraph.graph import END

    from multi_agent_research_team.team import route

    assert route(dossier()) == "research"
    assert route(dossier(notes="n", sources=[])) == "no_sources"
    assert route(dossier(notes="n", sources=[SRC_A])) == "writer"
    assert route(dossier(notes="n", sources=[SRC_A], report="r")) == "verifier"
    approved = Verdict(approved=True)
    assert route(dossier(notes="n", sources=[SRC_A], report="r", verdict=approved)) == END


def test_route_rejet_avec_budget_renvoie_au_redacteur():
    from multi_agent_research_team.team import route

    state = dossier(notes="n", sources=[SRC_A], report="r", verdict=REJECTED, revisions=0)

    assert route(state) == "writer"


def test_route_verdict_efface_apres_reecriture_renvoie_au_verificateur():
    from multi_agent_research_team.team import route

    # Après réécriture, le Rédacteur a vidé l'onglet verdict (None) :
    # le NOUVEAU rapport doit être vérifié.
    state = dossier(notes="n", sources=[SRC_A], report="r v2", verdict=None, revisions=1)

    assert route(state) == "verifier"


def test_route_rejet_budget_epuise_termine_quand_meme():
    from langgraph.graph import END

    from multi_agent_research_team.team import MAX_REVISIONS, route

    state = dossier(
        notes="n", sources=[SRC_A], report="r", verdict=REJECTED, revisions=MAX_REVISIONS
    )

    assert route(state) == END


def test_equipe_complete_trajectoire_et_dossier_final():
    from multi_agent_research_team.team import build_team

    research_llm = fake_model([search_call("q1", "c1"), AIMessage("- fait A [https://a.com]")])
    research_agent = build_research_agent(
        research_llm, [make_search_tool(FakeSearch({"q1": [SRC_A]}))]
    )
    team_llm = fake_model(
        [ALLOW, AIMessage("# Rapport\nFait A [https://a.com]"), verdict_call(True)]
    )
    team = build_team(research_agent, team_llm)

    steps = list(team.stream({"question": "question ?"}, stream_mode="updates"))
    trajectory = [node for step in steps for node in step]

    assert trajectory == [
        "supervisor", "guard",
        "supervisor", "research",
        "supervisor", "writer",
        "supervisor", "verifier",
        "supervisor",
    ]  # fmt: skip

    final = {k: v for step in steps for update in step.values() for k, v in (update or {}).items()}
    assert final["notes"] == "- fait A [https://a.com]"
    assert final["sources"] == [SRC_A]
    assert final["report"] == "# Rapport\nFait A [https://a.com]"
    assert final["verdict"] == Verdict(approved=True)


def test_premiere_redaction_initialise_le_compteur_sans_toucher_au_verdict():
    writer = make_writer_node(fake_model([AIMessage("rapport v1")]))

    update = writer(dossier(notes="- fait A [https://a.com]", sources=[SRC_A]))

    assert update == {"report": "rapport v1", "revisions": 0}


def test_reecriture_recoit_les_reproches_efface_le_verdict_et_compte():
    llm = fake_model([AIMessage("rapport v2")])
    writer = make_writer_node(llm)

    update = writer(
        dossier(notes="- fait A [https://a.com]", sources=[SRC_A], report="rapport v1",
                verdict=REJECTED, revisions=0)
    )  # fmt: skip

    assert update == {"report": "rapport v2", "verdict": None, "revisions": 1}
    seen = llm.inputs[0][-1].content
    assert "rapport v1" in seen  # son ancien rapport
    assert "affirmation fausse" in seen  # les reproches du Vérificateur
    # Lève la contradiction vue en trace (Ch.4) : "utilise les notes" vs
    # "cette phrase des notes n'est pas appuyée" -> le Rédacteur gardait la phrase.
    assert "même si elle figure dans les notes" in seen
    # Vu en réel (Ch.6) : le rapport racontait le rejet au lecteur final.
    assert "ne mentionne jamais la correction" in seen
    # Mesuré le 26 nov. : "supprime l'affirmation" effaçait la partie JUSTE
    # de la phrase (1921 parti avec "remis en 1922"). On retire ce qui manque.
    assert "retire SEULEMENT ce qui manque" in seen
    assert "texte complet" not in seen  # faux depuis le Ch.7 : il lit des passages


def test_le_verificateur_doit_dire_ce_qui_manque():
    # Sans ça, le Rédacteur reçoit la phrase entière et devine quelle partie retirer.
    from multi_agent_research_team.team import VERIFIER_PROMPT

    assert "— manque :" in VERIFIER_PROMPT
    assert "— manque :" in Verdict.model_fields["unsupported_claims"].description


def run_team(team_responses):
    from multi_agent_research_team.team import build_team

    research_llm = fake_model([search_call("q1", "c1"), AIMessage("- fait A [https://a.com]")])
    research_agent = build_research_agent(
        research_llm, [make_search_tool(FakeSearch({"q1": [SRC_A]}))]
    )
    team = build_team(research_agent, fake_model([ALLOW, *team_responses]))
    steps = list(team.stream({"question": "question ?"}, stream_mode="updates"))
    trajectory = [node for step in steps for node in step if node != "supervisor"]
    final = {k: v for step in steps for update in step.values() for k, v in (update or {}).items()}
    return trajectory, final


def test_boucle_rejete_une_fois_puis_approuve():
    trajectory, final = run_team(
        [
            AIMessage("v1 [https://a.com]"), verdict_call(False, ["v1 fausse"]),
            AIMessage("v2 [https://a.com]"), verdict_call(True),
        ]
    )  # fmt: skip

    assert trajectory == ["guard", "research", "writer", "verifier", "writer", "verifier"]
    assert final["report"] == "v2 [https://a.com]"
    assert final["verdict"] == Verdict(approved=True)
    assert final["revisions"] == 1


def test_boucle_toujours_rejete_s_arrete_au_budget_avec_verdict_negatif():
    from multi_agent_research_team.team import MAX_REVISIONS

    responses = []
    for i in range(MAX_REVISIONS + 1):
        responses += [AIMessage(f"v{i + 1} [https://a.com]"), verdict_call(False, ["fausse"])]
    trajectory, final = run_team(responses)

    # 1 rédaction + MAX_REVISIONS réécritures, CHACUNE vérifiée.
    assert trajectory == ["guard", "research"] + ["writer", "verifier"] * (MAX_REVISIONS + 1)
    assert final["revisions"] == MAX_REVISIONS
    # Le rapport livré est le dernier, avec SON verdict (pas un verdict périmé).
    assert final["report"] == f"v{MAX_REVISIONS + 1} [https://a.com]"
    assert final["verdict"].approved is False


def test_filet_global_arrete_un_superviseur_bugge(monkeypatch):
    import itertools

    import pytest
    from langgraph.errors import GraphRecursionError

    from multi_agent_research_team import team as team_module

    # Bug simulé : un superviseur qui renvoie TOUJOURS au Rédacteur.
    monkeypatch.setattr(team_module, "route", lambda state: "writer")
    llm = fake_model(itertools.repeat(AIMessage("rapport")))  # réponses infinies
    team = team_module.build_team(build_research_agent(llm, []), llm)

    with pytest.raises(GraphRecursionError):
        team.invoke(dossier(notes="n", sources=[SRC_A]))
    # Arrêté par le filet après ~RECURSION_LIMIT étapes, pas 10 007.
    assert len(llm.calls) <= team_module.RECURSION_LIMIT


def test_verificateur_en_panne_livre_un_rapport_non_verifie_sans_planter():
    verifier = make_verifier_node(BrokenModel(TimeoutError("504 DEADLINE_EXCEEDED")))

    update = verifier({"report": "Fait [https://a.com]", "sources": SOURCES})

    assert "TimeoutError" in update["verification_error"]
    # Un verdict est quand même écrit (sinon le superviseur rappellerait le
    # Vérificateur en boucle), mais SANS reproches : rien n'a été vérifié.
    assert update["verdict"] == Verdict(approved=False, unsupported_claims=[])


def test_route_une_panne_de_verification_termine_sans_reecrire():
    from langgraph.graph import END

    from multi_agent_research_team.team import route

    state = dossier(notes="n", sources=[SRC_A], report="r", verdict=Verdict(approved=False),
                    revisions=0, verification_error="TimeoutError: 504")  # fmt: skip

    # Il reste du budget, mais réécrire ne corrigerait pas une panne réseau.
    assert route(state) == END


def test_extraction_garde_les_apostrophes_des_urls_wikipedia_fr():
    # Régression (16 nov) : coupées à l'apostrophe, ces vraies URL passaient
    # pour inventées et la boucle de correction effaçait la bonne réponse.
    report = (
        "Dembélé [https://fr.wikipedia.org/wiki/Ballon_d'or_2025]. "
        "CAN [https://fr.wikipedia.org/wiki/Coupe_d'Afrique_des_nations_de_football]."
    )

    assert extract_cited_urls(report) == {
        "https://fr.wikipedia.org/wiki/Ballon_d'or_2025",
        "https://fr.wikipedia.org/wiki/Coupe_d'Afrique_des_nations_de_football",
    }


def test_extraction_retire_l_apostrophe_de_fermeture():
    assert extract_cited_urls("Voir 'https://a.com'.") == {"https://a.com"}


def test_une_vraie_url_a_apostrophe_n_est_pas_prise_pour_inventee():
    url = "https://fr.wikipedia.org/wiki/Ballon_d'or_2025"
    source = {"url": url, "title": "Ballon d'or", "content": "Dembélé a gagné."}
    llm = fake_model([verdict_call(True)])

    update = make_verifier_node(llm)({"report": f"Dembélé [{url}]", "sources": [source]})

    assert update["verdict"].approved is True  # passe le niveau 1, jugé au niveau 2
    assert len(llm.calls) == 1


def test_extraction_garde_parentheses_et_virgules_des_urls_wikipedia():
    # Régression (17 nov), même famille que l'apostrophe : la parenthèse
    # coupait l'URL d'homonymie en ".../Michael_Jackson_".
    jackson = "https://en.wikipedia.org/wiki/Michael_Jackson_(baseball_player)"
    texas = "https://en.wikipedia.org/wiki/Paris,_Texas"

    assert extract_cited_urls(f"Joueur [{jackson}]. Ville [{texas}].") == {jackson, texas}


def test_extraction_retire_la_ponctuation_de_la_phrase():
    report = "(voir https://a.com) et [https://b.com, https://c.com/x_(y)]."

    assert extract_cited_urls(report) == {"https://a.com", "https://b.com", "https://c.com/x_(y)"}


def test_un_mot_d_un_autre_alphabet_est_detecte():
    # Cas réel (Ch.6) : "histoire" écrit en arabe dans un titre français.
    report = "# La capitale de l'Australie et son تاريخ\nCanberra [https://a.com]."
    assert foreign_script_words(report, "Quelle est la capitale ?") == ["تاريخ"]


def test_le_francais_typographique_n_est_pas_signale():
    report = "L’œuvre « déjà » célèbre, naïveté, Dembélé, Ñ, ʼapostrophe [https://a.com]."
    assert foreign_script_words(report, "question ?") == []


def test_un_alphabet_present_dans_les_notes_est_autorise():
    # Un nom arabe cité par une source ne doit pas être puni.
    report = "Le mot تاريخ signifie histoire [https://a.com]."
    assert foreign_script_words(report, "notes : تاريخ = histoire") == []


def test_niveau1_un_mot_etranger_est_rejete_sans_appeler_le_llm():
    llm = fake_model([])  # un appel ferait échouer le test
    verifier = make_verifier_node(llm)

    update = verifier(
        {"question": "Capitale ?", "notes": "- Canberra", "sources": SOURCES,
         "report": "# Canberra et son تاريخ\nCanberra [https://a.com]"}
    )  # fmt: skip

    assert update["verdict"].approved is False
    assert "تاريخ" in update["verdict"].unsupported_claims[0]
    assert llm.calls == []


# --- Ch.7 : le Vérificateur juge sur des passages de la page ENTIÈRE ---

FILLER = "Phrase de remplissage sans rapport avec la question posée. " * 40


def test_le_verificateur_voit_un_fait_situe_loin_dans_la_page():
    # Le cas des réécritures destructrices : le fait n'est PAS dans l'extrait.
    source = {
        "url": "https://a.com",
        "title": "A",
        "content": "Extrait : Une si longue lettre est un roman.",
        "page": FILLER + "Le roman de Mariama Bâ paraît en 1979 à Dakar. " + FILLER,
    }
    llm = fake_model([verdict_call(True)])

    make_verifier_node(llm)({"report": "Paru en 1979 [https://a.com].", "sources": [source]})

    seen = llm.inputs[0][-1].content
    assert "paraît en 1979" in seen  # retrouvé dans la page entière
    assert "texte complet" not in llm.inputs[0][0].content  # fin de la consigne mensongère


def test_le_verificateur_garde_les_passages_montres_au_juge():
    source = {"url": "https://a.com", "title": "A", "content": "", "page": "Paru en 1979 à Dakar."}
    llm = fake_model([verdict_call(False, ["Paru en 1979"])])

    state = {"report": "Paru en 1979 [https://a.com].", "sources": [source]}

    update = make_verifier_node(llm)(state)

    assert update["evidence"] in llm.inputs[0][-1].content  # exactement ce que le juge a lu
    assert "Paru en 1979 à Dakar." in update["evidence"]


def test_chaque_phrase_recoit_les_passages_de_SES_pages_citees():
    pages = [
        {"url": "https://a.com", "title": "A", "content": "", "page": "Senghor fut président."},
        {"url": "https://b.com", "title": "B", "content": "", "page": "Le Kilimandjaro culmine."},
    ]
    llm = fake_model([verdict_call(True)])
    report = "Senghor fut président [https://a.com].\nLe Kilimandjaro culmine [https://b.com]."

    make_verifier_node(llm)({"report": report, "sources": pages})

    seen = llm.inputs[0][-1].content
    senghor, kilimandjaro = seen.split("Phrase : ")[1:]
    assert "Senghor fut président." in senghor and "Kilimandjaro" not in senghor
    assert "Le Kilimandjaro culmine." in kilimandjaro and "Senghor fut" not in kilimandjaro


def test_une_reecriture_ne_recalcule_pas_les_vecteurs_des_memes_pages():
    calls = []

    def counting_embedder(texts):
        import numpy as np

        calls.append(len(texts))
        return np.ones((len(texts), 2)) / np.sqrt(2)

    source = {"url": "https://a.com", "title": "A", "content": "", "page": "Fait A. Fait B."}
    verifier = make_verifier_node(fake_model([verdict_call(False, ["x"]), verdict_call(True)]),
                                  counting_embedder)  # fmt: skip

    verifier({"report": "Fait A [https://a.com].", "sources": [source]})
    verifier({"report": "Fait B [https://a.com].", "sources": [source]})  # après réécriture

    # 1 calcul pour les passages de la page, puis 1 par requête (2 phrases).
    assert calls == [1, 1, 1]
