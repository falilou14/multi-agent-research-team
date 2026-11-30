"""Client ET serveur MCP de recherche, par le vrai protocole, sans réseau."""

import pytest

from multi_agent_research_team.search_server import create_search_server, main
from multi_agent_research_team.tools import make_search_tool, mcp_backend

SOURCE = {"url": "https://a.com", "title": "A", "content": "extrait", "page": "PAGE ENTIÈRE"}


@pytest.fixture
def connect():
    opened = []

    def _connect(search_fn):
        search = mcp_backend(create_search_server(search_fn))
        opened.append(search)
        return search

    yield _connect
    for search in opened:
        search.close()


def test_le_client_recoit_les_sources_completes_et_garde_sa_connexion(connect):
    queries = []

    def engine(query):
        queries.append(query)
        return [SOURCE]

    search = connect(engine)

    assert search("q1") == [SOURCE]  # page entière comprise, pour le Vérificateur
    assert search("q2") == [SOURCE]
    assert queries == ["q1", "q2"]


def test_l_agent_voit_le_meme_outil_web_search_qu_avec_tavily(connect):
    tool = make_search_tool(connect(lambda q: [SOURCE]))

    message = tool.invoke(
        {"type": "tool_call", "id": "1", "name": "web_search", "args": {"query": "q"}}
    )

    assert "extrait" in message.content and "PAGE ENTIÈRE" not in message.content
    assert message.artifact == [SOURCE]


def test_une_source_sans_url_est_ecartee(connect):
    assert connect(lambda q: [SOURCE | {"url": ""}, SOURCE])("q") == [SOURCE]


def test_une_panne_du_moteur_ne_divulgue_rien_et_la_connexion_survit(connect):
    calls = []

    def engine(query):
        calls.append(query)
        if len(calls) == 1:
            raise RuntimeError("cle tvly-SECRET")
        return [SOURCE]

    search = connect(engine)

    with pytest.raises(RuntimeError) as error:
        search("q1")
    assert "SECRET" not in str(error.value)
    assert search("q2") == [SOURCE]


def test_le_serveur_refuse_de_se_lancer_lui_meme(monkeypatch):
    monkeypatch.setenv("SEARCH_BACKEND", "mcp")

    with pytest.raises(SystemExit):
        main()
