"""
Le serveur MCP testé par le VRAI protocole : un client MCP du SDK se connecte
au serveur dans le même processus (découverte des outils, appel, JSON).
Fausse équipe : ni Gemini, ni réseau, ni sous-processus.
"""

from concurrent.futures import Future

import anyio
from mcp import Client

from multi_agent_research_team.mcp_server import create_server
from multi_agent_research_team.state import Verdict
from multi_agent_research_team.team import REFUSED_REPORT


class FakeTeam:
    def __init__(self, final_state=None, error=None):
        self.final_state, self.error, self.questions = final_state, error, []

    def stream(self, state, stream_mode):
        self.questions.append(state["question"])
        if self.error:
            raise self.error
        yield {"supervisor": None}
        yield {"guard": {"guard": self.final_state["guard"]}}
        yield {"verifier": self.final_state}


APPROVED = {
    "guard": "allowed",
    "sources": [
        {"url": "https://a.com", "title": " A \r\n", "content": "extrait", "page": "PAGE ENTIÈRE"}
    ],
    "report": "Senghor fut le premier président [https://a.com].",
    "verdict": Verdict(approved=True),
    "revisions": 1,
}


def with_client(team, action):
    """Ouvre un client MCP sur le serveur, exécute `action(client)`, renvoie son résultat."""

    async def main():
        async with Client(create_server(lambda: team)) as client:
            return await action(client)

    return anyio.run(main)


def test_le_client_decouvre_un_seul_outil_avec_schema_et_annotations():
    tools = with_client(FakeTeam(APPROVED), lambda c: c.list_tools()).tools

    # UN outil : l'équipe entière, impossible de sauter le Gardien ou le Vérificateur.
    assert [t.name for t in tools] == ["research"]
    tool = tools[0]
    assert tool.input_schema["required"] == ["question"]
    assert set(tool.input_schema["properties"]) == {"question"}  # pas le contexte du SDK
    assert "description" in tool.input_schema["properties"]["question"]
    assert tool.annotations.read_only_hint and tool.annotations.open_world_hint
    # La description dit au LLM du client comment présenter un rapport non vérifié.
    assert "rejected" in tool.description and "NON entièrement vérifié" in tool.description
    assert set(tool.output_schema["properties"]) == {"status", "report", "sources", "revisions"}


def test_appel_renvoie_un_resultat_structure_sans_le_texte_des_pages():
    team = FakeTeam(APPROVED)

    question = {"question": "Premier président ?"}

    result = with_client(team, lambda c: c.call_tool("research", question))

    assert team.questions == ["Premier président ?"]
    assert not result.is_error
    assert result.structured_content == {
        "status": "approved",
        "report": "Senghor fut le premier président [https://a.com].",
        "sources": [{"url": "https://a.com", "title": "A"}],  # titre nettoyé
        "revisions": 1,
    }
    # Liste blanche, comme l'API : jamais l'extrait ni la page entière.
    assert "PAGE ENTIÈRE" not in str(result) and "extrait" not in str(result)


def test_une_demande_refusee_garde_le_message_fixe_du_gardien():
    refused = {"guard": "refused", "report": REFUSED_REPORT}

    result = with_client(FakeTeam(refused), lambda c: c.call_tool("research", {"question": "x"}))

    assert result.structured_content["status"] == "refused"
    assert result.structured_content["report"] == REFUSED_REPORT
    assert result.structured_content["sources"] == []


def test_un_plantage_ne_divulgue_pas_le_message_interne():
    boom = FakeTeam(error=RuntimeError("quota projet-secret-123 key=AIzaFAKE"))

    result = with_client(boom, lambda c: c.call_tool("research", {"question": "x"}))

    assert result.is_error
    assert "AIzaFAKE" not in str(result) and "projet-secret" not in str(result)


def test_le_client_voit_les_etapes_sans_le_contenu():
    seen = []

    async def on_progress(progress, total, message):
        seen.append((progress, message))

    with_client(
        FakeTeam(APPROVED),
        lambda c: c.call_tool("research", {"question": "x"}, progress_callback=on_progress),
    )

    assert seen == [(1, "Demande contrôlée"), (2, "Rapport vérifié")]


def test_une_progression_en_echec_ne_fait_pas_perdre_la_reponse(monkeypatch):
    async def broken(self, *args, **kwargs):
        raise RuntimeError("client parti")

    monkeypatch.setattr("mcp.server.mcpserver.Context.report_progress", broken)

    result = with_client(FakeTeam(APPROVED), lambda c: c.call_tool("research", {"question": "x"}))

    assert result.structured_content["status"] == "approved"


def test_l_outil_est_annonce_avant_que_l_equipe_soit_prete_puis_l_appel_patiente():
    # Le restaurant ouvre la porte pendant que la cuisine chauffe.
    ticket = Future()

    async def main():
        async with Client(create_server(ticket.result)) as client:
            tools = await client.list_tools()  # répond alors que rien n'est prêt
            assert not ticket.done()

            async with anyio.create_task_group() as tasks:
                results = []

                async def order():
                    results.append(await client.call_tool("research", {"question": "x"}))

                tasks.start_soon(order)
                await anyio.sleep(0.2)
                assert results == []  # patiente : ni erreur ni réponse
                await client.list_tools()  # et le serveur répond toujours aux autres
                ticket.set_result(FakeTeam(APPROVED))
            return tools, results[0]

    tools, result = anyio.run(main)

    assert [t.name for t in tools.tools] == ["research"]
    assert result.structured_content["status"] == "approved"
