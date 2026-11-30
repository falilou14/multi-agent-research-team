"""
Le serveur MCP testé par le VRAI protocole : un client MCP du SDK se connecte
au serveur dans le même processus (découverte des outils, appel, JSON).
Fausse équipe : ni Gemini, ni réseau, ni sous-processus.
"""

import anyio
from mcp import Client

from multi_agent_research_team.mcp_server import create_server
from multi_agent_research_team.state import Verdict
from multi_agent_research_team.team import REFUSED_REPORT


class FakeTeam:
    def __init__(self, final_state=None, error=None):
        self.final_state, self.error, self.questions = final_state, error, []

    def invoke(self, state):
        self.questions.append(state["question"])
        if self.error:
            raise self.error
        return {"question": state["question"], **self.final_state}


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
        async with Client(create_server(team)) as client:
            return await action(client)

    return anyio.run(main)


def test_le_client_decouvre_un_seul_outil_avec_schema_et_annotations():
    tools = with_client(FakeTeam(APPROVED), lambda c: c.list_tools()).tools

    # UN outil : l'équipe entière, impossible de sauter le Gardien ou le Vérificateur.
    assert [t.name for t in tools] == ["research"]
    tool = tools[0]
    assert tool.input_schema["required"] == ["question"]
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
