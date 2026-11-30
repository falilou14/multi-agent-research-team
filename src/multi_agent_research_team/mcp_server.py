"""
L'équipe exposée comme serveur MCP (Model Context Protocol).

N'importe quel client MCP (Claude Desktop, Claude Code, un autre agent...)
découvre l'outil `research` et peut l'appeler.

Choix :
- UN seul outil, l'équipe entière : avec des outils séparés (chercher,
  rédiger, vérifier), le client pourrait sauter le Gardien ou le
  Vérificateur. Nos garanties tiennent à l'enchaînement imposé par le
  superviseur.
- Le client est un utilisateur comme un autre, donc NON fiable : la
  question passe par le Gardien, exactement comme depuis l'interface web.
- Mêmes statuts et même liste blanche que l'API (`final_event`,
  `public_sources`) : jamais le texte brut des pages.
- Transport stdio : stdout transporte le protocole (JSON-RPC). Aucun
  print() ; les logs vont sur stderr (comportement par défaut de logging).
- Plantage de l'équipe : le SDK renvoie "Error executing tool research"
  (is_error) SANS le message interne, qui peut contenir quota, projet ou
  clé -- même règle que l'API web. Vérifié par un test, pas recodé.
"""

from __future__ import annotations

import logging
from typing import Annotated, Any, Literal

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

from multi_agent_research_team.api import final_event, public_sources


class Source(BaseModel):
    url: str
    title: str


class ResearchResult(BaseModel):
    """Sortie STRUCTURÉE : le client reçoit un JSON typé, pas du texte à deviner."""

    status: Literal["approved", "rejected", "unverified", "no_sources", "refused", "unavailable"]
    report: str = Field(description="Rapport en Markdown, chaque affirmation suivie de [URL].")
    sources: list[Source]
    revisions: int = Field(description="Réécritures faites après un rejet du Vérificateur (0-2).")


# La docstring de l'outil devient sa DESCRIPTION : c'est le prompt que lit le
# LLM du client pour décider QUAND appeler l'outil et comment présenter le
# résultat. D'où les consignes sur les statuts : sans elles, un client
# présenterait un rapport "rejected" comme une réponse fiable.
RESEARCH_DESCRIPTION = """Répond à une question factuelle en cherchant sur le web, puis
rédige un rapport sourcé dont chaque phrase est vérifiée contre ses sources.
À utiliser pour des faits récents ou précis qui demandent des sources (dates,
chiffres, événements, personnes). Pas pour une opinion ni une tâche créative.
Durée : environ 30 secondes. Le rapport est rédigé dans la langue de la question.

Statuts :
- approved : chaque affirmation est appuyée par sa source.
- rejected : le Vérificateur n'a pas pu tout confirmer ; présente le rapport
  comme NON entièrement vérifié.
- unverified : la vérification a échoué (panne) ; idem, à signaler.
- no_sources : rien de fiable trouvé ; ne complète pas avec tes connaissances.
- refused : demande contraire aux règles d'utilisation.
- unavailable : service momentanément indisponible ; réessayer plus tard.
Cite toujours les sources quand tu reprends le rapport."""


def run_research(team: Any, question: str) -> ResearchResult:
    """Une question -> l'équipe entière -> le résultat public (testable sans MCP)."""
    state = team.invoke({"question": question})
    done = final_event(state)
    return ResearchResult(
        status=done["status"],
        report=done["report"],
        sources=public_sources(state.get("sources", [])),
        revisions=done["revisions"],
    )


def create_server(team: Any) -> MCPServer:
    """Équipe injectée, comme pour l'API : les tests passent une fausse équipe."""
    server = MCPServer(
        name="multi-agent-research",
        instructions="Équipe d'agents qui répond par un rapport web sourcé et vérifié.",
    )

    @server.tool(
        name="research",
        description=RESEARCH_DESCRIPTION,
        annotations=ToolAnnotations(
            title="Recherche web sourcée et vérifiée",
            read_only_hint=True,  # ne modifie rien chez l'utilisateur
            open_world_hint=True,  # va chercher sur le web (monde extérieur)
        ),
    )
    def research(
        # La description du paramètre est AUSSI un prompt pour le LLM du client.
        question: Annotated[
            str,
            Field(description="La question de l'utilisateur, en entier et dans sa langue."),
        ],
    ) -> ResearchResult:
        # Fonction SYNCHRONE : le SDK v2 l'exécute dans un thread à part
        # (anyio.to_thread), le serveur reste réactif pendant ~30 s.
        return run_research(team, question)

    return server


def main() -> None:
    """Serveur réel (Gemini + Tavily + embeddings), lancé par le client MCP."""
    from multi_agent_research_team.llm import get_llm  # charge aussi le .env
    from multi_agent_research_team.research_agent import build_research_agent
    from multi_agent_research_team.retrieval import fastembed_embedder
    from multi_agent_research_team.team import build_team
    from multi_agent_research_team.tools import make_search_tool

    # stderr par défaut : stdout appartient au protocole.
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    llm = get_llm()
    # Modèle d'embeddings chargé UNE fois, au démarrage (~4 s), pas par appel.
    team = build_team(build_research_agent(llm, [make_search_tool()]), llm, fastembed_embedder())
    create_server(team).run("stdio")


if __name__ == "__main__":
    main()
