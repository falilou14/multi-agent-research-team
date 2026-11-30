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
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from itertools import count
from typing import Annotated, Any, Literal

from anyio import from_thread
from mcp.server.mcpserver import Context, MCPServer
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

from multi_agent_research_team.api import final_event, public_sources

logger = logging.getLogger(__name__)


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


# Phrases fixes : la progression ne montre que l'étape, jamais le contenu
# (brouillon pas encore vérifié, texte des pages).
PROGRESS = {
    "guard": "Demande contrôlée",
    "research": "Recherche terminée",
    "writer": "Rapport rédigé",
    "verifier": "Rapport vérifié",
    "no_sources": "Aucune source trouvée",
}


def run_research(
    team: Any, question: str, on_step: Callable[[str], None] = lambda message: None
) -> ResearchResult:
    """Une question -> l'équipe entière -> le résultat public (testable sans MCP)."""
    state: dict[str, Any] = {"question": question}
    for step in team.stream(state.copy(), stream_mode="updates"):
        for node, update in step.items():
            state.update(update or {})
            if node in PROGRESS:
                on_step(PROGRESS[node])
    done = final_event(state)
    return ResearchResult(
        status=done["status"],
        report=done["report"],
        sources=public_sources(state.get("sources", [])),
        revisions=done["revisions"],
    )


def create_server(get_team: Callable[[], Any]) -> MCPServer:
    """
    get_team : donne l'équipe, en PATIENTANT si elle se prépare encore. Appelée
    à chaque question, pas au démarrage : le serveur se déclare joignable sans
    attendre l'équipe. Injectée, comme pour l'API (tests : fausse équipe).
    """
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
        ctx: Context,  # fourni par le SDK, invisible dans le schéma du client
    ) -> ResearchResult:
        # Fonction SYNCHRONE : le SDK v2 l'exécute dans un thread à part
        # (anyio.to_thread), le serveur reste réactif pendant ~30 s.
        steps = count(1)

        def on_step(message: str) -> None:
            # Pas de total : le nombre d'étapes dépend des réécritures.
            try:
                from_thread.run(ctx.report_progress, next(steps), None, message)
            except Exception as exc:
                # Un confort : son échec ne doit pas faire perdre la réponse.
                logger.warning("progression non envoyée: %r", exc)

        return run_research(get_team(), question, on_step)

    return server


def build_real_team() -> Any:
    """L'équipe réelle (Gemini + Tavily + embeddings) : ~7 s, imports compris."""
    try:
        from multi_agent_research_team.llm import get_llm  # charge aussi le .env
        from multi_agent_research_team.research_agent import build_research_agent
        from multi_agent_research_team.retrieval import fastembed_embedder
        from multi_agent_research_team.team import build_team
        from multi_agent_research_team.tools import make_search_tool

        llm = get_llm()
        researcher = build_research_agent(llm, [make_search_tool()])
        return build_team(researcher, llm, fastembed_embedder())
    except Exception:
        # Dans un thread, l'erreur ne se verrait qu'à la 1re question, et le
        # client n'en reçoit pas le détail : on la journalise tout de suite.
        logger.exception("Préparation de l'équipe impossible")
        raise


def main() -> None:
    """Serveur réel, lancé par le client MCP."""
    # stderr par défaut : stdout appartient au protocole.
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    # Mesuré le 30 nov. : 9-10 s avant de répondre au client (14,8 s vues par
    # Claude Code, limite 30 s). L'équipe se prépare en arrière-plan pendant
    # que le serveur annonce déjà son outil.
    with ThreadPoolExecutor(max_workers=1) as pool:
        future_team = pool.submit(build_real_team)
        create_server(future_team.result).run("stdio")  # sans () : on passe la fonction


if __name__ == "__main__":
    main()
