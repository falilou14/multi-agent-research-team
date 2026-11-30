"""
La recherche web exposée comme serveur MCP (outil `search`).

Pendant du client `mcp_backend` (tools.py) : le Chercheur ne sait plus QUEL
moteur répond, il parle à un serveur. Le moteur réel (tavily, ddgs) est choisi
de ce côté-ci.
"""

from __future__ import annotations

import logging
import os
from typing import Annotated

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

from multi_agent_research_team.tools import BACKENDS, SearchFn


class PageResult(BaseModel):
    url: str
    title: str
    content: str = Field(description="Extrait.")
    page: str = Field(description="Texte entier de la page (pour vérifier).")


class SearchResults(BaseModel):
    results: list[PageResult]


def create_search_server(search: SearchFn) -> MCPServer:
    server = MCPServer(name="web-search")

    @server.tool(
        name="search",
        description="Recherche sur le web : extraits et pages entières, avec leur URL.",
        annotations=ToolAnnotations(read_only_hint=True, open_world_hint=True),
    )
    def run_search(
        query: Annotated[str, Field(description="Mots-clés courts et précis.")],
    ) -> SearchResults:
        return SearchResults(results=[PageResult(**r) for r in search(query)])

    return server


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    name = os.environ.get("SEARCH_BACKEND", "ddgs")
    if name == "mcp":
        # Le serveur se lancerait lui-même, sans fin.
        raise SystemExit("SEARCH_BACKEND=mcp est réservé au client.")
    create_search_server(BACKENDS[name]()).run("stdio")


if __name__ == "__main__":
    main()
