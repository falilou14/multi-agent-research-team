"""
Le serveur MCP en HTTP : le contrôle du jeton, testé en mémoire (application
ASGI appelée directement, sans port ni réseau) avec une fausse équipe.
"""

import anyio
import httpx2
import pytest
from mcp_types import LATEST_PROTOCOL_VERSION
from test_mcp_server import APPROVED, FakeTeam

from multi_agent_research_team import mcp_server
from multi_agent_research_team.mcp_server import RequireToken, create_server, http_token

TOKEN = "t" * 43

INITIALIZE = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": LATEST_PROTOCOL_VERSION,
        "capabilities": {},
        "clientInfo": {"name": "test", "version": "0"},
    },
}


def post_initialize(headers):
    """Envoie la 1re requête MCP (initialize) au serveur protégé ; renvoie la réponse HTTP."""
    inner = create_server(lambda: FakeTeam(APPROVED)).streamable_http_app()
    app = RequireToken(inner, TOKEN)

    async def main():
        async with inner.router.lifespan_context(inner):
            async with httpx2.AsyncClient(
                transport=httpx2.ASGITransport(app=app), base_url="http://127.0.0.1:8001"
            ) as http:
                return await http.post(
                    "/mcp",
                    json=INITIALIZE,
                    headers={"accept": "application/json, text/event-stream"} | headers,
                )

    return anyio.run(main)


def test_sans_jeton_la_porte_reste_fermee():
    response = post_initialize({})

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


@pytest.mark.parametrize(
    "header",
    [
        "Bearer " + "x" * 43,  # mauvais jeton, même longueur
        "Bearer " + TOKEN[:-1],  # presque le bon
        TOKEN,  # le bon, sans "Bearer "
        "bearer " + TOKEN,  # mauvaise casse : on reste strict
    ],
)
def test_un_jeton_faux_ou_mal_forme_est_refuse(header):
    assert post_initialize({"authorization": header}).status_code == 401


def test_le_bon_jeton_ouvre_la_porte_et_le_serveur_repond():
    response = post_initialize({"authorization": f"Bearer {TOKEN}"})

    assert response.status_code == 200
    assert "multi-agent-research" in response.text  # le vrai serveur MCP a répondu


@pytest.mark.parametrize("value", [None, "", "court"])
def test_sans_secret_valable_le_serveur_refuse_de_demarrer(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("MCP_HTTP_TOKEN", raising=False)
    else:
        monkeypatch.setenv("MCP_HTTP_TOKEN", value)

    with pytest.raises(SystemExit):
        http_token()


def test_main_refuse_avant_de_preparer_l_equipe(monkeypatch):
    built = []
    monkeypatch.setenv("MCP_TRANSPORT", "http")
    monkeypatch.delenv("MCP_HTTP_TOKEN", raising=False)
    monkeypatch.setattr(mcp_server, "build_real_team", lambda: built.append(1))

    with pytest.raises(SystemExit):
        mcp_server.main()

    assert built == []  # aucun appel dépensé pour un serveur qui ne démarrera pas


def test_meme_avec_le_jeton_une_page_web_etrangere_est_refusee():
    # Protection du SDK contre le « DNS rebinding » : un site malveillant ouvert
    # dans le navigateur ne doit pas pouvoir parler au serveur local. On vérifie
    # que notre contrôle du jeton ne l'a pas désactivée.
    response = post_initialize({"authorization": f"Bearer {TOKEN}", "host": "evil.example:8001"})

    assert response.status_code == 421
