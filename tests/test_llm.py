import pytest
from langchain_google_genai import ChatGoogleGenerativeAI

from multi_agent_research_team.llm import GatewayChat, get_llm
from multi_agent_research_team.state import SafetyCheck

URL = "http://127.0.0.1:4000/v1"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ("LLM_GATEWAY_URL", "LLM_GATEWAY_KEY", "LLM_GATEWAY_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "fausse")


def test_sans_passerelle_gemini_en_direct():
    assert isinstance(get_llm(), ChatGoogleGenerativeAI)


def test_avec_passerelle_un_seul_nom_et_aucun_essai_en_plus(monkeypatch):
    monkeypatch.setenv("LLM_GATEWAY_URL", URL)
    monkeypatch.setenv("LLM_GATEWAY_KEY", "badge")

    llm = get_llm()

    assert isinstance(llm, GatewayChat)
    assert (llm.model_name, llm.openai_api_base) == ("team", URL)
    assert llm.max_retries == 0  # la passerelle réessaie déjà


def test_passerelle_sans_badge_erreur_claire(monkeypatch):
    monkeypatch.setenv("LLM_GATEWAY_URL", URL)

    with pytest.raises(RuntimeError, match="LLM_GATEWAY_KEY"):
        get_llm()


def test_les_formulaires_passent_par_un_appel_d_outil(monkeypatch):
    monkeypatch.setenv("LLM_GATEWAY_URL", URL)
    monkeypatch.setenv("LLM_GATEWAY_KEY", "badge")

    bound = get_llm().with_structured_output(SafetyCheck).first

    assert bound.kwargs["tools"][0]["function"]["name"] == "SafetyCheck"
    assert "response_format" not in bound.kwargs
