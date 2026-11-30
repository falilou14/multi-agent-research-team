"""
Construction du modèle de chat, partagé par tous les agents : Gemini en direct
(défaut), ou la passerelle LiteLLM si LLM_GATEWAY_URL est défini (Ch.8).

On passe par ChatGoogleGenerativeAI (langchain-google-genai) plutôt que par le
SDK google-genai brut : c'est ce qui donne accès à `bind_tools`, `ToolNode` et
`create_react_agent`, et ce que LangSmith sait tracer automatiquement (chaque
appel LLM, chaque tool call, les tokens) sans instrumentation manuelle.
"""

from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

load_dotenv()

DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-flash-latest")


class GatewayChat(ChatOpenAI):
    """
    La passerelle LiteLLM, vue comme un modèle : elle choisit qui répond
    (Gemini, ou le secours en cas de panne).

    Formulaires (SafetyCheck, Verdict) demandés par APPEL D'OUTIL : c'est la
    forme testée le 30 nov. sur Gemini ET sur le secours. Le défaut de
    ChatOpenAI (json_schema) n'a pas été testé sur les deux.
    """

    def with_structured_output(
        self, schema: Any = None, *, method: str = "function_calling", **kwargs: Any
    ) -> Any:
        return super().with_structured_output(schema, method=method, **kwargs)


def gateway_llm(url: str, temperature: float) -> GatewayChat:
    key = os.environ.get("LLM_GATEWAY_KEY")
    if not key:
        raise RuntimeError("LLM_GATEWAY_URL est défini mais LLM_GATEWAY_KEY manque.")
    return GatewayChat(
        model=os.environ.get("LLM_GATEWAY_MODEL", "team"),
        base_url=url,
        api_key=key,
        temperature=temperature,
        # La passerelle réessaie et bascule DÉJÀ : un nouvel essai ici
        # multiplierait les appels. Délai assez long pour Gemini x2 + secours.
        timeout=100,
        max_retries=0,
    )


def get_llm(model: str = DEFAULT_MODEL, temperature: float = 0.0) -> BaseChatModel:
    gateway = os.environ.get("LLM_GATEWAY_URL")
    if gateway:
        return gateway_llm(gateway, temperature)
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY manquant -- copie .env.example vers .env et "
            "renseigne ta clé (gratuite sur https://aistudio.google.com/apikey)."
        )
    # Garde-fou réseau : par défaut (6 tentatives, backoff, pas de délai par
    # tentative), un 503 du palier gratuit peut bloquer un appel plusieurs
    # minutes. On borne explicitement.
    #
    # ATTENTION au nom trompeur : `max_retries` est transmis au SDK Google
    # comme un nombre TOTAL de tentatives (max_retries=1 = aucun nouvel
    # essai). Révélé par une trace LangSmith (Ch.4) : un seul appel de 20,2 s
    # avant "504 DEADLINE_EXCEEDED", soit notre propre timeout de 20 s.
    # Réglage retenu : 30 s par tentative, 2 tentatives -> une lenteur
    # passagère est absorbée, et ~1 min au pire avant une erreur claire.
    return ChatGoogleGenerativeAI(
        model=model,
        google_api_key=api_key,
        temperature=temperature,
        timeout=30,
        max_retries=2,
    )
