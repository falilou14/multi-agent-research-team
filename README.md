# Multi-Agent Research Team

Équipe multi-agents (superviseur + Gardien / Recherche / Rédacteur / Vérificateur) qui répond à une question de recherche en interrogeant le web (Tavily), en rédigeant un rapport sourcé, puis en vérifiant que chaque affirmation est bien appuyée par une source citée — avec tracing (LangSmith) et une vraie suite d'évaluation (trajectoire + qualité du résultat), pas seulement "ça marche en démo".

Projet d'apprentissage (3ᵉ projet du portfolio), construit pour maîtriser *pourquoi* chaque choix technique a été fait, pas seulement le faire fonctionner — voir le guide de lecture avant de lire le code.

## Pourquoi ce projet

Un seul agent avec plusieurs rôles mélange des instructions contradictoires (être exhaustif en recherche vs concis en rédaction vs sceptique en vérification). Ici, chaque rôle est un agent séparé avec son propre prompt focalisé, orchestrés par un superviseur (LangGraph) qui décide qui appeler et dans quel ordre — y compris boucler en arrière si le Vérificateur rejette un rapport.

Le vrai sujet du projet n'est pas "faire marcher un agent" mais le rendre **observable** (LangSmith) et **mesurable** (suite d'évaluation sur un jeu de questions figé à l'avance) — les deux points qui manquent le plus souvent quand un système multi-agents passe de la démo à quelque chose de fiable.

Guide de lecture complet (topologies multi-agents, pourquoi un superviseur, pourquoi Tavily/LangSmith plutôt que des alternatives, méthodologie d'évaluation) : voir `guide-multi-agents-recherche` dans le dossier d'étude du portfolio.

## Architecture

- **Superviseur** — des règles en Python (pas un LLM) : décide quel agent appeler ensuite, ou de terminer.
- **Gardien** — contrôle chaque demande avant toute recherche ; message de refus fixe, bloque si le modèle est en panne.
- **Agent Recherche** — interroge le web (Tavily, DuckDuckGo, ou un serveur MCP), 3 recherches au maximum.
- **Agent Rédacteur** — synthétise les notes en rapport structuré avec citations.
- **Agent Vérificateur** — contrôle chaque phrase citée sur des passages de la page entière (RAG hybride : BM25 écrit à la main + embeddings multilingues locaux + fusion RRF) ; peut demander jusqu'à 2 réécritures.

Détails, choix et limites : [ARCHITECTURE.md](ARCHITECTURE.md).

## MCP et passerelle LLM

| Brique | Rôle | Fichier |
|---|---|---|
| **Serveur MCP** `research` | L'équipe entière, utilisable depuis un client MCP (Claude Code...) : sortie structurée, annotations, outil annoncé pendant que l'équipe se prépare en arrière-plan ; en stdio ou en HTTP protégé par jeton | [mcp_server.py](src/multi_agent_research_team/mcp_server.py) |
| **Serveur MCP** `search` | La recherche web comme service séparé | [search_server.py](src/multi_agent_research_team/search_server.py) |
| **Client MCP** | Le Chercheur utilise ce serveur (`SEARCH_BACKEND=mcp`), une connexion réutilisée | [tools.py](src/multi_agent_research_team/tools.py) |
| **Passerelle LiteLLM** (optionnelle) | Bascule vers un modèle hors Google si Gemini tombe, avec mise au repos après plusieurs échecs | [gateway/](gateway/), [llm.py](src/multi_agent_research_team/llm.py) |

Les tests MCP passent par le vrai protocole (client du SDK connecté en mémoire), sans réseau.

Brancher le serveur dans un client MCP (chemin à adapter) :

```json
{
  "mcpServers": {
    "research-team": {
      "command": "<chemin>/.venv/Scripts/python.exe",
      "args": ["-m", "multi_agent_research_team.mcp_server"]
    }
  }
}
```

## Résultats mesurés

Jeu v2-dev, 30 questions x 2 passages, Gemini flash-lite + Tavily. Une « réécriture destructrice » = une bonne réponse présente dans le premier jet, effacée par la boucle de correction.

| | Extrait seul | + RAG hybride | + réécriture ciblée |
|---|---|---|---|
| Réécritures destructrices | 7 sur 11 | 3 sur 9 | 2 sur 11 |
| Approuvé mais jugé faux | 5 | 2 | 4 |
| Rejeté alors que jugé juste | 1 | 2 | 4 |

Petits effectifs : une tendance, pas une preuve statistique. La réécriture ciblée a un coût, visible sur la dernière ligne.

## Stack

Python, LangGraph, LangChain, Gemini (palier gratuit), MCP (SDK officiel), LiteLLM, Tavily / DuckDuckGo, fastembed (ONNX), FastAPI + SSE, SQLite, LangSmith, Pydantic, pytest, Ruff, GitHub Actions.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements-dev.txt
pre-commit install
cp .env.example .env             # puis renseigner les clés
```

## Qualité & CI

```bash
ruff check .                                              # lint
ruff format .                                             # formatage
pytest -m "not integration" --cov=src                     # tests unitaires (sans vraie API)
pytest -m integration                                      # tests d'intégration réels -- à la main, jamais en CI (coût/quota)
```

La CI (GitHub Actions, `.github/workflows/ci.yml`) exécute lint + format check + tests unitaires sur chaque push/PR vers `main` — jamais d'appel à une vraie API externe en CI, pour éviter de griller le quota gratuit ou de dépendre d'une API tierce pour qu'une PR soit "verte".

## Utilisation

```bash
python -m uvicorn --factory multi_agent_research_team.api:build_app --port 8000   # interface web
python -m multi_agent_research_team.mcp_server                                    # serveur MCP (stdio)
MCP_TRANSPORT=http python -m multi_agent_research_team.mcp_server                 # serveur MCP (HTTP, 127.0.0.1:8001/mcp, MCP_HTTP_TOKEN requis)
python -m multi_agent_research_team.evaluation --dataset v2-dev --runs 2          # évaluation
```

## Limites connues

- Le Gardien contrôle la demande, pas les pages web (injection indirecte).
- Le Vérificateur est trop strict sur certaines négations (« Dakar n'est pas la capitale de... »).
- Le modèle de secours a été essayé sur peu de cas ; les évaluations ci-dessus utilisent Gemini en direct.
