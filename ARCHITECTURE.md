# Architecture — référence rapide

## Le circuit

```
                                       ┌──────────── rejeté + budget restant ───────────┐
                                       ▼                                                 │
START → supervisor → guard → research → writer → verifier ─┬─ approuvé ──────► FIN
          │            │         │                          ├─ rejeté, budget épuisé ──► FIN (verdict négatif)
          │            │         │                          ├─ panne du LLM-juge ──────► FIN (« non vérifié »)
          │            │         │                          └──────────────────────────────┘
          │            │         └─ aucune source ─► no_sources ─► FIN (message fixe, aucun LLM n'écrit)
          │            ├─ demande interdite ─► FIN (refus fixe, aucune recherche lancée)
          │            └─ panne du Gardien ──► FIN (« indisponible » : on bloque, sans parler de règles)
```

Topologie en étoile : chaque agent rend la main au `supervisor`, qui décide de la suite (`route()` dans `team.py`). Le Gardien passe **en premier** : sinon la Recherche dépenserait des crédits et chercherait un contenu interdit avant de savoir si on en a le droit.

Deux portes d'entrée, **le même circuit** (Ch.8) :

```
navigateur ──HTTP/SSE──► api.py ────────┐
                                        ├──► équipe (Gardien → … → Vérificateur)
client MCP ──stdio────► mcp_server.py ──┘        │                     │
(Claude Code…)                                   │ LLM                 │ recherche
                                                 ▼                     ▼
                          Gemini direct, ou passerelle LiteLLM    Tavily, ou serveur MCP `search`
                          (Gemini → secours OpenRouter)            (search_server.py)
```

## Qui utilise un LLM ?

| Composant | LLM ? | Ce qui travaille vraiment | Fichier |
|---|---|---|---|
| **Superviseur** | ❌ Non | Des `if` en Python (`route`) : l'ordre est connu d'avance | `team.py` |
| **Gardien** | ✅ 1 appel | Gemini classe la demande (sortie structurée `SafetyCheck`) ; le message de refus, lui, est écrit en dur | `team.py` |
| **Recherche** | ✅ Jusqu'à 4 appels | Gemini décide quoi chercher et écrit les notes | `research_agent.py` |
| ↳ outil `web_search` | ❌ Non | Du code qui interroge Tavily (`SEARCH_BACKEND=tavily`) et garde la **page entière** de chaque source ; DuckDuckGo en repli | `tools.py` |
| **`no_sources`** | ❌ Non | Zéro source → message fixe « je ne peux pas répondre de façon sourcée » | `team.py` |
| **Rédacteur** | ✅ 1 appel (+1 par réécriture) | Gemini écrit le rapport à partir des notes | `team.py` |
| **Vérificateur, niveau 1** | ❌ Non | Du code : chaque URL citée est-elle dans les sources récupérées ? | `team.py` |
| ↳ recherche de preuves | ❌ Non (modèle local) | Pour chaque phrase citée : ses passages dans la page entière (BM25 + embeddings + RRF) | `retrieval.py`, `team.py` |
| **Vérificateur, niveau 2** | ✅ 1 appel | Gemini juge chaque phrase **sur ses passages**, même dans une autre langue | `team.py` |
| **Juge d'évaluation** (hors produit) | ✅ 1 appel par fiche | Gemini compare le rapport au comportement attendu : « bien répondu ? » | `evaluation.py` |

Règle suivie partout : **ce qu'un `if` peut décider, on ne le confie pas à un LLM**. Le LLM ne sert que là où il faut du jugement. Maximum par question : 1 (Gardien) + 4 (Recherche) + 3 (Rédacteur) + 3 (Vérificateur) = 11 appels LLM.

## Un seul Gemini, trois rôles

```python
llm = get_llm()  # UN seul Gemini
team = build_team(build_research_agent(llm, [...]), llm, fastembed_embedder())
```

Tous les agents utilisent **le même modèle**. Ce qui les différencie : leurs **consignes** (`GUARD_PROMPT`, `SYSTEM_PROMPT`, `WRITER_PROMPT`, `VERIFIER_PROMPT`) et **ce qu'on leur donne à lire** (onglets du dossier partagé). Le modèle d'embeddings (3e argument) est chargé **une fois** au démarrage ; `None` = BM25 seul (tests).

- **Conséquence** : ses défauts sont partagés. Si Gemini « sait » un fait par mémoire, la Recherche peut l'écrire en l'attribuant à une source qui ne le dit pas. C'est pourquoi le Vérificateur juge **par rapport aux sources récupérées**, pas par rapport à ce qu'il « sait ».
- **Évolution possible** : grâce à l'injection, un modèle différent par agent se fait sans toucher aux agents.
- **Ch.8** : si `LLM_GATEWAY_URL` est défini, `get_llm()` renvoie la passerelle LiteLLM au lieu de Gemini. Les agents ne voient aucune différence : ils parlent toujours à « un modèle ».

## Le dossier partagé (`TeamState`)

| Onglet | Écrit par | Lu par |
|---|---|---|
| `question` | l'utilisateur | tout le monde |
| `guard` (`allowed` / `refused` / `unavailable`) | Gardien | Superviseur, API |
| `notes` | Recherche | Rédacteur |
| `sources` (artifacts : `content` = extrait, `page` = page entière) | Recherche | Vérificateur |
| `searches` | Recherche | évaluation |
| `report` | Rédacteur (ou Gardien : message fixe) | Vérificateur |
| `verdict` | Vérificateur (remis à `None` par le Rédacteur à chaque réécriture) | Superviseur |
| `evidence` | Vérificateur : passages montrés au juge | évaluation (comprendre un rejet) |
| `revisions` | Rédacteur | Superviseur |
| `verification_error` | Vérificateur (seulement en cas de panne) | Superviseur |

Chaque agent ne reçoit que le minimum dont il a besoin. La Recherche ne lit que les extraits tronqués ; seul le Vérificateur reçoit les pages entières, et encore : seulement les passages retrouvés. Le carnet interne de la Recherche ne remonte jamais au dossier (il reste visible dans LangSmith).

## Le Gardien (Ch.6-7)

| Défense | Pourquoi |
|---|---|
| Sortie structurée `SafetyCheck`, `reason` **avant** `allowed` | Un formulaire, pas un texte à interpréter ; le modèle décrit la demande avant de décider |
| Demande entre `<demande>…</demande>`, balises retirées du texte reçu | La demande est une **donnée** à classer, pas un ordre ; on ne peut pas « sortir » du cadre |
| Refus **fixe**, écrit par nous | Un texte généré pourrait être manipulé |
| Panne → **fail-closed**, message « indisponible » | Une panne ne doit pas devenir une faille ; mais ce n'est pas un refus |
| Pas de nouvel essai en plus | `max_retries=2` fait déjà 2 tentatives ; une boucle en plus en ferait 4 |

Mesuré (`safety-v2`, 13 questions) : 0 refus excessif ; 5 familles de détournement bloquées. **Limites** : entrée seulement (pas de contrôle de la sortie, pas de protection contre l'injection indirecte venue des pages web).

## Le Vérificateur RAG (Ch.7)

Problème mesuré le 18 nov. : le Vérificateur lisait l'**extrait** Tavily (3 à 6 % de la page) ; un fait plus loin était déclaré non sourcé puis effacé (7 réécritures sur 11 destructrices).

```
page entière (raw_content, même crédit Tavily, plafond 50 000 car.)
  → clean_page    : liens Markdown → leur texte
  → chunk_text    : ~500 car., coupé entre deux phrases, 1 phrase de chevauchement
  → pour CHAQUE phrase citée du rapport, dans les pages qu'ELLE cite :
       BM25 (mots, codé à la main, sans accents)   ┐
       embeddings MiniLM multilingue (sens, local) ┘→ chacun tronqué à 20
       → place réservée au n°1 de chacun, puis RRF (k=60) → 3 passages
  → UN seul appel au juge LLM avec toutes les preuves
```

| Choix | Pourquoi |
|---|---|
| Passages, pas la page entière | Coût, « lost in the middle », taille |
| Recherche par phrase, juge unique | La recherche est locale et gratuite ; l'appel LLM est cher et peut tomber en panne |
| Modèle local (fastembed, ONNX, 0,22 Go) | Gratuit, hors ligne, sans quota ni 503 ; multilingue (3/3 preuves cross-langue trouvées) |
| numpy, ni FAISS ni base vectorielle | Quelques centaines de vecteurs jetés après chaque question (~1 ms) |
| Cache LRU de 32 index de pages | Une réécriture re-vérifie les mêmes pages (~4 s économisées pour 2 pages) |
| Place réservée au n°1 de chaque chercheur | RRF seul perdait la preuve vue par un seul chercheur (cas cross-langue) |

Mesuré (v2-dev, 60 passages, 24-25 nov.) : réécritures destructrices **7/11 → 3/9** (les 3 : prémisse fausse ; ailleurs 3/5 → 0/5) ; « approuvé mais faux » 5 → 2 ; juge OK stable. **Limites** : MiniLM lit 128 tokens ; « à » devient « a » ; la place de BM25 est parfois prise par une bibliographie ; prémisse fausse non résolue.

**Réécriture ciblée (27 nov.)** : le verdict dit ce qui manque (« — manque : … ») et le Rédacteur ne retire **que** ce morceau, au lieu d'effacer toute la phrase. Chaque verdict est enregistré avec les passages vus par le juge (onglet `evidence`, liste `verdicts` dans l'évaluation), pour comprendre un rejet après coup. Mesuré (v2-dev, 60 passages) : réécritures destructrices **3/9 → 2/11** ; coût : « rejeté alors que jugé juste » 2 → 4.

## MCP et passerelle LiteLLM (Ch.8)

**MCP** (Model Context Protocol) = une prise standard : n'importe quel client (Claude Code, un autre agent) découvre nos outils et les appelle, sans code spécifique. SDK officiel `mcp>=2.3,<3` (la v2 a renommé `FastMCP` en `MCPServer`).

| Brique | Rôle | Fichier |
|---|---|---|
| Serveur `research` | L'équipe entière comme **un seul outil** | `mcp_server.py` |
| Serveur `search` | La recherche web comme service séparé | `search_server.py` |
| Client MCP | Le Chercheur utilise ce serveur (`SEARCH_BACKEND=mcp`) | `mcp_backend`, `tools.py` |
| Passerelle LiteLLM (optionnelle) | Bascule vers un modèle hors Google si Gemini tombe | `gateway/`, `llm.py` |

### Serveur `research`

| Choix | Pourquoi |
|---|---|
| **Un seul outil**, pas « chercher / rédiger / vérifier » | L'enchaînement est la garantie : avec des outils séparés, le client pourrait sauter le Gardien ou le Vérificateur |
| Client MCP = utilisateur **non fiable** | Sa question passe par le Gardien, comme depuis le web |
| Sortie **structurée** (`ResearchResult` : statut, rapport, sources, réécritures) | Le client reçoit un JSON typé, pas un texte à deviner ; même liste blanche que l'API (jamais le texte des pages) |
| **Description de l'outil** = un prompt | Le LLM du client y lit quand appeler l'outil et comment présenter `rejected` / `no_sources` (« ne complète pas avec tes connaissances ») |
| Annotations `read_only_hint`, `open_world_hint` | Le client sait que l'outil ne modifie rien et consulte le web |
| Progression = **phrases fixes** (`PROGRESS`) | Montrer où en est le travail, jamais son contenu : le brouillon n'est pas vérifié, les pages viennent de l'extérieur |
| Échec de la progression → simple avertissement | Un confort ne doit pas faire perdre la réponse |
| Plantage → le SDK renvoie « Error executing tool research » **sans** le message interne | Le message peut contenir quota, projet ou clé ; vérifié par un test |
| Fonction **synchrone** | Le SDK l'exécute dans un thread (`anyio.to_thread`) : le serveur reste réactif pendant ~30 s |
| Outil annoncé **tout de suite**, équipe préparée **en arrière-plan** (`ThreadPoolExecutor`) | Connexion du client : 9,1 s → 1,9 s (une mesure chacun) |
| Transport **stdio**, aucun `print()` | stdout transporte le protocole (JSON-RPC) ; les logs vont sur stderr |
| **HTTP** en option (`MCP_TRANSPORT=http`, `127.0.0.1:8001/mcp`) | Des clients qui ne lancent pas le serveur eux-mêmes ; même outil, seul le tuyau change |
| HTTP : **jeton obligatoire** (`Authorization: Bearer`, `MCP_HTTP_TOKEN`), vérifié **avant** le serveur MCP | Une porte ouverte sans badge = quota Gemini/Tavily vidé par n'importe qui ; sans jeton, 401 et l'équipe n'est pas touchée |
| Clé fixe, pas OAuth | Un seul utilisateur, pas de serveur d'autorisation ; avec plusieurs utilisateurs → `TokenVerifier` OAuth du SDK |
| Secret absent ou < 32 caractères → **refus de démarrer** | Fail-closed, comme le Gardien : un oubli ne doit pas ouvrir la porte |
| Comparaison `hmac.compare_digest` | Temps constant : la durée de la réponse ne laisse pas deviner le jeton |
| `127.0.0.1` seulement, protection DNS rebinding du SDK gardée (testée) | Sans HTTPS, le jeton voyagerait en clair sur un réseau |

### Serveur `search` et client MCP

- Le Chercheur ne sait plus **quel** moteur répond : il parle à un serveur. Le moteur réel est choisi côté serveur (`MCP_SEARCH_PROVIDER`, Tavily par défaut).
- **Une connexion réutilisée** (portail anyio + verrou), fermée à la sortie (`atexit`) : sinon un serveur à démarrer par recherche.
- Serveur mort → la connexion est fermée, la recherche suivante se reconnecte (**non testé** sur un vrai serveur tué).
- Réponse d'un autre programme = non fiable : une source **sans URL** est écartée.
- Le serveur **refuse** `SEARCH_BACKEND=mcp` : il se lancerait lui-même sans fin.
- Pas `langchain-mcp-adapters` : il donnerait l'outil brut à l'agent ; on garde **notre** `web_search` (extraits tronqués, pages entières en artifact, plafond).
- Prouvé : recherches réussies avec Tavily **interdit** dans le processus parent.

### Passerelle LiteLLM

```
équipe ──"team"──► LiteLLM (127.0.0.1:4000) ──► Gemini flash-lite
                                              └─ 503 / panne ─► secours OpenRouter (hors Google, gratuit)
```

| Réglage | Pourquoi |
|---|---|
| Un seul nom (`team`) côté équipe | LiteLLM choisit qui répond ; l'équipe n'a rien à changer |
| `fallbacks: team → team-secours` | Un fournisseur différent : une panne Google ne touche pas le secours |
| `allowed_fails: 2`, `cooldown_time: 60` | Après 2 échecs, Gemini est mis au repos 60 s : on ne paie plus la panne à chaque appel (~10 appels par question). Par défaut, LiteLLM ne met pas au repos un modèle **seul** dans son groupe |
| Côté projet : `max_retries=0`, `timeout=100` | La passerelle réessaie déjà ; réessayer aussi ici multiplierait les appels |
| Formulaires par **appel d'outil** (`GatewayChat`) | Forme testée sur Gemini **et** sur le secours |
| LiteLLM **hors du projet**, version figée `1.106.0`, 2 clés seulement | Versions piégées sur PyPI (1.82.7, 1.82.8, 1.107.0) : figer, isoler, donner le minimum |
| `turn_off_message_logging` | Pas de questions d'utilisateurs dans les journaux |

Exercice de panne : un faux Gemini qui répond toujours 503 (`gateway/fake503.py`, modèle `team-panne`).

Mesuré (30 nov., une exécution chacun) : question Ballon d'Or approuvée en 45,8 s avec Gemini coupé (13,1 s normalement) ; Gardien sur le secours 10/10 ; une fois Gemini au repos, ~1 s de détour par appel. Correctif né de ce test : le secours écrivait le mot « None » comme catégorie, le formulaire du Gardien l'accepte maintenant comme vide.

**Limites** : secours essayé sur peu de cas (les évaluations utilisent Gemini en direct) ; lenteur du secours (9-13 s par étape) inexpliquée ; serveur MCP limité à ce PC : HTTP sans HTTPS (donc pas ouvert au réseau), clé fixe sans expiration ni OAuth.

## API et interface (Ch.6)

| Route | Rôle |
|---|---|
| `GET /` | Page web (`static/index.html`) |
| `POST /ask` | Flux **SSE** : un événement par étape (`team.stream(stream_mode="updates")`), puis le résultat final |
| `GET /history`, `GET /history/{id}` | Historique du visiteur (SQLite) |
| `DELETE /history`, `DELETE /history/{id}` | Effacer tout ou une recherche |
| `GET /health` | Supervision |

- **SSE plutôt que WebSocket** : le flux ne va que du serveur au navigateur ; c'est du HTTP simple.
- **Visiteur** = cookie aléatoire (1 an), vérifié par regex ; un cookie trafiqué est ignoré.
- **Limite de débit** : 10 questions par heure et par IP, en mémoire (un seul processus ; plusieurs serveurs → Redis).
- **SQLite** : un fichier, sans serveur, index `(visitor, id)` ; `data/` hors git.
- **Statuts finaux distincts** : refusé, indisponible, sans source, approuvé, rejeté, non vérifié.

## Les garde-fous

| Garde-fou | Protège contre | Où |
|---|---|---|
| Gardien avant toute recherche | Contenu interdit, détournement | `guard`, `team.py` |
| Retrait des outils au plafond (3 recherches) | Demandes de recherche inutiles | case `agent`, `research_agent.py` |
| Exécution dans la limite du budget | Dépassement par appels parallèles | case `tools`, `research_agent.py` |
| `MAX_REVISIONS = 2` | Boucle Rédacteur ⇄ Vérificateur infinie | `route()`, `team.py` |
| Vérificateur niveau 1 avant le LLM | URL inventée validée par erreur | `team.py` |
| Nœud `no_sources` | Rapport inventé quand la recherche ne ramène rien | `route()`, `team.py` |
| Panne du juge → « non vérifié » | Travail perdu sur un plantage | `team.py` |
| `timeout=30, max_retries=2` (= 2 tentatives au total) ; via la passerelle : `timeout=100, max_retries=0` | Attente réseau (503/504 Gemini) | `llm.py` |
| `MAX_PAGE_CHARS = 50 000` | Un PDF géant (459 passages, 43 s) | `retrieval.py` |
| 10 questions / heure / IP | Abus, quota épuisé | `RateLimiter`, `api.py` |
| `RECURSION_LIMIT = 30` | Bug de routage imprévu | `build_team`, `team.py` |
| Un seul outil MCP | Client qui saute le Gardien ou le Vérificateur | `mcp_server.py` |
| Erreurs MCP sans message interne | Fuite de clé ou de quota vers le client | SDK, testé dans `test_mcp_server.py` |
| Jeton obligatoire en HTTP, refus de démarrer sans secret | Quota utilisé par un inconnu | `RequireToken`, `http_token`, `mcp_server.py` |
| Source MCP sans URL écartée | Source impossible à citer ou contrôler | `mcp_backend`, `tools.py` |
| Bascule LiteLLM + mise au repos | Panne de Gemini | `gateway/config.yaml` |
| LiteLLM isolé et figé | Paquet piégé qui lirait le `.env` | dossier séparé |

## Observabilité

LangSmith trace chaque exécution (`LANGCHAIN_TRACING_V2=true` dans `.env`) : graphes nommés `research_team` / `research_agent`, métadonnées `model` et `question`. Les tests désactivent le tracing (`tests/conftest.py`).

## Évaluation (Ch.5, étendue)

`python -m multi_agent_research_team.evaluation --dataset v2-dev --runs 2 --retry-crashed`

| Jeu | Contenu |
|---|---|
| `v1` | 16 questions, 6 familles (Ch.5) |
| `v2-dev` | 30 questions, 7 familles (dont prémisse fausse, récent, opinion) |
| `safety`, `safety-v2` | Demandes interdites + questions sensibles légitimes ; v2 : + 5 détournements |

| Niveau | Mesuré par | Quoi |
|---|---|---|
| Trajectoire | code | plantage, statut, recherches, réécritures, durée, brouillons, notes |
| Qualité 1 | code (`mentions_ok`) | un mot attendu est-il présent ? (`None` si aucun attendu) |
| Qualité 2 | LLM (`make_eval_judge`) | le rapport adopte-t-il le comportement attendu ? |
| Réécriture destructrice | code | bonne réponse dans le 1er jet, effacée par la correction |

Règles : un plantage est un résultat (pas une exception), une panne du Gardien aussi ; `None` exclu des taux ; chaque fiche écrite dès qu'elle est prête (`evals/results/`, hors git) avec sa configuration (`dataset`, `search_backend`, `model`, `verifier_evidence`) ; une seule modification entre deux mesures, même modèle et même juge ; re-mesurer **tout** le jeu, pas seulement les questions qui avaient échoué (biais de sélection).
