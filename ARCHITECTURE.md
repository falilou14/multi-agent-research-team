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
| `timeout=30, max_retries=2` (= 2 tentatives au total) | Attente réseau (503/504 Gemini) | `llm.py` |
| `MAX_PAGE_CHARS = 50 000` | Un PDF géant (459 passages, 43 s) | `retrieval.py` |
| 10 questions / heure / IP | Abus, quota épuisé | `RateLimiter`, `api.py` |
| `RECURSION_LIMIT = 30` | Bug de routage imprévu | `build_team`, `team.py` |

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
