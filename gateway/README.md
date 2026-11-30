# Passerelle LiteLLM

À installer dans un environnement **séparé** du projet : LiteLLM a publié des versions piégées (1.82.7, 1.82.8, 1.107.0). Version utilisée ici : `litellm[proxy]==1.106.0`, contrôlée avant installation (empreinte PyPI, fichiers `.pth`, indicateurs connus, base OSV). Ce contrôle ne prouve pas l'absence de piège inconnu.

1. Définir `GEMINI_API_KEY`, `OPENROUTER_API_KEY` et `LITELLM_MASTER_KEY` (seulement celles-là).
2. `litellm --config config.yaml --host 127.0.0.1 --port 4000`
3. Dans le `.env` du projet : `LLM_GATEWAY_URL=http://127.0.0.1:4000/v1` et `LLM_GATEWAY_KEY`.

Exercice de panne : lancer `python fake503.py`, puis `LLM_GATEWAY_MODEL=team-panne`.

À savoir : LiteLLM ne met pas au repos, par défaut, un modèle seul dans son groupe ; d'où `allowed_fails`.
