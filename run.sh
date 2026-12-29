#!/usr/bin/env bash
# Installe le pipeline RAG depuis un clone vierge du dépôt, puis exécute le notebook.
# Relançable sans risque : chaque étape déjà faite est sautée.
#
#   ./run.sh                                     # mistral-small3.2:24b
#   OLLAMA_MODEL=ministral-3:3b ./run.sh         # autre modèle, par exemple en local
set -euo pipefail
cd "$(dirname "$0")"

OLLAMA_URL="http://localhost:11434"
# Même valeur par défaut que dans pipeline_rag.ipynb
export OLLAMA_MODEL="${OLLAMA_MODEL:-mistral-small3.2:24b}"

# 1. Ollama : installé s'il est absent
if ! command -v ollama > /dev/null; then
    echo "→ Installation d'Ollama"
    curl -fsSL https://ollama.com/install.sh | sh
fi

# 2. Serveur Ollama : démarré en arrière-plan s'il ne répond pas
if ! curl -fs "$OLLAMA_URL/api/version" > /dev/null; then
    echo "→ Démarrage du serveur Ollama (journal : /tmp/ollama.log)"
    # setsid : le serveur continue de tourner après le script, pour le notebook ouvert ensuite
    setsid nohup ollama serve > /tmp/ollama.log 2>&1 &
    for _ in $(seq 30); do
        curl -fs "$OLLAMA_URL/api/version" > /dev/null && break
        sleep 1
    done
    curl -fs "$OLLAMA_URL/api/version" > /dev/null || {
        echo "Le serveur Ollama ne répond pas : voir /tmp/ollama.log" >&2
        exit 1
    }
fi

# 3. Modèle de génération : téléchargé s'il est absent (15 Go pour mistral-small3.2:24b)
if ! ollama show "$OLLAMA_MODEL" > /dev/null 2>&1; then
    echo "→ Téléchargement du modèle $OLLAMA_MODEL"
    ollama pull "$OLLAMA_MODEL"
fi

# 4. Dépendances Python : environnement isolé géré par uv (uv.lock)
if ! command -v uv > /dev/null; then
    echo "→ Installation de uv"
    pip install --quiet uv
fi
uv sync

# 5. Notebook exécuté de bout en bout, sorties enregistrées dans le fichier.
# Au premier lancement, le modèle d'embedding (2,2 Go) est téléchargé depuis Hugging Face.
echo "→ Exécution de pipeline_rag.ipynb avec $OLLAMA_MODEL"
export TQDM_DISABLE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
uv run --with nbconvert jupyter nbconvert --to notebook --execute --inplace pipeline_rag.ipynb
echo "→ Terminé : ouvrir pipeline_rag.ipynb pour voir les résultats ou poser d'autres questions"
