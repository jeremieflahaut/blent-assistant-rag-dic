# Assistant RAG sur les DIC

Assistant de questions-réponses sur 63 documents d'informations clés (DIC) de fonds. Il retrouve
les passages utiles dans les PDF, répond en français, cite le document d'origine et garde
l'historique de la conversation. Tout tourne en local : modèle d'embedding Hugging Face, base
ChromaDB et modèle de génération open weights servi par Ollama.

## Contenu

- `pipeline_rag.ipynb` : construction du pipeline, de bout en bout
  1. chargement des 63 DIC (`data/DIC/`)
  2. modèle de génération
  3. nom du fonds, lu par le modèle dans chaque DIC
  4. découpage en chunks
  5. indexation dans ChromaDB (`chroma_db/`, reconstruite à chaque exécution)
  6. chaîne RAG avec sources
  7. mémoire conversationnelle
  8. démonstration
- `evaluation_rag.ipynb` : F1 BERTScore du pipeline sur le jeu d'évaluation
- `data/dataset_eval/` : jeu d'évaluation fourni
- `run.sh` : installation et exécution du notebook

## Lancer le projet

Dans la Cloud Sandbox Blent :

```bash
git clone https://github.com/jeremieflahaut/blent-assistant-rag-dic.git
cd blent-assistant-rag-dic
./run.sh
```

`run.sh` installe et démarre Ollama, télécharge le modèle `mistral-small3.2:24b` (15 Go),
installe les dépendances avec uv, puis exécute `pipeline_rag.ipynb` en enregistrant ses sorties
dans le fichier. Au premier lancement, le modèle d'embedding `intfloat/multilingual-e5-large`
(2,2 Go) est aussi téléchargé. On peut relancer le script sans risque : les étapes déjà faites
sont sautées.

Le serveur Ollama reste démarré après le script : on peut ensuite ouvrir le notebook dans
VS Code ou Jupyter, avec le noyau de l'environnement `.venv`, et poser d'autres questions.

Pour poser une question dans une conversation :

```python
config = {"configurable": {"thread_id": "conversation-1"}}
etat = assistant.invoke({"messages": [("user", "Quelle est la classe de risque du fonds Amundi CAC 40 ?")]}, config)
print(etat["messages"][-1].content)
```

Une question posée ensuite avec le même `thread_id` tient compte de l'historique ; un autre
`thread_id` ouvre une nouvelle conversation.

### Autre modèle

La variable `OLLAMA_MODEL` remplace le modèle par défaut, dans le script comme dans le notebook.
Par exemple, sur une machine avec peu de mémoire GPU :

```bash
OLLAMA_MODEL=ministral-3:3b ./run.sh
```

## Évaluer le pipeline

Après `./run.sh` :

```bash
TQDM_DISABLE=1 uv run --with nbconvert jupyter nbconvert --to notebook --execute --inplace evaluation_rag.ipynb
```

Les 619 questions prennent environ 50 minutes dans la Cloud Sandbox. Les réponses sont enregistrées au fur
et à mesure dans `reponses_<version>.json` : après une interruption, la même commande reprend où elle
s'était arrêtée. Pour un essai rapide, ajouter `NB_QUESTIONS=10` devant la commande.

Résultat avec `mistral-small3.2:24b` : **F1 BERTScore de 74,3 %** (précision 71,3 %, rappel 78,0 %).

## Prérequis

Linux, `curl`, Python 3.11 et un GPU NVIDIA avec environ 16 Go de mémoire pour
`mistral-small3.2:24b`.
