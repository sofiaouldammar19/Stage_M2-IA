cat > README.md << 'EOF'
# stage_llm

Projet de stage de fin d'études sur les modèles de langage (LLM) : génération, fine-tuning et évaluation.

## Structure du projet

- `scripts/` : scripts principaux
- `training/` : code d'entraînement / fine-tuning
- `generation/` : génération de texte
- `evaluation/` : évaluation des modèles
- `concepts/`, `analyse_conc/` : analyses
- `models/` : poids des modèles (non versionnés, voir .gitignore)
- `data/` : données (non versionnées, voir .gitignore)

## Installation

```bash
pip install -r requirements_env_full_ft.txt
```

## Remarques

Les dossiers `models/`, `data/` et `logs/` ne sont pas inclus dans le dépôt
car trop volumineux. Ils doivent être recréés ou téléchargés séparément.
EOF