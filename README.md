# AI-SENTRY

**AI SENTRY** – A cybersecurity tool to detect adversarial attacks on AI models used in banking (fraud detection & loan approval).

### Goal
Monitor AI predictions and raise alerts when behavior deviates from normal (possible poisoning or evasion attack).

### Novelty
Custom 15-feature behavioral logs that capture how the AI "thinks" for each decision.

### Current Structure
- `data/`          → raw datasets + logs
- `models/`        → saved models & baseline stats
- `notebooks/`     → EDA & experiments
- `src/`           → modular code (data loading, modeling, logging, attacks, monitoring, reporting)
- `app/`           → Streamlit dashboard
- `config/`        → settings (YAML)

### Quick Start (for team)

1. Clone repo
   ```bash
   git clone https://github.com/pranya13/AI-SENTRY.git
   cd AI-SENTRY