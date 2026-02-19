# 🤖 AI Agent Workforce Platform

> **5 AI Digital Employees** covering every Senior AI Engineer task — production-ready code for Azure + Databricks.

## Agents

| Agent | Role | JD Tasks |
|-------|------|----------|
| **NOVA** | Infrastructure Agent | Build & deploy AI APIs, SLIs/SLOs |
| **AXIOM** | Data Pipeline Agent | Delta Lake pipelines, governance, privacy |
| **FORGE** | MLOps Agent | CI/CD for models, MLflow, feature stores, rollback |
| **AEGIS** | Security Agent | Prompt protection, PII filtering, RBAC |
| **SCRIBE** | Documentation Agent | ADRs, runbooks, API docs, onboarding |

## Quick Start

```bash
# 1. Clone
git clone https://github.com/YOUR_USERNAME/ai-agent-platform
cd ai-agent-platform

# 2. Install
pip install -r requirements.txt

# 3. Set env vars (copy and fill in)
cp .env.example .env

# 4. Run all agents (dry-run to validate config)
python orchestrator.py --dry-run

# 5. Deploy all agents
python orchestrator.py

# 6. Run a single agent
python orchestrator.py --agent aegis

# 7. List all agents and their JD tasks
python orchestrator.py --list
```

## Project Structure

```
ai-agent-platform/
├── agents/
│   ├── nova_infrastructure_agent.py   # FastAPI RAG service + SLO watchdog
│   ├── axiom_data_pipeline_agent.py   # Databricks Delta + Unity Catalog
│   ├── forge_mlops_agent.py           # MLflow CI/CD + auto-rollback
│   ├── aegis_security_agent.py        # Prompt guard + PII filter + RBAC
│   └── scribe_docs_agent.py           # Auto-generate docs from codebase
├── tests/
│   └── test_agents.py                 # Full pytest suite (80%+ coverage)
├── .github/
│   └── workflows/
│       └── ci-cd.yml                  # GitHub Actions: lint→test→deploy
├── orchestrator.py                    # Master coordinator for all agents
├── requirements.txt
└── README.md
```

## Environment Variables

| Variable | Used By | Description |
|----------|---------|-------------|
| `ANTHROPIC_API_KEY` | NOVA, SCRIBE | Anthropic Claude API key |
| `AZURE_OPENAI_ENDPOINT` | NOVA | Azure OpenAI endpoint URL |
| `AZURE_OPENAI_KEY` | NOVA | Azure OpenAI key (or use managed identity) |
| `ADLS_ROOT` | AXIOM | Azure Data Lake Storage root URL |
| `EVENTHUB_CONN_STR` | AXIOM | Event Hub connection string for audit |
| `MLFLOW_TRACKING_URI` | FORGE | MLflow tracking server URI |
| `AZURE_ML_WORKSPACE` | FORGE | Azure ML workspace name |
| `CONTENT_SAFETY_ENDPOINT` | AEGIS | Azure Content Safety endpoint |
| `CONTENT_SAFETY_KEY` | AEGIS | Azure Content Safety key |
| `DOCS_OUTPUT_DIR` | SCRIBE | Output dir for generated docs |

## Running Tests

```bash
pytest tests/ -v --cov=agents --cov-report=term-missing
```

## CI/CD

GitHub Actions pipeline (`.github/workflows/ci-cd.yml`) runs automatically on push:

1. **Lint** — ruff + mypy
2. **Tests** — pytest with 80% coverage gate
3. **Security** — bandit + pip-audit
4. **Dry run** — config validation
5. **Docker** — build + push to ACR *(main branch only)*
6. **Staging** — deploy to AKS staging
7. **Production** — deploy with manual approval gate

---

*Built for the Senior AI Engineer role — ASX200 Enterprise.*
