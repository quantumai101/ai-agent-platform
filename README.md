![AI Agent Platform Header](images/header.png)
# 🤖 AI Agent Workforce Platform

> 5 AI Digital Employees covering every Senior AI Engineer task — production-ready code for Azure + Databricks.

## Agents

| Agent | Role | JD Tasks |
|-------|------|----------|
| NOVA | Infrastructure Agent | Build & deploy AI APIs, SLIs/SLOs |
| AXIOM | Data Pipeline Agent | Delta Lake pipelines, governance, privacy |
| FORGE | MLOps Agent | CI/CD for models, MLflow, feature stores, rollback |
| AEGIS | Security Agent | Prompt protection, PII filtering, RBAC |
| SCRIBE | Documentation Agent | ADRs, runbooks, API docs, onboarding |

## Quick Start

```bash
# 1. Clone
git clone [https://github.com/quantumai101/ai-agent-platform](https://github.com/quantumai101/ai-agent-platform)
cd ai-agent-platform

# 2. Install
pip install -r requirements.txt

# 3. Set env vars
cp .env.example .env

# 4. Run all agents (dry-run)
python orchestrator.py --dry-run

# 5. Deploy all agents
python orchestrator.py
Project Structure
ai-agent-platform/
├── agents/
│   ├── nova_infrastructure_agent.py    # FastAPI RAG service
│   ├── axiom_data_pipeline_agent.py    # Databricks Delta + Unity Catalog
│   ├── forge_mlops_agent.py            # MLflow CI/CD
│   ├── aegis_security_agent.py         # Prompt guard + PII filter
│   └── scribe_docs_agent.py            # Auto-generate docs
├── orchestrator.py                     # Master coordinator
└── README.md
Built for the Senior AI Engineer role — ASX200 Enterprise.

