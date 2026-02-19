"""
SCRIBE - Documentation Agent
=============================
Auto-generates and maintains technical documentation:
architecture docs, API references, runbooks, ADRs, onboarding guides.

JD Tasks:
- Maintain documentation, runbooks, and architectural decision records
- Translate business and product requirements into well-scoped deliverables
"""

import os
import json
import logging
from pathlib import Path
from datetime import datetime, UTC
from typing import Optional
import anthropic

logging.basicConfig(level=logging.INFO, format="%(asctime)s [SCRIBE] %(levelname)s %(message)s")
logger = logging.getLogger("scribe")

DOCS_OUTPUT_DIR = Path(os.environ.get("DOCS_OUTPUT_DIR", "./generated_docs"))
MAX_FILES       = 50   # limit files sent to AI per run


# ── Codebase Scanner ──────────────────────────────────────────────────────────
class CodebaseScanner:
    """Scans a repository and returns a structured map of source files."""

    SOURCE_EXTENSIONS = [".py", ".ts", ".js", ".go", ".java", ".tf", ".yaml", ".yml"]
    IGNORE_DIRS       = {".git", "__pycache__", "node_modules", ".venv", "dist", "build"}

    def scan(self, repo_path: str) -> dict[str, str]:
        root = Path(repo_path)
        files: dict[str, str] = {}

        for ext in self.SOURCE_EXTENSIONS:
            for filepath in sorted(root.rglob(f"*{ext}")):
                if any(d in filepath.parts for d in self.IGNORE_DIRS):
                    continue
                if len(files) >= MAX_FILES:
                    break
                try:
                    files[str(filepath.relative_to(root))] = filepath.read_text(errors="replace")
                except Exception as exc:
                    logger.warning(f"Could not read {filepath}: {exc}")

        logger.info(f"Scanned {len(files)} files from {repo_path}")
        return files

    def format_for_prompt(self, files: dict[str, str], max_chars: int = 80_000) -> str:
        """Format file map as a prompt-friendly string, truncated to max_chars."""
        blocks, total = [], 0
        for path, content in files.items():
            block = f"### File: {path}\n```\n{content[:3000]}\n```\n"
            total += len(block)
            if total > max_chars:
                break
            blocks.append(block)
        return "\n".join(blocks)


# ── AI Document Generator ─────────────────────────────────────────────────────
class AIDocGenerator:
    """Uses Claude to generate documentation from codebase context."""

    def __init__(self):
        self.client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
        self.model  = "claude-sonnet-4-20250514"

    def _call(self, prompt: str, max_tokens: int = 4096) -> str:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text

    def generate_architecture_doc(self, codebase_context: str) -> str:
        logger.info("Generating architecture documentation...")
        prompt = f"""You are a senior solutions architect. Analyse this codebase and write
comprehensive architecture documentation in Markdown.

{codebase_context}

Include:
1. Executive system overview and design principles
2. Service dependency diagram (as Mermaid)
3. Data flow description
4. Technology stack table
5. Deployment architecture (Azure/Kubernetes)
6. Key architectural decisions and trade-offs

Output only Markdown."""
        return self._call(prompt)

    def generate_api_docs(self, codebase_context: str) -> str:
        logger.info("Generating API documentation...")
        prompt = f"""Extract all API endpoints from this codebase and generate a complete
OpenAPI 3.1 specification in YAML format.

{codebase_context}

Include paths, request/response schemas, authentication, error codes.
Output only valid YAML."""
        return self._call(prompt)

    def generate_adr(self, title: str, context: str, decision: str,
                     consequences: str, status: str = "Accepted") -> str:
        logger.info(f"Generating ADR: {title}")
        prompt = f"""Write a professional Architecture Decision Record (ADR) in Markdown.

Title: {title}
Status: {status}
Context: {context}
Decision: {decision}
Consequences: {consequences}

Use this structure:
# ADR-NNNN: <title>
## Status
## Context
## Decision
## Consequences
## Alternatives Considered

Output only Markdown."""
        return self._call(prompt, max_tokens=2000)

    def generate_runbook(self, alert_name: str, severity: str,
                         symptoms: list[str], causes: list[str]) -> str:
        logger.info(f"Generating runbook for alert: {alert_name}")
        prompt = f"""Write an on-call runbook in Markdown for the following alert.

Alert name: {alert_name}
Severity: {severity}
Symptoms: {json.dumps(symptoms)}
Known causes: {json.dumps(causes)}

Include:
1. Alert summary and SLA
2. Immediate triage steps (numbered)
3. Diagnosis decision tree
4. Common causes and fixes table
5. Escalation path
6. Post-incident action items

Output only Markdown."""
        return self._call(prompt, max_tokens=2500)

    def generate_onboarding_guide(self, architecture_doc: str,
                                   tech_stack: list[str]) -> str:
        logger.info("Generating engineer onboarding guide...")
        prompt = f"""Write a comprehensive onboarding guide for new engineers joining
an AI platform team. Base it on this architecture:

{architecture_doc[:3000]}

Tech stack: {', '.join(tech_stack)}

Include:
1. Day 1: Environment setup (exact shell commands)
2. Week 1 goals and tasks
3. How to run tests locally
4. Common workflows (feature branch, PR, review)
5. How to make first contribution
6. Troubleshooting common issues
7. Key contacts and Slack channels

Output only Markdown."""
        return self._call(prompt, max_tokens=3000)

    def business_to_deliverables(self, business_requirement: str) -> str:
        """Translate a business requirement into scoped technical deliverables."""
        logger.info("Translating business requirement to technical deliverables...")
        prompt = f"""You are a senior AI engineer. Translate the following business requirement
into a well-scoped technical specification with clear deliverables.

Business requirement:
{business_requirement}

Output a Markdown document containing:
1. Problem statement (technical framing)
2. Proposed solution architecture
3. Deliverables table (ID | Description | Effort | Owner | Done criteria)
4. Technical risks and mitigations
5. Dependencies and blockers
6. Definition of Done

Be specific, measurable, and realistic."""
        return self._call(prompt, max_tokens=3000)


# ── Documentation Suite Orchestrator ─────────────────────────────────────────
class DocSuiteOrchestrator:
    """
    Orchestrates generation of the full documentation suite for a repository.
    """

    def __init__(self, repo_path: str):
        self.repo_path = repo_path
        self.scanner   = CodebaseScanner()
        self.generator = AIDocGenerator()
        DOCS_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    def _save(self, filename: str, content: str):
        path = DOCS_OUTPUT_DIR / filename
        path.write_text(content)
        logger.info(f"Saved: {path}")

    def run(self):
        logger.info("═══ SCRIBE Documentation Suite Starting ═══")

        # 1. Scan codebase
        files   = self.scanner.scan(self.repo_path)
        context = self.scanner.format_for_prompt(files)

        # 2. Architecture docs
        arch_doc = self.generator.generate_architecture_doc(context)
        self._save("architecture.md", arch_doc)

        # 3. API reference
        api_doc = self.generator.generate_api_docs(context)
        self._save("api_reference.yaml", api_doc)

        # 4. ADR example
        adr = self.generator.generate_adr(
            title="Use RAG over Fine-tuning for Knowledge Grounding",
            context="We need LLM responses grounded in proprietary data with auditability.",
            decision="Use RAG (Azure AI Search + Azure OpenAI) instead of fine-tuning.",
            consequences=(
                "+ Faster iteration, no retraining cycles. "
                "+ Source citation supports auditability. "
                "- Requires embedding pipeline maintenance."
            ),
        )
        self._save("adr-0042-rag-vs-finetuning.md", adr)

        # 5. Runbook
        runbook = self.generator.generate_runbook(
            alert_name="RAGLatencyHigh / RAGErrorRateHigh",
            severity="P1 — 15-minute response SLA",
            symptoms=["p99 latency > 800ms", "Error rate > 1%", "503 responses"],
            causes=[
                "Azure OpenAI quota exhausted",
                "Embedding service OOM / pod crash",
                "Database connection pool exhaustion",
                "Recent bad deployment",
            ],
        )
        self._save("runbook-rag-service-degradation.md", runbook)

        # 6. Onboarding guide
        onboarding = self.generator.generate_onboarding_guide(
            architecture_doc=arch_doc,
            tech_stack=["Python", "FastAPI", "Azure OpenAI", "Databricks",
                        "MLflow", "Terraform", "Kubernetes", "Prometheus/Grafana"],
        )
        self._save("onboarding-new-engineers.md", onboarding)

        # 7. Index
        index = self._build_index()
        self._save("README.md", index)

        logger.info(f"═══ Documentation suite complete → {DOCS_OUTPUT_DIR} ✓ ═══")

    def _build_index(self) -> str:
        files = list(DOCS_OUTPUT_DIR.glob("*.md")) + list(DOCS_OUTPUT_DIR.glob("*.yaml"))
        links = "\n".join(f"- [{f.name}](./{f.name})" for f in sorted(files) if f.name != "README.md")
        return f"""# AI Platform Documentation

> Auto-generated by **SCRIBE** on {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}

## Documents

{links}

---
*Maintained by the AI Squad. For updates run `python agents/scribe_docs_agent.py`.*
"""


# ── Standalone ADR CLI ─────────────────────────────────────────────────────────
def create_adr_from_cli():
    """Quick helper to create a single ADR from the command line."""
    import argparse
    parser = argparse.ArgumentParser(description="SCRIBE: Generate an ADR")
    parser.add_argument("--title",        required=True)
    parser.add_argument("--context",      required=True)
    parser.add_argument("--decision",     required=True)
    parser.add_argument("--consequences", required=True)
    parser.add_argument("--status",       default="Proposed")
    args = parser.parse_args()

    gen = AIDocGenerator()
    adr = gen.generate_adr(args.title, args.context, args.decision,
                            args.consequences, args.status)
    slug = args.title.lower().replace(" ", "-")[:40]
    out  = DOCS_OUTPUT_DIR / f"adr-{slug}.md"
    DOCS_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out.write_text(adr)
    print(f"ADR saved to {out}")


if __name__ == "__main__":
    import sys
    if "--title" in sys.argv:
        create_adr_from_cli()
    else:
        repo = sys.argv[1] if len(sys.argv) > 1 else "."
        orchestrator = DocSuiteOrchestrator(repo_path=repo)
        orchestrator.run()
