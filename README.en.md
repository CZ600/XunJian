<p align="center">
  <img src="docs/images/banner-en.png" alt="XunJian: forward-looking regulatory inquiry risk assessment" />
</p>

<p align="center">
  English · <a href="README.md">简体中文</a>
</p>

<p align="center">Python · FastAPI · AgentScope · LightGBM · React · SQLite</p>

XunJian reads a listed company's periodic report, assesses how likely the company is to receive a regulatory inquiry letter after disclosure, and writes an assessment report in which every finding can be checked line by line. A LightGBM model sets the baseline inquiry probability, agents in four stages verify the findings and collect evidence, and the signals are fused into an overall risk rating.

![Assessment report](docs/images/ui-report.png)

## How it works

![Four-stage workflow](docs/images/workflow-en.png)

| Stage | What it does | Output |
| --- | --- | --- |
| Risk hypothesis | Reads the company profile and industry position, and combines the risk catalog, industry benchmarks and inquiry probability into lines of inquiry | Risk hypotheses with source citations |
| Risk verification | Checks each line against the report and the verification standards | Risk points, each backed by fact claims |
| Evidence tracing | Independently reviews claims and reasoning, and retrieves similar historical inquiry cases | Accepted risk points and similar cases |
| Report generation | Fuses the quantitative probability with the risk signals into a rating | Overall risk rating and assessment report |

Before a conclusion moves on to the next stage, it is broken into fact claims that can be verified on their own, and each claim is tied to passages of the report. In one full run on a sample company, 6 risk hypotheses converged into 10 risk points, supported by 52 fact claims, 123 source citations with section and page numbers, and 37 similar historical cases.

## Interface

The interface is in Chinese.

<p align="center">
  <img src="docs/images/ui-console.png" width="49%" alt="Task console" />
  <img src="docs/images/ui-new-task.png" width="49%" alt="New assessment" />
</p>
<p align="center"><sub>Task console · New assessment</sub></p>

![Risk hypotheses and risk points](docs/images/ui-risks.png)

![Evidence tracing](docs/images/ui-evidence.png)

Every risk point expands to its verification verdict, fact claims and the cited source passages.

## Why XunJian

**Accurate.** In a same-model comparison over 400 periodic reports, XunJian reaches 90.9% accuracy and an F1 of 68.8%.

**Stable.** Run the same report three times and the verdicts agree 99.07% of the time. The rating is driven by a quantitative probability and by evidence that has been checked claim by claim, so repeated runs converge on the same result.

**Traceable.** Every risk point is split into independently verifiable fact claims. Each claim is tied to the report text with its section and page, and similar cases that were inquired historically are attached alongside.

**Ready to run.** The repository ships the full filings of 10 sample companies, 4,785 historical inquiry letters and a trained quantitative model. Point it at an OpenAI-compatible endpoint and the whole workflow runs. The web app, CLI, HTTP API and MCP server share one workflow.

## Benchmarks

### Same model, four approaches

![Same model, four approaches](docs/images/eval-same-model-en.png)

| Approach | Accuracy | F1 | Run-to-run agreement |
| --- | ---: | ---: | ---: |
| **XunJian** | **90.9%** | **68.8%** | **99.07%** |
| LLM direct answer | 44.0% | 27.7% | 61.21% |
| Pi (general-purpose agent) | 30.6% | 31.4% | 75.23% |
| DeepSeek Harness | 30.9% | 32.5% | 78.04% |

400 periodic reports (64 positive / 336 negative). All four approaches use the same LLM and the same prompt; each report is run 3 times independently and decided by majority vote. XunJian scores 78.0% precision and 61.5% recall.

### 344 annual reports

![344 annual reports benchmark](docs/images/eval-bench344-en.png)

| Approach | Valid runs | Accuracy | F1 | AUC | Top-decile recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| XunJian (dots3) | 344 | **92.4%** | **66.7%** | **0.892** | 59.1% |
| XunJian (DeepSeek-V4.1-Flash) | 337 | 91.1% | 61.5% | 0.890 | 52.4% |
| LightGBM quantitative model | 344 | 91.6% | 59.2% | 0.886 | **61.4%** |
| Pi (general-purpose agent) | 344 | 78.5% | 43.9% | 0.775 | 38.6% |
| LLM direct answer | 344 | 74.1% | 38.6% | 0.746 | 34.1% |
| DeepSeek Harness | 288 | 47.2% | 28.3% | — | — |

The label is whether an inquiry letter arrived within 60 days of disclosure (44 positive / 300 negative). Top-decile recall is the share of positive cases captured by the 10% of reports ranked highest by inquiry probability. Pi and the LLM direct answer ran on mimo-v2.5; DeepSeek Harness ran on dots3 and only returns a 0/1 verdict.

### Case retrieval

The case library holds 4,785 inquiry letters and 29,497 structured results. With hybrid vector and BM25 retrieval plus a primary-category filter, 78.8% of the top 10 results match the secondary category; semantic retrieval alone reaches 55.1%.

## Quick start

You need Python 3.12, [uv](https://docs.astral.sh/uv/), Node.js and pnpm.

```bash
git clone https://github.com/CZ600/XunJian.git
cd XunJian
cp .env.example .env
```

Fill in three model settings in `.env`: `XUNJIAN_OPENAI_BASE_URL`, `XUNJIAN_OPENAI_API_KEY` and `XUNJIAN_MODEL_NAME`. Then install the dependencies, build the frontend and start:

```bash
uv sync
cd front
pnpm install --frozen-lockfile
pnpm build
cd ..
uv run python server.py
```

Open http://127.0.0.1:8000, sign in with admin / `Xunjian@2026`, pick a sample company and create an assessment.

It also runs without the web interface:

```bash
uv run xunjian --company-code 000036.SZ --company-name 华联控股股份有限公司   # CLI assessment
uv run xunjian-mcp                                                             # MCP server
uv run --env-file .env python -m xunjianagent.api                              # HTTP API only
```

See [docs/deployment.md](docs/deployment.md) for building the Windows portable edition, which starts by double-clicking `xunjian.exe`.

## Sample data

| Resource | Location | Content |
| --- | --- | --- |
| Company library | `var/mineru_testset/mineru_testset_content.sqlite3` | Full filings of 10 sample companies (about 19 MB) |
| Case library | `results.sqlite3` | 4,785 inquiry letters with structured results |
| Quantitative model | `xunjianagent/LightGBM/` | LightGBM model, 89 features and training data |
| Risk priors and industry benchmarks | `xunjianagent/risk_hypothesis/data/` | Risk catalog, priors and industry benchmarks |

Semantic case retrieval relies on a vector index at `var/case-index/` (about 114 MB), built from the case library:

```bash
uv run python scripts/indexing/build_case_index.py
```

To add more companies or import your own inquiry cases, see [scripts/README.md](scripts/README.md) (Chinese).

## Project layout

```text
XunJian/
├── front/            # React frontend
├── xunjianagent/     # Python backend
│   ├── api/          # web service, auth, task REST, SSE
│   ├── workflow/     # workflow state and executors
│   ├── risk_hypothesis/ risk_verification/ evidence_tracing/ report_generation/
│   │                 # agents, prompts and tools of the four stages
│   ├── tools/        # agent tools
│   ├── sources/      # company library, case library and retrieval
│   ├── skills/       # verification skill packs
│   ├── evolution/    # self-evolution
│   ├── LightGBM/     # inquiry probability model (code, data, models)
│   └── dev/          # development E2E command line
├── tests/            # backend tests
├── scripts/          # offline scripts: index building, backtesting
├── build/            # PyInstaller packaging
├── docs/             # architecture, API, running and deployment docs
├── results.sqlite3   # case library
└── var/              # sample company library; runtime databases and indexes (not committed)
```

## Tests

The backend tests need neither network access nor model credentials:

```bash
uv run python -m pytest -m "not real_api"
```

Frontend:

```bash
cd front
pnpm lint
pnpm build
```

## Documentation

The documents below are written in Chinese.

- [Running guide](docs/running.md): configuration, startup, sign-in and troubleshooting
- [API service](docs/api.md): endpoints, authentication and environment variables
- [Architecture and agent responsibilities](docs/architecture.md)
- [Windows portable edition](docs/deployment.md)
- [MCP integration](docs/mcp-dsh.md)
- [Stage-by-stage development E2E](docs/agents/development-e2e.md)
- [Frontend notes](front/README.md)
- [Offline scripts](scripts/README.md)
