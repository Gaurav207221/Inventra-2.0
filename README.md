# Inventra 2.0

**AI-assisted inventory management system built with Python and Streamlit.**

Inventra 2.0 brings day-to-day inventory operations, inventory analysis, forecasting, and an AI-assisted Copilot into one application. It is being developed with an emphasis on reliable database-backed information, controlled tool execution, and human review of business recommendations.

> **Project status:** Active development. The latest local test run reported by the project owner was **699 passed, 2 subtests passed** (`python -m pytest -q`, 38.50 seconds). This is a point-in-time result; rerun the suite after making changes.

---

## 1. What Inventra does

Inventra is intended to help a business keep track of products and stock, record sales and stock movements, manage suppliers and purchase orders, and understand inventory risks.

### Main application capabilities

- **Products:** maintain product details and identifiers such as SKU and barcode.
- **Inventory:** view stock levels and record stock receiving, removal, and adjustments.
- **Sales:** record and review sales information.
- **Suppliers:** maintain supplier records.
- **Purchase orders:** manage purchase orders and incoming stock.
- **Forecasting:** estimate future demand using available sales history.
- **Inventory Intelligence:** analyze sales velocity, stock coverage, reorder needs, stockout risk, overstock, slow-moving items, and seasonality.
- **Business Recommendations:** present advisory restock, sales-trend, and product-performance recommendations.
- **AI Copilot:** interpret inventory questions and coordinate supported read-oriented tools while keeping inventory facts grounded in application data.
- **Reports and dashboards:** display operational summaries and provide supported exports.
- **Multi-organization support:** separate organization-owned records through organization-aware data handling.

The exact pages and available actions are defined by the current application code. This overview is not a substitute for checking the implementation before changing a workflow.

---

## 2. Technology stack

| Area | Technology | Role |
|---|---|---|
| Programming language | Python | Application and business logic |
| User interface | Streamlit | Web-based application interface |
| Database | SQLite (local development) | Persistent local application data |
| ORM | SQLAlchemy | Database models, queries, and sessions |
| Schema migrations | Alembic | Versioned database schema changes |
| Data analysis | Pandas, NumPy, scikit-learn, SciPy | Data processing and analytical functionality |
| AI orchestration | LangChain, LangGraph | Optional model/provider and agent-graph integration |
| Local language model | Ollama | Local development-time model provider |
| Validation | Pytest | Automated regression tests |
| Version control | Git and GitHub | Source history and collaboration |

The exact dependency versions are maintained in `requirements.txt`.

---

## 3. Project structure

The main folders in the repository are organized by responsibility:

```text
Inventra_Production/
│
├── app.py                 # Streamlit application entry point
├── requirements.txt       # Python dependencies
├── alembic.ini            # Alembic configuration
├── .streamlit/            # Streamlit application configuration
│
├── assistant/             # Copilot, providers, routing, tools, and agent logic
├── components/            # Reusable interface components
├── core/                  # Shared core application functionality
├── database/              # Database connection, initialization, and base setup
├── datasets/              # Demo and analytical datasets
├── intelligence/          # Inventory intelligence logic
├── migrations/            # Alembic migration environment and versions
├── models/                # SQLAlchemy ORM models
├── pages/                 # Streamlit application pages
├── scripts/               # Utility and data-loading scripts
├── services/              # Business logic and application services
├── tests/                 # Automated tests
└── ui/                    # Shared UI and theme utilities
```

Local runtime files such as the SQLite database, virtual environment, secrets, caches, and backups should not be committed to source control.

---

## 4. Architecture overview

At a high level, a user interacts with the Streamlit interface. Pages and reusable components call application services. Services apply business rules and use the database layer and SQLAlchemy models to read or update application records.

```text
User
  │
  ▼
Streamlit UI (app.py, pages/, components/, ui/)
  │
  ▼
Application services (services/)
  │                  │
  │                  └── AI Copilot / inventory intelligence
  ▼                              │
Database layer (database/, models/) ◄── assistant/, intelligence/
  │
  ▼
SQLite during local development
```

This is a conceptual view, not a complete call graph. Consult the current source code before modifying dependencies between modules.

### Database and migrations

- Local SQLite database files are stored under `data/` by the current database connection configuration.
- The default database filename is `inventra.db`, giving the local path `data/inventra.db`.
- `INVENTRA_DB_FILE` can override the database filename used under the data directory.
- SQLAlchemy provides the engine, sessions, and ORM mapping.
- Alembic manages schema migrations. Do not manually edit the database schema or delete the local database as a substitute for applying a migration.
- The local database and test databases are excluded from Git.

At the last database health check shared for this project, `PRAGMA integrity_check` returned `ok`, `PRAGMA foreign_key_check` returned no violations, and Alembic reported revision `5b727231ab70` as the current head. These values may change as migrations are added.

---

## 5. Multi-organization support and tenant-isolation status

Inventra includes organization-aware registration, user administration, and data-access controls. The multi-organization implementation checkpoint documented the following design:

- The first registrant becomes the organization's Admin; public registration does not allow a user to choose their own role.
- Admin-created users inherit the acting Admin's organization, and user administration is scoped to that organization.
- Organization ownership is represented across users, products, suppliers, sales, sale items, purchase orders, purchase-order items, inventory, inventory movements, and audit logs.
- Tenant-bound UI sessions and the Copilot execution context carry the authenticated organization ID. The Copilot tool registry is intended to use a trusted execution context and an organization-bound session.
- Startup requires an explicit Alembic migration when an existing database has an older schema; the legacy-data migration creates a default organization and backfills existing business records.

### Important verification caveat

An earlier multi-organization checkpoint audit identified several items that required follow-up before production use:

- Some SQLite `organization_id` columns were nullable at the database DDL level even though the ORM expected ownership for new records.
- Composite foreign keys preventing cross-organization parent/child references had not yet been installed in that checkpoint.
- Existing global SKU/barcode uniqueness constraints prevented different organizations from reusing the same identifiers.
- Tenant ORM query hooks did not automatically protect raw SQL, SQLAlchemy Core-only queries, newly created sessions, or every non-UI service entry point. Those paths require explicit review and tenant binding.
- A complete audit of all service entry points, pages, and future APIs was still required.

These are **historical findings from the supplied checkpoint documents**, not a definitive statement about the current migration head. The project later recorded an additional ownership-enforcement migration, and the latest database check shared by the owner reported Alembic revision `5b727231ab70` as the head. Review the actual migrations and current schema to confirm which earlier gaps have been closed; do not assume that reaching the migration head alone proves tenant isolation is production-safe.

The older tenant test report recorded four foundation tests passing and a successful migration test on a disposable database copy, but also recorded two product/supplier regression failures caused by fixtures that omitted `organization_id`; its full-suite run was blocked by missing dependencies in that separate environment. These historical results are superseded neither by nor equivalent to the owner's later full-suite result of 699 passed and 2 subtests passed. Before onboarding real organizations, run current tenant-specific tests and explicit cross-tenant access tests against the current code and schema.

**Production rule:** Do not treat multi-organization support as production-certified until database constraints, service/query coverage, tenant-aware test fixtures, cross-tenant isolation tests, migrations, and backup/recovery have all been verified on the current revision.

---

## 6. Inventory Intelligence

The Phase 6 implementation notes describe an analytical layer that builds on sales history and current stock information.

### Main analytical outputs

- Sales velocity, including units per eligible calendar day and positive-sales-day velocity.
- Forecast quality and history-quality checks.
- Statistical safety-stock estimates.
- Reorder-point and suggested-replenishment calculations.
- Estimated stockout dates based on current stock and sufficiently reliable forecast demand.
- Overstock and slow-moving stock indicators.
- Dead-stock **candidates** for manual review.
- Weekday and recurring month-of-year seasonality analysis.

### Important calculation and safety rules

- Demand-based replenishment should use only a `USABLE` sales history and a valid `success` or `baseline` forecast. Lower-quality or insufficient history requires manual review; minimum-stock rules remain active.
- The documented statistical safety-stock formula is `Z × daily-demand standard deviation × √supplier lead time`. The target service level defaults to 95% in the Phase 6 notes, with a fixed-days fallback when reliable variability is unavailable.
- The documented reorder-point formula is `forecast daily demand × supplier lead time + safety stock`.
- Unknown purchase-order arrival dates are not assumed to prevent a stockout.
- A dead-stock result is only a candidate, not proof of zero demand. The documented rule requires no recorded sales during the observation period, the product to have existed throughout that period, and no stockout event during that period.
- Weekday analysis requires at least 56 days. Recurring month-of-year seasonality requires at least 24 distinct months.
- The Phase 6 analysis is documented as read-only: it does not update stock, create purchase orders, or change sales records.

---

## 7. Business Recommendation Engine

The Phase 7 notes describe a deterministic, advisory recommendation service that consumes Phase 6 inventory-intelligence output.

Documented capabilities include:

- Prioritizing critical inventory ahead of high, medium, and informational recommendations.
- Reusing Phase 6 adjusted suggested quantities rather than implementing a second reorder calculation.
- Considering eligible incoming purchase-order quantities.
- Avoiding automatic recommended quantities for products that require manual review.
- Identifying declining sales by comparing completed units across adjacent equal-length periods (the documented default decline threshold is 20%).
- Identifying high performers from the top 20% by completed-sales revenue among products with positive completed sales in the current period.
- Showing recommendation priority, action, supporting reasons, metrics, confidence, and review flags.

The recommendation engine is advisory. Supplier evidence must not be invented, and a person should review recommendations before making purchasing decisions. The Phase 7 notes state that the engine does not modify inventory, sales, suppliers, purchase orders, or the database schema.

---

## 8. AI Copilot

The Copilot is designed to help users ask inventory-related questions in natural language and route supported requests to controlled application tools.

### Documented capabilities and design decisions

- Natural-language routing for product information, product-specific stock risk, low-stock questions, out-of-stock questions, and recent-sales requests.
- Product lookup and clarification when a product name is ambiguous.
- Support for compound requests, such as identifying low-stock products and summarizing recent sales, where the supported tool plan allows it.
- Structured request understanding and conversation-context propagation through the graph state.
- A validated tool-planning and execution path with authorization checks.
- Bounded tool calls and bounded query/result sizes.
- Privacy-conscious execution tracing that records safe metadata rather than raw user queries, arguments, or result payloads.
- Deterministic database-backed handlers remain the source of inventory facts; an LLM response must not be treated as the authoritative inventory record.

### Provider configuration

The repository includes `.env.ollama.example` as an example local configuration. It specifies an Ollama provider, the `qwen2.5:3b` model, a local Ollama base URL, and configuration values for timeouts, temperature, retries, and optional graph behavior.

- Ollama is a local development option and requires the Ollama service and configured model to be available on the same machine.
- The documented provider interface preserves a `generate(messages) -> str` contract.
- Deterministic behavior and fallback handling are important safeguards when an optional model provider is unavailable or fails.
- The project owner has previously indicated that further external-LLM integration work should remain paused pending discussion. Treat external provider activation and production credentials as pending until that work is explicitly resumed.
- Never commit `.env`, API keys, passwords, or `.streamlit/secrets.toml`.

Do not enable write-capable Copilot tools without a separate security review and explicit authorization design.

---

## 9. User interface and reports

The UI theme notes describe a shared visual system implemented through `ui/theme.py`:

- Deep navy workspace sidebar.
- Pale blue-grey grid background.
- White panels and KPI cards.
- Blue primary actions and understated borders.
- Compact uppercase section labels and Manrope/DM Sans typography with system sans-serif fallbacks.

The same notes describe an overview with database-derived metrics and page shortcuts, plus read-only report snapshots for inventory, sales, and purchase orders with CSV export. Google Fonts are an optional remote enhancement. The theme update does not change inventory business services or write to the database.

---

## 10. Set up Inventra locally (Windows)

Run these commands from the project root in PowerShell.

### 1. Create a virtual environment

```powershell
python -m venv venv
```

### 2. Activate it

```powershell
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks script activation, use the execution-policy approach approved for your machine rather than changing system-wide settings unnecessarily.

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Configure optional local Ollama

Use `.env.ollama.example` as a reference for the local Ollama environment variables. Keep real environment files local and untracked. Confirm the application's provider configuration and local Ollama service are set up before selecting the Ollama provider.

### 5. Start the application

```powershell
streamlit run app.py
```

Streamlit prints the local address in the terminal. Open that address in your browser.

---

## 11. Run tests and checks

Activate the project virtual environment, move to the project root, and run:

```powershell
python -m pytest -q
```

Other useful checks include:

```powershell
python -m compileall -q assistant database intelligence models services
alembic current
```

The latest test result reported by the project owner during the Git preparation process was:

```text
699 passed, 2 subtests passed in 38.50s
```

Earlier phase-package notes contain smaller, phase-specific test counts from separate build environments. Those historical counts are not the current full-suite result. Always use the result from the latest local run when reporting project health.

---

## 12. Git and repository hygiene

The repository should contain application source, tests, migration scripts, safe configuration examples, and reviewed synthetic demo data.

Do **not** commit:

- `.env` files containing local configuration or secrets.
- `.streamlit/secrets.toml`.
- SQLite databases (`*.db`, `*.sqlite`, `*.sqlite3`) or database backups.
- Virtual environments (`venv/`, `.venv/`, `env/`).
- Python caches, test caches, logs, and temporary files.
- Private or real customer/supplier data.

The safe `.env.ollama.example` template may be committed; actual `.env` files must remain local. Review every dataset before committing it and retain only synthetic or otherwise approved data.

Typical development workflow:

1. Make and test changes locally in VS Code.
2. Review `git status` and the staged diff.
3. Commit a focused change.
4. Push to the appropriate GitHub branch.
5. Deploy only after confirming the target branch and environment configuration.

---

## 13. Deployment considerations

Deployment is a separate configuration step; a successful local run does not by itself make the application production-ready.

- **Database persistence:** the current local configuration uses SQLite under `data/`. A cloud host may use an ephemeral filesystem. Do not rely on a local SQLite file on an ephemeral host for business data that must survive restarts or redeployments. Select and test a persistent database/storage design before using real business data.
- **Ollama networking:** `http://localhost:11434` refers to the machine running the application. It will not automatically reach the developer's computer from a hosted Streamlit deployment. A hosted environment needs a reachable, secured model endpoint or must leave the optional Copilot provider disabled.
- **Secrets:** configure production credentials through the hosting platform's secret manager. Do not put secrets in source code, README files, Git commits, or public repository settings.
- **Runtime compatibility:** verify the host's supported Python version and the compatibility of the pinned dependencies in `requirements.txt` before deployment.
- **Tenant isolation:** verify organization-level access controls and data separation in the deployed environment before onboarding multiple organizations.

A production deployment should not be considered ready until database persistence, secrets, model-provider connectivity, migrations, tenant isolation, and backup/recovery have been tested.

---

## 14. Development history and current focus

The supplied phase documents record the following development themes. They describe implementation packages and changes over time; they are not a guarantee that every historical package note is independently verified against every later revision.

| Phase / workstream | Documented focus |
|---|---|
| UI theme update | Shared visual language, overview metrics, and read-only report snapshots |
| Phase 3 | LangChain adapter for the configured Ollama provider while preserving the provider interface and deterministic default |
| Phase 4 | Natural-language intent routing, product lookup/risk/out-of-stock handling, graph state contracts, clarification, and routing regression fixes |
| Phase 5 | Tool argument policy, bounded tool execution/results, output validation, authorization boundary, and privacy-safe tracing |
| Phase 6 | Advanced inventory intelligence, forecast quality, safety stock, stockout estimates, classification, and seasonality |
| Phase 7 | Deterministic business recommendations based on inventory intelligence and completed sales |
| Database reliability fixes | Lazy model registration and ORM mapper initialization to avoid import/mapper registration problems |

The current project focus previously shared by the owner is the **GenAI Inventory Copilot and actionable inventory insights**. The owner also asked to pause further external-LLM integration work until discussing it with an instructor. Update this section when that decision changes or a new milestone is completed.

### Suggested next development checks

- Keep the full test suite green after each meaningful change.
- Validate the Streamlit pages in a real browser, not only by syntax compilation and unit tests.
- Reconfirm Copilot deterministic fallback and tool authorization after changes to routing, providers, or graph execution.
- Verify inventory-intelligence calculations with realistic but synthetic data and manual-review edge cases.
- Complete persistent database and hosting design before deploying with real business data.

---

## 15. Project maintenance

Keep this README as the primary project documentation. When architecture, setup commands, dependencies, migrations, or deployment decisions change, update the relevant section here. Historical audit and patch notes should be retained in a separate archive outside the application repository rather than presented as current setup instructions.

---

**Inventra 2.0 — Smarter, safer inventory management.**
