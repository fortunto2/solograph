# Makefile for solograph
# Usage: make help

.PHONY: help lint format check typecheck test hooks clean \
	ph-discover ph-enrich ph-profiles ph-merge ph-csv ph-pipeline ph-status \
	rust-build rust-test rust-check rust-install docker-search

RUST := cargo --quiet
RUST_MANIFEST := --manifest-path rust/Cargo.toml

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

# --- Code Quality ---

lint: ## Run ruff linter (with auto-fix)
	uvx ruff check --fix src/

format: ## Run ruff formatter
	uvx ruff format src/

check: ## Run all checks without modifying files (CI-friendly)
	uvx ruff check src/
	uvx ruff format --check src/

typecheck: ## Run ty type-checker (informational)
	uvx ty check src/

# --- Testing ---

test: rust-build ## Python tests: the scrapers write, the Rust binary reads (built first)
	uv run --with pytest python -m pytest tests/ -v

# --- Rust core (rust/ → one `solograph` binary: MCP server, every read, http, scan/sync) ---

rust-build: ## Build the Rust core (release)
	$(RUST) build --release $(RUST_MANIFEST)

rust-test: ## Rust tests: unit + the MCP contract test over stdio
	$(RUST) test --release $(RUST_MANIFEST)

rust-check: ## cargo fmt --check + clippy -D warnings
	$(RUST) fmt $(RUST_MANIFEST) --check
	$(RUST) clippy --release --all-targets $(RUST_MANIFEST) -- -D warnings

# cargo leaves the binary linker-signed (flags adhoc,linker-signed); launchd killed mcp-http
# started from one with OS_REASON_CODESIGNING (5 Dec 2026), a plain ad-hoc signature starts.
# Signed in a staging root, then moved in: the running servers keep their old inode.
rust-install: ## Install the binary to ~/.solo/bin/solograph
	$(RUST) install --locked --path rust/solograph --root $(HOME)/.solo/.install --force
	codesign --force --sign - $(HOME)/.solo/.install/bin/solograph
	mkdir -p $(HOME)/.solo/bin
	mv -f $(HOME)/.solo/.install/bin/solograph $(HOME)/.solo/bin/solograph
	$(HOME)/.solo/bin/solograph --version

# --- Hooks ---

hooks: ## Install pre-commit hooks
	uvx pre-commit install

hooks-run: ## Run pre-commit on all files
	uvx pre-commit run --all-files

# --- Build ---

build: ## Build the Python package (the scrapers; solograph-cli)
	uv build

docker-search: ## Build the `solograph http` image (Dockerfile.search)
	docker build -f Dockerfile.search -t solograph-search .

clean: ## Remove build artifacts and caches
	rm -rf dist/ build/ *.egg-info
	find src -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true

# --- ProductHunt Pipeline ---

J ?= 3
D ?= 1.5
YEAR ?= 2026
FROM ?= $(YEAR)-01-01
TO ?=
LIMIT ?=
MIN_PTS ?= 5
MAX_PTS ?= 1000
MIN_UP ?= 5
MAX_UP ?= 700

ph-discover: ## Crawl PH leaderboard (FROM=2026-01-01 TO= J=3)
	scripts/ph-pipeline.sh discover -j $(J) -d $(D) $(if $(FROM),--from $(FROM)) $(if $(TO),--to $(TO)) $(if $(LIMIT),--limit $(LIMIT))

ph-enrich: ## Enrich API products with browser data (J=3)
	scripts/ph-pipeline.sh enrich -j $(J) -d $(D) $(if $(LIMIT),--limit $(LIMIT))

ph-profiles: ## Scrape maker/commenter profiles (J=3)
	scripts/ph-pipeline.sh profiles -j $(J) -d $(D) $(if $(LIMIT),--limit $(LIMIT))

ph-merge: ## Merge enriched + API data into final file
	scripts/ph-pipeline.sh merge

ph-csv: ## Generate filtered CSVs (MIN_PTS=5 MAX_PTS=1000 MIN_UP=5 MAX_UP=700)
	scripts/ph-pipeline.sh csv

ph-pipeline: ## Full pipeline: discover -> enrich -> profiles -> csv
	scripts/ph-pipeline.sh all -j $(J) -d $(D) $(if $(FROM),--from $(FROM)) $(if $(TO),--to $(TO)) $(if $(LIMIT),--limit $(LIMIT))

ph-status: ## Show current PH data file stats
	@scripts/ph-pipeline.sh status
