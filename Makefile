# Uses docker if the daemon is reachable, otherwise rootless podman.
COMPOSE := $(shell docker info >/dev/null 2>&1 && echo "docker compose" || echo "podman-compose")
PY := .venv/bin/python

.PHONY: db-up db-down db-logs psql install lock typecheck init bootstrap train recommend serve worker publish test lint check test-db test-db-down audit audit-install reset up down app-dev build logs

db-up:        ; $(COMPOSE) up -d db
db-down:      ; $(COMPOSE) down
db-logs:      ; $(COMPOSE) logs -f db
psql:         ; podman exec -it malrec-db psql -U malrec -d malrec
install:      ; python3 -m venv .venv && $(PY) -m pip install -q --require-hashes -r requirements-dev.lock && $(PY) -m pip install -q --no-deps -e .
init:         ; $(PY) -m malrec.cli init
bootstrap:    ; $(PY) -m malrec.cli sync all
train:        ; $(PY) -m malrec.cli train
recommend:    ; $(PY) -m malrec.cli recommend
serve:        ; $(PY) -m malrec.cli serve --reload
worker:       ; $(PY) -m malrec.cli worker        # background tasks (or TASKS_INLINE=true)
publish:      ; MSG="$(MSG)" scripts/publish.sh          # master -> public repo (see the script)
test:         ; .venv/bin/pytest -q
lint:         ; .venv/bin/ruff check src tests
# Before a merge: lint, types, then the whole suite on a throwaway database
# (make test-db), where a test that cannot reach it fails instead of skipping.
check: lint typecheck ; DATABASE_URL=$(TEST_DB_URL) MALREC_REQUIRE_DB=1 .venv/bin/pytest -q
typecheck:    ; npx -y pyright@1.1.390 --pythonpath .venv/bin/python     # pyrightconfig.json; must stay at 0
# code-quality and security audit; findings, not a gate (scripts/audit.sh)
audit-install: ; $(PY) -m pip install -q --require-hashes -r requirements-audit.lock
audit:        ; scripts/audit.sh

# Exact versions with hashes. Edit the ranges in pyproject.toml, then run this
# on purpose; the images install requirements.lock and nothing newer.
LOCK_OPTS := --generate-hashes --python-version 3.15 --python-platform x86_64-manylinux_2_28 --no-header
lock:
	.venv/bin/uv pip compile pyproject.toml $(LOCK_OPTS) -o requirements.lock
	.venv/bin/uv pip compile pyproject.toml --extra dev -c requirements.lock $(LOCK_OPTS) -o requirements-dev.lock
	.venv/bin/uv pip compile pyproject.toml --extra audit -c requirements.lock $(LOCK_OPTS) -o requirements-audit.lock

# Full stack in containers: database, API and web app on :3000.
# `down` first because podman-compose will otherwise recreate containers from
# the previously tagged image and silently run stale code.
up:
	$(COMPOSE) down 2>/dev/null || true
	$(COMPOSE) up -d --build
down:         ; $(COMPOSE) down
logs:         ; $(COMPOSE) logs -f api app
build:        ; $(COMPOSE) build

# A throwaway Postgres for the tests: same image as the stack, no volume,
# its own port, migrated. Tests create and remove their own rows, so they
# never run against a database that matters (make test-db-down drops it).
CONTAINER := $(shell docker info >/dev/null 2>&1 && echo docker || echo podman)
DB_IMAGE := $(shell sed -n 's/^ *image: *\(.*pgvector.*\)$$/\1/p' docker-compose.yml)
TEST_DB_URL := postgresql://malrec:malrec@127.0.0.1:5434/malrec
test-db:
	$(CONTAINER) rm -f malrec-testdb >/dev/null 2>&1 || true
	$(CONTAINER) run -d --rm --name malrec-testdb -p 127.0.0.1:5434:5432 \
		-e POSTGRES_USER=malrec -e POSTGRES_PASSWORD=malrec -e POSTGRES_DB=malrec \
		-e POSTGRES_INITDB_ARGS="--locale=C --encoding=UTF8" \
		--tmpfs /var/lib/postgresql/data $(DB_IMAGE) >/dev/null
	@# over TCP: the entrypoint's first, socket-only server is not the real one
	until $(CONTAINER) exec malrec-testdb pg_isready -q -h 127.0.0.1 -U malrec; do sleep 1; done
	DATABASE_URL=$(TEST_DB_URL) PYTHONPATH=src $(PY) -m malrec.cli init
test-db-down: ; $(CONTAINER) rm -f malrec-testdb

# Frontend against a locally-run API (make serve in another shell).
app-dev:      ; cd app && npm install && npm run dev

# Wipes the database volume. Everything must be refetched afterwards.
reset:
	$(COMPOSE) down -v && $(COMPOSE) up -d db

# ------------------------------------------------------- remote server --
# A remote host for deployment and experiments. Everything there runs in its
# own compose project, bound to loopback (or a private address) only, and never
# touches the host's other containers or volumes. Set DEV to its ssh target,
# here or in an untracked .make.local (DEV := user@host).
-include .make.local
DEV     ?= user@your-server
DEV_DIR ?= /opt/malrec
# the repository itself (a directory, or a file in a worktree), .venv (a
# symlink in a worktree), the local make and publish settings, a local
# .claude directory and audit reports stay here
RSYNC_EXCLUDES := --exclude .venv --exclude app/node_modules/ --exclude app/dist/ \
	--exclude __pycache__/ --exclude .pytest_cache/ --exclude .ruff_cache/ \
	--exclude '*.tsbuildinfo' --exclude .env --exclude malrec.dump \
	--exclude .git --exclude .make.local --exclude .publish.local --exclude /audit/ \
	--exclude .claude/ --exclude .venv-ui --exclude /sim-shots/ --exclude /graphify-out/ \
	--exclude /experiments/bench/data/ --exclude /experiments/bench/dump/

.PHONY: dev-sync dev-up dev-lab dev-test bench-sync bench bench-baseline bench-snapshot dev-ps dev-logs

# code only; the dev .env (VPN bind address, secrets) lives on the server.
# Files arrive owned by the remote user (root), not by the local uid: cron
# and deploy run the scripts as root, so nobody else may own them. Files removed
# here stay there (no --delete: .env, backups and logs live in that directory).
# cron runs from /opt/malrec, so the testing branch never goes there.
dev-sync:
	@[ "$$(git rev-parse --abbrev-ref HEAD)" != testing ] || [ "$(DEV_DIR)" != /opt/malrec ] || \
		{ echo "dev-sync would put the testing branch into the live tree $(DEV_DIR); set DEV_DIR"; exit 1; }
	rsync -az --no-owner --no-group $(RSYNC_EXCLUDES) ./ $(DEV):$(DEV_DIR)/

# migrations checked on a backup copy first, a fresh dump before they run;
# a deploy that does not start or get healthy rolls back (scripts/deploy.sh)
dev-up: dev-sync
	ssh $(DEV) '$(DEV_DIR)/scripts/deploy.sh'

# e.g. make dev-lab CMD="python -u -m experiments.bench --help"
dev-lab: dev-sync
	ssh -t $(DEV) 'cd $(DEV_DIR) && docker compose --profile lab run --rm lab $(CMD)'

# the test suite on the server, with the locked dev tools, against a copy of
# last night's backup - never the live database (scripts/test_on_copy.sh)
dev-test: dev-sync
	ssh $(DEV) '$(DEV_DIR)/scripts/test_on_copy.sh'

# The ranking benchmark (experiments/bench.py): frozen data, production code,
# compared with experiments/bench/baseline.json. Run before merging any
# ranking change; exit 1 means something got measurably worse. The baseline
# has 300 whole lists and frozen live tables, so every run has them too. In a
# tree of its own ($(BENCH_DIR), with the snapshot and the ranker caches), so
# any branch can be measured and the live one is not touched. More arguments:
#   make bench ARGS="--unread --tag x- --arm a:discover_novelty_weight=1.5"
BENCH_DIR ?= /opt/malrec-testing
BENCH = ssh $(DEV) 'cd $(BENCH_DIR) && docker compose -p malrec -f docker-compose.yml --env-file $(DEV_DIR)/.env --profile lab run --rm --no-deps -T --user root lab python -u -m experiments.bench --whole 300 --freeze
bench-sync:
	rsync -az --no-owner --no-group $(RSYNC_EXCLUDES) ./ $(DEV):$(BENCH_DIR)/
bench: bench-sync
	$(BENCH) $(ARGS)'
bench-baseline: bench-sync
	$(BENCH) --save-baseline'
	scp -q $(DEV):$(BENCH_DIR)/experiments/bench/baseline.json experiments/bench/baseline.json
bench-snapshot: bench-sync
	$(BENCH) --snapshot'

dev-ps:
	ssh $(DEV) 'docker ps --filter name=malrec --format "{{.Names}}\t{{.Status}}\t{{.Ports}}"'

# ------------------------------------------------ end-to-end simulation --
# The real frontend on the real API, signed in as one account, on a copy of
# the database (scripts/sim.sh, experiments/sim_api.py): `make sim-up` (the
# copy from the newest backup, SIM_FRESH=--fresh for a new one; SIM_USER=...
# for another account than the server's MALREC_USER), then `make sim-tunnel`
# and `make sim-ui` in two shells - the app at http://127.0.0.1:5173 - and
# `make sim-shots` for screenshots as a phone and a desktop browser
# (SIM_ARGS='--search "frieren" --only phone'). `make sim-down` when done:
# the copy holds account data.
SIM_PORT ?= 18000
.PHONY: sim-up sim-down sim-status sim-tunnel sim-ui sim-shots
sim-up: dev-sync
	ssh $(DEV) '$(if $(SIM_USER),SIM_USER=$(SIM_USER) )$(DEV_DIR)/scripts/sim.sh up $(SIM_FRESH)'
sim-down:   ; ssh $(DEV) '$(DEV_DIR)/scripts/sim.sh down'
sim-status: ; ssh $(DEV) '$(DEV_DIR)/scripts/sim.sh status'
sim-tunnel: ; ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8000:127.0.0.1:$(SIM_PORT) $(DEV)
sim-ui:     ; cd app && ./node_modules/.bin/vite --host 127.0.0.1 --port 5173 --strictPort
.venv-ui/bin/python:
	python3 -m venv .venv-ui && .venv-ui/bin/pip install -q selenium==4.52.0
sim-shots: .venv-ui/bin/python
	.venv-ui/bin/python experiments/ui_sim.py --out sim-shots $(SIM_ARGS)

dev-logs:
	ssh $(DEV) 'cd $(DEV_DIR) && docker compose logs -f --tail 50 api app'
