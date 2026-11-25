# camdl-scope v2 — dev/build/serve.
#
# API: FastAPI under uvicorn on :8800 (serves /api and, once built, web/dist).
# Web: Vite dev server with HMR, proxying /api -> :8800 during development.

API_HOST ?= 127.0.0.1
API_PORT ?= 8800

.PHONY: dev dev-api dev-web build serve test fixture types demo demo-bundle legacy

## dev: run API (reload) + Vite dev server together; Ctrl-C stops both
dev:
	@trap 'kill 0' INT TERM EXIT; \
	uv run uvicorn camdl_scope.api.app:app --reload --host $(API_HOST) --port $(API_PORT) & \
	( cd web && npm run dev ) & \
	wait

## dev-api: API only, with autoreload
dev-api:
	uv run uvicorn camdl_scope.api.app:app --reload --host $(API_HOST) --port $(API_PORT)

## dev-web: Vite dev server only (expects the API on :8800)
dev-web:
	cd web && npm run dev

## build: produce the production frontend bundle in web/dist
build:
	cd web && npm run build

## serve: build the frontend, then serve API + SPA on one port
serve: build
	uv run camdl-scope --host $(API_HOST) --port $(API_PORT)

## legacy: serve an old `results/fits` store with the last camdl-scope that reads it
##   make legacy STORE=../project/results/fits   (checks out tag results-layout into build/legacy)
LEGACY_REF ?= results-layout
legacy:
	@test -n "$(STORE)" || { echo "usage: make legacy STORE=path/to/results/fits"; exit 2; }
	@test -d build/legacy || git worktree add --detach build/legacy $(LEGACY_REF)
	@test -d build/legacy/web/dist || (cd build/legacy/web && npm ci && npm run build)
	cd build/legacy && uv run camdl-scope --store "$(abspath $(STORE))" --host $(API_HOST) --port $(API_PORT)

## test: Python test suite
test:
	uv run pytest -q

## fixture: (re)generate the deterministic golden fit store the tests read
fixture:
	uv run python -m tests.fixtures.make_golden_store

## types: regenerate web/src/api/types.ts from the FastAPI OpenAPI schema
types:
	uv run python -c "import json; from camdl_scope.api.app import app; print(json.dumps(app.openapi()))" > web/openapi.json
	cd web && npx --yes openapi-typescript openapi.json -o src/api/types.ts

## demo: serve API + SPA over the camdl-made scenario store (reachable on LAN/Tailscale)
##   Built by `make scenarios` (CAMDL_BIN) when missing; delete build/scenarios to rebuild.
demo: build
	@test -f build/scenarios/manifest.json || $(MAKE) scenarios
	uv run camdl-scope --host 0.0.0.0 --port 8800 --store build/scenarios/camdl-store

## demo-bundle: the static-demo frontend release asset (what CI attaches to a vN.N.N release)
##   make demo-bundle TAG=v0.1.0  ->  release/camdl-scope-demo-v0.1.0.tar.gz (+ .sha256)
##   Demo mode (VITE_DEMO=1) reads snap/api/... JSON instead of a backend; --base ./
##   makes every asset path relative so the bundle works at any subpath. No snap/
##   is included: pair it with scripts/make_demo_snapshot.py output.
TAG ?= $(shell git describe --tags --always --dirty)
demo-bundle:
	cd web && npm ci && VITE_DEMO=1 npm run build -- --base ./ --outDir dist-demo --emptyOutDir
	python3 scripts/pack_demo_bundle.py --dist web/dist-demo --tag $(TAG) --out-dir release

## scenarios: run camdl (CAMDL_BIN, default `camdl`) over tests/scenarios/inputs into build/scenarios
scenarios:
	uv run python -m tests.scenarios.scenarios generate

## scenario-snapshots: record every scenario view's API JSON into tests/scenarios/snapshots (commit the diff)
scenario-snapshots:
	uv run python -m tests.scenarios.scenarios snapshot

## gallery: screenshot every scenario view, light and dark -> build/scenarios/gallery/index.html
gallery: build
	uv run python -m tests.scenarios.scenarios gallery
