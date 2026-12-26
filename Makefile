# SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
# SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
# SPDX-FileCopyrightText: Copyright Contributors to the Sentin8:Infer
# SPDX-License-Identifier: Apache-2.0

# Makefile - sentin8-infer (service repo, RS §4.5)
#
# Self-contained dev controls for THIS service. Sources the root .env for
# fleet env, guarantees the dev infra, and uses an ABSOLUTE
# binary-prefix chain. Binary paths are enrollment-recorded
# (captain:binary:{type}).

SHELL := /bin/bash
CARGO ?= cargo

# This service's identity (from service-registration.json).
SERVICE_TYPES := sentin8:infer
# Trimmed-boot pin (RS §4.5.1-4): this service + acme - the ONE
# boot-relevant cross-service peer (TLS certs). Everything else fails
# open (RS §5.1).
BOOT_PIN := sentin8:acme,sentin8:infer

# Cargo profile flag: empty = dev/debug (default), --release = release.
RELEASE ?=
PROFILED := build start stop upgrade status
PROFILE := $(if $(RELEASE),release,debug)

# Accelerator opt-in (DESIGN invariant 7): the DEFAULT build is CPU-only and
# portable to any host. Set CUDA=1 to compile the CUDA backend into this
# binary - it needs the NVIDIA toolkit (`nvcc`) on the BUILD host, and the
# result still boots CPU-only where no GPU/driver is present (cudarc uses
# dlopen, so device::select falls back to CPU). The service prefers the GPU
# automatically whenever one is available.
#
# Toolkit discovery: the toolkit root is NOT hardcoded - it comes from
# CUDA_HOME, else `nvcc` on PATH, else the conventional /usr/local/cuda
# symlink. CUDARC_CUDA_VERSION pins cudarc's toolkit-version gate to the
# newest version it knows (13.4) because newer toolkits (e.g. 13.5) are
# runtime-compatible but not yet in cudarc's table; override it if you run
# an older toolkit that cudarc lists explicitly.
CUDA ?=
CUDA_HOME ?= $(shell if command -v nvcc >/dev/null 2>&1; then dirname $$(dirname $$(command -v nvcc)); elif [ -d /usr/local/cuda ]; then echo /usr/local/cuda; fi)
CUDA_VERSION_OVERRIDE ?= 13040
CARGO_FEATURES := $(if $(CUDA),--features cuda,)
CUDA_ENV := $(if $(CUDA),CUDA_HOME=$(CUDA_HOME) CUDA_PATH=$(CUDA_HOME) PATH=$(CUDA_HOME)/bin:$$PATH CUDARC_CUDA_VERSION=$(CUDA_VERSION_OVERRIDE),)

# Layout anchors. CLI_DIR is the sibling sentin8-cli checkout (platform
# group); a system-installed sentin8-cli is the last-resort fallback.
TREE_ROOT := $(abspath ../..)
GROUP := $(abspath ..)
PLATFORM := $(TREE_ROOT)/sentin8
CLI_DIR := $(abspath ../sentin8-cli)
ROOT_ENV := $(TREE_ROOT)/.env
CLI_BIN := $(firstword $(wildcard $(CLI_DIR)/target/$(PROFILE)/sentin8-cli))
ifeq ($(CLI_BIN),)
CLI_BIN := $(shell command -v sentin8-cli 2>/dev/null)
endif
CLI_RUN = $(if $(CLI_BIN),$(CLI_BIN),cargo run $(RELEASE) --quiet --manifest-path $(CLI_DIR)/Cargo.toml --bin sentin8-cli --)

# Absolute binary-prefix chain for captain spawning: this repo's
# target/$(PROFILE) first, then every platform service repo's
# target/$(PROFILE) (cwd-independent - RS §4.5.1-1).
PREFIX_DIRS := $(CURDIR)/target/$(PROFILE) \
	$(foreach d,$(wildcard $(PLATFORM)/sentin8-*),$(if $(wildcard $(d)/target/$(PROFILE)),$(d)/target/$(PROFILE),))
space := $(empty) $(empty)
PREFIX := $(subst $(space),:,$(strip $(PREFIX_DIRS)))

# Catalog-path hardening (RS §4.5.1): make every root-.env CATALOG_PATHS
# entry absolute, then append the platform group's catalog if missing.
define catalog_fix
if [ -n "$$SENTIN8_CAPTAIN_CATALOG_PATHS" ]; then \
	ABS=""; oldIFS=$$IFS; IFS=','; \
	for p in $$SENTIN8_CAPTAIN_CATALOG_PATHS; do \
		case "$$p" in /*) ABS="$$ABS$$p," ;; *) ABS="$$ABS$(TREE_ROOT)/$$p," ;; esac; \
	done; IFS=$$oldIFS; \
	export SENTIN8_CAPTAIN_CATALOG_PATHS="$${ABS%,}"; \
fi
endef
# Run-dir pinning (RS §4.5.1-2): ONE absolute run dir for the whole tree.
define run_dir_fix
export SENTIN8_RUN_DIR="$(if $(XDG_RUNTIME_DIR),$(XDG_RUNTIME_DIR)/sentin8,$(TREE_ROOT)/tmp/sentin8)"; \
export SENTIN8_LOG_DIR="$(TREE_ROOT)/logs"; \
export SENTIN8_CAPTAIN_SOCK="$(SENTIN8_RUN_DIR)/captain.sock"
endef
# Infra guarantee (RS §4.5.1-5): PG 18 + Valkey are HARD deps.
define infra_check
INFRA_OK=""; \
for p in 5432 6379; do (echo > /dev/tcp/127.0.0.1/$$p) 2>/dev/null && INFRA_OK="$$INFRA_OK$$p"; done; \
INFRA_UP=$$(case "$$INFRA_OK" in *5432*6379*) echo yes;; *) echo no;; esac); \
if [ "$$INFRA_UP" != "yes" ]; then \
	echo "-> dev infra down - starting PG 18 + Valkey (RS §2.2.1)"; \
	docker compose -f $(PLATFORM)/docker-compose.yml up -d >/dev/null || exit 1; \
	for i in $$(seq 1 30); do \
		pg=vk=0; (echo > /dev/tcp/127.0.0.1/5432) 2>/dev/null && pg=1; (echo > /dev/tcp/127.0.0.1/6379) 2>/dev/null && vk=1; n=$$((pg+vk)); \
		[ "$$n" -ge 2 ] && break; \
		sleep 1; \
	done; \
fi
endef
# Key resolution shared by stop/upgrade/key (RS §4.5.1-3): parse the
# captain services table - rows whose first column is this service's
# type, printing the KEY column (second-to-last field = ip:port).
define resolve_keys
export SENTIN8_RUN_DIR="$(if $(XDG_RUNTIME_DIR),$(XDG_RUNTIME_DIR)/sentin8,$(TREE_ROOT)/tmp/sentin8)"; export SENTIN8_LOG_DIR="$(TREE_ROOT)/logs"; export SENTIN8_CAPTAIN_SOCK="$(SENTIN8_RUN_DIR)/captain.sock"; types="$(SERVICE_TYPES)"; keys=""; \
for t in $$types; do \
	rows=$$($(CLI_RUN) captain services --no-infra 2>/dev/null | awk -v t="$$t" '$$1==t {print $$(NF-1)}'); \
	keys="$$keys $$rows"; \
done; \
keys=$${keys# }
endef
.PHONY: help build test lint clean start stop restart upgrade key status enroll \
	$(PROFILED:%=%-release) $(PROFILED:%=%-debug)

help: ## Show this help
	@echo "sentin8-infer (service: sentin8:infer)"
	@grep -E '^[a-z-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

build: ## cargo build (dev profile; RELEASE=--release for release; CUDA=1 for the CUDA backend)
	@$(CUDA_ENV) $(CARGO) build $(RELEASE) $(CARGO_FEATURES)

test: ## cargo test
	@$(CARGO) test

lint: ## cargo fmt -- --check
	@$(CARGO) fmt -- --check

clean: ## cargo clean
	@$(CARGO) clean
	@rm -rf logs tmp .tmp

start: ## Start THIS service: infra + trimmed boot if captain is down; idempotent otherwise
	@test -f $(ROOT_ENV) || { echo "ERROR: no root env - create $(ROOT_ENV) (copy .env.example)" >&2; exit 1; }
	@if [ -z "$(CLI_BIN)" ] && [ ! -f "$(CLI_DIR)/Cargo.toml" ]; then \
		echo "ERROR: sentin8-cli not found - clone the platform group or install it" >&2; exit 1; fi
	export SENTIN8_PG_POOL_MAX=$${SENTIN8_PG_POOL_MAX:-8}; \
	set -a; . $(ROOT_ENV); set +a; \
	$(call run_dir_fix); \
	$(call infra_check); \
	if $(CLI_RUN) captain services --no-infra >/dev/null 2>&1; then \
		echo "-> captain running - starting sentin8:infer via API (idempotent)"; \
		$(CLI_RUN) captain start sentin8:infer; \
	else \
		echo "-> captain down - trimmed boot: $(BOOT_PIN)"; \
		export SENTIN8_SERVICES="$(BOOT_PIN)"; \
		$(CLI_RUN) captain start; \
	fi

stop: ## Stop THIS service's instance(s); captain + rest of the fleet stay up
	@$(resolve_keys); \
	if [ -z "$$keys" ]; then echo "(sentin8:infer): not running"; exit 0; fi; \
	for k in $$keys; do \
		echo "-> stopping $$k"; \
		$(CLI_RUN) captain stop-instance "$$k" || exit 1; \
	done

restart: stop start ## stop + start THIS service only

upgrade: build ## Rolling-upgrade THIS service to the locally built binary
	@$(resolve_keys); \
	if [ -z "$$keys" ]; then echo "ERROR: sentin8:infer has no running instance - make start first" >&2; exit 1; fi; \
	echo "-> upgrading keys: $$keys"; \
	$(CLI_RUN) captain upgrade-instance $$keys

key: ## Print this service's live instance key(s) (sentin8:infer/ip:port)
	@$(resolve_keys); \
	if [ -z "$$keys" ]; then echo "(sentin8:infer): no running instance" >&2; exit 1; fi
	@echo "$$keys" | tr ' ' '\n'

status: ## Fleet rows for THIS service type
	@$(resolve_keys) >/dev/null; $(CLI_RUN) captain services -t $(firstword $(SERVICE_TYPES))

enroll: ## Register this repo (composable enrollment, RS §6)
	@$(CLI_RUN) vertical enroll $(CURDIR)

# Profile wrappers - make foo-release == RELEASE=--release make foo (§4.5).
$(PROFILED:%=%-release):
	@$(MAKE) --no-print-directory RELEASE=--release $(patsubst %-release,%,$@)

$(PROFILED:%=%-debug):
	@$(MAKE) --no-print-directory RELEASE= $(patsubst %-debug,%,$@)
