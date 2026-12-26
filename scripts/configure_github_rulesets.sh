#!/usr/bin/env bash
# Copyright 2026 ZipSR-MLX Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Idempotent GitHub Repository Rulesets configurator for `a2o-labs/zipsr-mlx`.
# Matches live `a2o-labs/zipsr-adamw` rulesets (`main-protection` and
# `release-tag-protection`). Default mode is `--dry-run` (zero mutations).
# Pass `--apply` explicitly to send POST/PUT requests via `gh api`.
set -euo pipefail

REPO="a2o-labs/zipsr-mlx"
MODE="solo-maintainer"
APPLY=0
CREATE_TEAM=0

usage() {
  cat <<'EOF'
Usage: configure_github_rulesets.sh [OPTIONS]

Options:
  --repo OWNER/REPO       Target GitHub repository (default: a2o-labs/zipsr-mlx)
  --solo-maintainer       Admin bypass (`actor_id=5, bypass_mode=always`) matching live
                          a2o-labs/zipsr-adamw rulesets while enforcing PR/CI/CODEOWNERS
  --team-mode             Zero bypass actors on main
  --create-team           Also ensure Visible `@ORG/maintainers` team with explicit
                          repository `maintain` permission
  --dry-run               Print REST payloads only without mutating GitHub (default)
  --apply                 Apply payloads via `gh api` (requires admin token)
  -h, --help              Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --repo)
      REPO="${2:?missing value for --repo}"
      shift 2
      ;;
    --solo-maintainer)
      MODE="solo-maintainer"
      shift
      ;;
    --team-mode)
      MODE="team-mode"
      shift
      ;;
    --create-team)
      CREATE_TEAM=1
      shift
      ;;
    --dry-run)
      APPLY=0
      shift
      ;;
    --apply)
      APPLY=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

ORG="${REPO%%/*}"
REPO_NAME="${REPO##*/}"

if [[ -z "${ORG}" || -z "${REPO_NAME}" || "${ORG}" == "${REPO_NAME}" ]]; then
  echo "ERROR: --repo must be in OWNER/REPO format, got: ${REPO}" >&2
  exit 2
fi

build_payloads() {
  python3 - "${MODE}" <<'PY'
import json
import sys

mode = sys.argv[1]

# GitHub Actions app ID binds required status checks exclusively to GitHub Actions.
GHA_INTEGRATION_ID = 15368

required_checks = [
    {"context": "lint-and-type", "integration_id": GHA_INTEGRATION_ID},
    {"context": "cpu-tests (py39)", "integration_id": GHA_INTEGRATION_ID},
    {"context": "cpu-tests (py311)", "integration_id": GHA_INTEGRATION_ID},
    {"context": "cpu-tests (py313)", "integration_id": GHA_INTEGRATION_ID},
    {"context": "package-smoke", "integration_id": GHA_INTEGRATION_ID},
    {"context": "codeql (python)", "integration_id": GHA_INTEGRATION_ID},
    {"context": "bandit", "integration_id": GHA_INTEGRATION_ID},
    {"context": "zizmor", "integration_id": GHA_INTEGRATION_ID},
    {"context": "dco-check", "integration_id": GHA_INTEGRATION_ID},
    {"context": "license-audit", "integration_id": GHA_INTEGRATION_ID},
]

admin_bypass = [
    {"actor_id": 5, "actor_type": "RepositoryRole", "bypass_mode": "always"}
]
main_bypass = admin_bypass if mode == "solo-maintainer" else []

main_protection = {
    "name": "main-protection",
    "target": "branch",
    "enforcement": "active",
    "conditions": {"ref_name": {"include": ["~DEFAULT_BRANCH"], "exclude": []}},
    "bypass_actors": main_bypass,
    "rules": [
        {"type": "deletion"},
        {"type": "non_fast_forward"},
        {
            "type": "pull_request",
            "parameters": {
                "required_approving_review_count": 1,
                "dismiss_stale_reviews_on_push": True,
                "require_code_owner_review": True,
                "require_last_push_approval": True,
                "required_review_thread_resolution": True,
                "require_extra_approval_for_unattributed_changes": True,
                "allowed_merge_methods": ["squash", "merge", "rebase"],
            },
        },
        {
            "type": "required_status_checks",
            "parameters": {
                "strict_required_status_checks_policy": True,
                "do_not_enforce_on_create": False,
                "required_status_checks": required_checks,
            },
        },
    ],
}

release_tag_protection = {
    "name": "release-tag-protection",
    "target": "tag",
    "enforcement": "active",
    "conditions": {"ref_name": {"include": ["refs/tags/v*"], "exclude": []}},
    "bypass_actors": admin_bypass,
    "rules": [
        {"type": "deletion"},
        {"type": "non_fast_forward"},
        {"type": "update"},
        {"type": "creation"},
    ],
}

print(json.dumps({
    "main-protection": main_protection,
    "release-tag-protection": release_tag_protection,
}, indent=2))
PY
}

PAYLOAD_FILE="$(mktemp)"
EXISTING_FILE="$(mktemp)"
trap 'rm -f "${PAYLOAD_FILE}" "${EXISTING_FILE}"' EXIT
build_payloads > "${PAYLOAD_FILE}"

echo "# repo=${REPO} mode=${MODE} apply=${APPLY} create_team=${CREATE_TEAM}"

if [[ "${CREATE_TEAM}" -eq 1 ]]; then
  TEAM_CREATE_JSON='{"name":"maintainers","description":"CODEOWNERS maintainers for A2O Labs","privacy":"closed"}'
  TEAM_PATCH_JSON='{"privacy":"closed"}'
  TEAM_PERM_JSON='{"permission":"maintain"}'
  if [[ "${APPLY}" -eq 0 ]]; then
    echo "# [DRY-RUN] Would ensure Visible org team @${ORG}/maintainers with explicit maintain permission"
  else
    command -v gh >/dev/null 2>&1 || { echo "ERROR: gh CLI required for --apply" >&2; exit 2; }
    if gh api "orgs/${ORG}/teams/maintainers" >/dev/null 2>&1; then
      gh api -X PATCH "orgs/${ORG}/teams/maintainers" --input - <<< "${TEAM_PATCH_JSON}" >/dev/null
    else
      gh api -X POST "orgs/${ORG}/teams" --input - <<< "${TEAM_CREATE_JSON}" >/dev/null
    fi
    gh api -X PUT "orgs/${ORG}/teams/maintainers/repos/${ORG}/${REPO_NAME}" --input - <<< "${TEAM_PERM_JSON}"
  fi
fi

if [[ "${APPLY}" -eq 0 ]]; then
  echo "# [DRY-RUN] Ruleset payloads (POST /repos/${REPO}/rulesets or PUT /repos/${REPO}/rulesets/<id>):"
  cat "${PAYLOAD_FILE}"
  exit 0
fi

command -v gh >/dev/null 2>&1 || { echo "ERROR: gh CLI required for --apply" >&2; exit 2; }

TEAM_INFO_FILE="$(mktemp)"
trap 'rm -f "${PAYLOAD_FILE}" "${EXISTING_FILE}" "${TEAM_INFO_FILE}"' EXIT
if ! gh api "orgs/${ORG}/teams/maintainers" > "${TEAM_INFO_FILE}" 2>/dev/null; then
  echo "ERROR: org team @${ORG}/maintainers missing or inaccessible while require_code_owner_review=true." >&2
  exit 1
fi
TEAM_PRIVACY="$(python3 - "${TEAM_INFO_FILE}" <<'PY'
import json, sys
print(json.load(open(sys.argv[1], encoding="utf-8")).get("privacy", ""))
PY
)"
if [[ "${TEAM_PRIVACY}" == "secret" ]]; then
  echo "ERROR: org team @${ORG}/maintainers has privacy=secret; CODEOWNERS requires Visible (privacy=closed)." >&2
  exit 1
fi

gh api --paginate --slurp "repos/${REPO}/rulesets" > "${EXISTING_FILE}"
for NAME in main-protection release-tag-protection; do
  ONE_PAYLOAD="$(python3 - "${PAYLOAD_FILE}" "${NAME}" <<'PY'
import json, sys
data = json.load(open(sys.argv[1], encoding="utf-8"))
print(json.dumps(data[sys.argv[2]]))
PY
)"
  EXISTING_ID="$(python3 - "${EXISTING_FILE}" "${NAME}" <<'PY'
import json, sys
pages = json.load(open(sys.argv[1], encoding="utf-8"))
items = [item for page in pages for item in (page if isinstance(page, list) else [page])]
target = sys.argv[2]
for item in items:
    if isinstance(item, dict) and item.get("name") == target:
        print(item["id"])
        break
PY
)"
  if [[ -n "${EXISTING_ID}" ]]; then
    echo "# UPDATE ${NAME} (id=${EXISTING_ID})"
    gh api -X PUT "repos/${REPO}/rulesets/${EXISTING_ID}" --input - <<< "${ONE_PAYLOAD}"
  else
    echo "# CREATE ${NAME}"
    gh api -X POST "repos/${REPO}/rulesets" --input - <<< "${ONE_PAYLOAD}"
  fi
done
