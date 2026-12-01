#!/usr/bin/env bash
# Create the P4 pod (run locally). Reads RUNPOD_API_KEY from ~/.runpod/cs2881.env.
#   scripts/runpod_create.sh            # A100 80GB, community cloud
set -euo pipefail
source ~/.runpod/cs2881.env
PUB=$(cat ~/.runpod/cs2881_ed25519.pub)
GPU=${GPU:-"NVIDIA A100 80GB PCIe"}
CLOUD=${CLOUD:-COMMUNITY}
read -r -d '' Q <<GQL || true
mutation { podFindAndDeployOnDemand(input: {
  cloudType: $CLOUD, gpuCount: 1, gpuTypeId: "$GPU",
  name: "cs2881-p4", imageName: "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04",
  containerDiskInGb: 60, volumeInGb: 150, volumeMountPath: "/workspace",
  ports: "22/tcp", startSsh: true,
  env: [{key: "PUBLIC_KEY", value: "$PUB"}]
}) { id desiredStatus costPerHr machine { gpuDisplayName } } }
GQL
curl -sS -H "Content-Type: application/json" -H "Authorization: Bearer $RUNPOD_API_KEY" \
  --data "$(python3 -c 'import json,sys; print(json.dumps({"query": sys.argv[1]}))' "$Q")" \
  https://api.runpod.io/graphql
echo
