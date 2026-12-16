#!/usr/bin/env bash
# Self-signed DEV certificate only. Production: real cert or TLS proxy
# (docs/deployment.md). Output dir is gitignored.
set -euo pipefail
DIR="${1:-data/tls}"
mkdir -p "$DIR"
openssl req -x509 -newkey rsa:2048 -nodes -days 365 \
  -keyout "$DIR/key.pem" -out "$DIR/cert.pem" \
  -subj "/CN=localhost" \
  -addext "subjectAltName=DNS:localhost,IP:127.0.0.1"
chmod 600 "$DIR/key.pem"
echo "Dev cert: $DIR/cert.pem  key: $DIR/key.pem"
echo "Run: SENTINEL_TLS_CERT=$DIR/cert.pem SENTINEL_TLS_KEY=$DIR/key.pem python -m src.api.server 8443"
