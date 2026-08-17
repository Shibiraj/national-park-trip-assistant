FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Optional: trust any corporate CA certs dropped into certs/ (e.g. a
# TLS-intercepting proxy like Zscaler), so outbound calls to Groq/Hugging
# Face work behind such a network. No-op if certs/ is empty. See certs/README.md.
COPY certs/ /tmp/certs/
RUN python - <<'PY'
import certifi, glob, pathlib
extra = sorted(glob.glob("/tmp/certs/*.crt")) + sorted(glob.glob("/tmp/certs/*.pem"))
bundle = pathlib.Path(certifi.where()).read_bytes()
for path in extra:
    bundle += b"\n" + pathlib.Path(path).read_bytes()
pathlib.Path("/etc/ssl/certs/combined-ca-bundle.pem").write_bytes(bundle)
PY
ENV SSL_CERT_FILE=/etc/ssl/certs/combined-ca-bundle.pem

COPY . .

# Docker/local runs use .env, not Streamlit secrets - create an empty
# secrets.toml so Streamlit finds a valid (if empty) file instead of
# logging "No secrets found" on every startup. app.py validates the actual
# required keys from .env itself and errors clearly if they're missing.
RUN mkdir -p .streamlit && touch .streamlit/secrets.toml

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
