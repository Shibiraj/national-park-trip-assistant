# Corporate CA certs (optional, local-only)

If you're building this image behind a network that does TLS interception
(e.g. a corporate proxy like Zscaler), drop the proxy's root CA certificate
here as a `.crt` or `.pem` file before running `docker compose up --build`.
The Dockerfile merges anything in this folder into the image's trust store
automatically; if it's empty, that step is a no-op.

Nothing in this folder is committed to git (see `.gitignore`) — it's picked
up locally at build time only, so no corporate certificate ends up in this
public repo.
