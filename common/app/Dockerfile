# syntax=docker/dockerfile:1.7
# ==============================================================
# common-app image  ->  research-common-app:1.0.0
# Shared, byte-identical by System A, System B (and C).
# ==============================================================

# Pinned: Node 20 LTS on Alpine 3.20. Change ONLY here to upgrade all systems.
# For bit-exact reproducibility also pin the digest:
#   FROM node:20.18.1-alpine3.20@sha256:<digest>
ARG NODE_VERSION=20.18.1
ARG ALPINE_VERSION=3.20
FROM node:${NODE_VERSION}-alpine${ALPINE_VERSION}

ENV NODE_ENV=production \
    NPM_CONFIG_UPDATE_NOTIFIER=false

WORKDIR /app

# Dependencies first (cached layer). npm ci = exact versions from package-lock.json.
COPY package.json package-lock.json ./
RUN npm ci --omit=dev && npm cache clean --force

# Application source
COPY src ./src

# Log directory, owned by the unprivileged 'node' user that ships with the image
RUN mkdir -p /app/logging/raw && chown -R node:node /app
USER node

EXPOSE 3001

# Uses $PORT so the same image works for instance1..N on different ports
HEALTHCHECK --interval=5s --timeout=3s --start-period=10s --retries=5 \
  CMD wget -qO- "http://localhost:${PORT:-3001}/health" >/dev/null || exit 1

CMD ["node", "src/server/index.js"]
