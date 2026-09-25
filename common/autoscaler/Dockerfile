# ==============================================================
# autoscaler image  ->  research-autoscaler:1.0.0   (System B only)
# ==============================================================
ARG NODE_VERSION=20.18.1
ARG ALPINE_VERSION=3.20
FROM node:${NODE_VERSION}-alpine${ALPINE_VERSION}

ENV NODE_ENV=production
WORKDIR /app

COPY package.json ./
RUN npm install --omit=dev --no-audit --no-fund && npm cache clean --force

COPY index.js ./

# Needs root to access /var/run/docker.sock (start/stop instance containers)
CMD ["node", "index.js"]
