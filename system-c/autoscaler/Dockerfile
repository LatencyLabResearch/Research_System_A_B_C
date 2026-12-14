FROM node:20.18.1-alpine3.20
WORKDIR /app
COPY package.json ./
RUN npm install --omit=dev
COPY index.js policy.js ./
CMD ["node","index.js"]
