# --- build ---------------------------------------------------------------
FROM docker.io/library/node:26.15.1-alpine@sha256:5f34ae846dc28d3666d2929d94301a3cf79ca946c36f467525ee869dfb171e33 AS build
WORKDIR /app
COPY package.json package-lock.json* ./
RUN npm ci --no-audit --no-fund
COPY tsconfig.json vite.config.ts index.html ./
COPY src ./src
COPY public ./public
RUN npm run build

# --- serve ---------------------------------------------------------------
FROM docker.io/library/nginx:1.31.0-alpine@sha256:2f07d83bf561b506400dc183b1b2003803e39efbd22451f848adaba14d28c7c7
# Alpine's fixes up to this day; a new date takes the newer ones in (the layer
# is cached otherwise). The daily scan builds without them, or it would read
# fixes that are not served yet (.github/workflows/vulnerabilities.yml)
ARG ALPINE_FIXES=2027-01-01
RUN [ -z "$ALPINE_FIXES" ] || apk upgrade --no-cache
COPY --from=build /app/dist /usr/share/nginx/html
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY security-headers.conf /etc/nginx/security-headers.conf
EXPOSE 80
HEALTHCHECK --interval=30s --timeout=4s --start-period=10s \
    CMD wget -qO- http://127.0.0.1/ >/dev/null || exit 1
