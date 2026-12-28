# The operator console: built with pnpm, then served by an unprivileged nginx that also
# proxies the gateway's public routes, so the browser talks to one origin.
# Built by Compose with the extra build context `nginx` = infrastructure/nginx.

# Base images are pinned by digest; rebuild on a new digest when the image scan asks for it.
FROM node:26.15.1-alpine@sha256:5f34ae846dc28d3666d2929d94301a3cf79ca946c36f467525ee869dfb171e33 AS build
WORKDIR /web
COPY package.json pnpm-lock.yaml pnpm-workspace.yaml .pnpmfile.cjs ./
# The pnpm version has one home, `packageManager`; Node no longer ships Corepack to read it.
# hadolint ignore=DL3016
RUN npm install --global "$(node -p "require('./package.json').packageManager")" \
    && pnpm install --frozen-lockfile
COPY . .
RUN pnpm run build

FROM nginxinc/nginx-unprivileged:1.31.7-alpine@sha256:b5047b9b76845eac124358373c6852377c52e4b05834a47647e955dd91cb8f1e AS runtime
USER root
RUN apk upgrade --no-cache
USER 101
COPY --from=nginx default.conf /etc/nginx/conf.d/default.conf
COPY --from=nginx site.inc headers.inc proxy.inc /etc/nginx/cogniboiler/
COPY --from=nginx --chmod=0755 40-cogniboiler-tls.sh /docker-entrypoint.d/40-cogniboiler-tls.sh
COPY --from=build /web/dist /usr/share/nginx/html
EXPOSE 8080 8443
