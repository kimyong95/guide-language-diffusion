# Everything comes from git, nothing from the local directory:
#   docker build -t guide-language-diffusion - < Dockerfile

FROM scratch AS repo
ADD https://github.com/kimyong95/guide-language-diffusion.git#main /

FROM ghcr.io/prefix-dev/pixi:0.86.0
WORKDIR /app

COPY --from=tailscale/tailscale:stable /usr/local/bin/tailscale /usr/local/bin/tailscaled /usr/local/bin/

COPY --from=repo /pyproject.toml /pixi.lock ./
RUN --mount=type=cache,target=/root/.cache pixi install --frozen

RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*

COPY --from=repo / ./

CMD ["jobs/sglang-server.sh"]
