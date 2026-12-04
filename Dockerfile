# HEE with the pinned Lean toolchain and a prebuilt Mathlib, for grading answers with `hee eval --lean`.
#   docker build -t hee .
#   docker run --rm -v "$PWD:/work" -w /work hee eval --release release --answers model.jsonl --lean
FROM python:3.12-slim

LABEL org.opencontainers.image.source="https://github.com/Halley-Lab/hee" \
      org.opencontainers.image.description="Humanity's Endless Exam: verifiers and the Lean/Mathlib checker" \
      org.opencontainers.image.licenses="MIT"

RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl git \
 && rm -rf /var/lib/apt/lists/*

ENV ELAN_HOME=/opt/elan \
    PATH=/opt/elan/bin:$PATH \
    HEE_LEAN_PROJECT=/opt/hee/lean
RUN curl -sSfL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh \
    | sh -s -- -y --no-modify-path --default-toolchain none

# Lean toolchain and Mathlib (prebuilt .olean cache): the slow layer, rebuilt only when lean/ changes.
WORKDIR /opt/hee
COPY lean/ lean/
RUN cd lean && lake exe cache get \
 && printf 'import Mathlib\n#check Nat.Prime\n' > /tmp/Smoke.lean \
 && lake env lean /tmp/Smoke.lean && rm /tmp/Smoke.lean

COPY pyproject.toml README.md LICENSE ./
COPY hee/ hee/
COPY docs/ docs/
RUN pip install --no-cache-dir -e ".[science]"

WORKDIR /work
ENTRYPOINT ["hee"]
CMD ["--help"]
