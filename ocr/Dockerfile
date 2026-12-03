# OCR build image for the frozen corpus text (owner decision: image-only pages are OCRed,
# no manual fixing, every method reads the same output).
#
#   docker build -f ocr/Dockerfile -t tender-bench-ocr .      (run from the repo root)
#   docker run --rm -v "$PWD:/work" tender-bench-ocr bench fetch
#   docker run --rm -v "$PWD:/work" tender-bench-ocr bench ocr
#   docker run --rm -v "$PWD:/work" tender-bench-ocr bench lock
#
# Reproducibility: the build prints the tesseract version and the language list, and fails if
# a required language is missing. Each page row records the engine and its version. After the
# build, record the image digest next to the release asset:
#   docker image inspect tender-bench-ocr --format '{{.Id}}'
# To freeze the base image itself, replace the tag with a digest: python:3.12-slim-bookworm@sha256:<digest>
FROM python:3.12-slim-bookworm

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      tesseract-ocr tesseract-ocr-eng tesseract-ocr-hin tesseract-ocr-tam tesseract-ocr-ori \
 && rm -rf /var/lib/apt/lists/*

# Fail the build early if a language the corpus needs is not installed.
RUN tesseract --version \
 && for l in eng hin tam ori; do tesseract --list-langs | grep -qx "$l" || { echo "missing $l"; exit 1; }; done

RUN pip install --no-cache-dir uv

WORKDIR /work
# The repo is bind-mounted at /work; the package and its locked dependencies live in /opt/venv.
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:${PATH}"
COPY pyproject.toml uv.lock README.md /tmp/proj/
COPY src /tmp/proj/src
RUN cd /tmp/proj && uv sync --frozen --no-dev --extra ocr --no-editable
