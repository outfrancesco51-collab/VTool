#!/usr/bin/env sh
# VTool bootstrap (Linux/macOS): avvia VTool in un venv temporaneo.
#
#   ./bootstrap/bootstrap.sh [--yes] [--keep-temp] [--temp-dir DIR]
#                            [--python-url URL --python-sha256 HEX]
#                            [-- <argomenti VTool...>]
#
# 1. Cerca python3.12/python3.11/python3/python >= 3.11 e crea un venv
#    in una cartella temporanea (mktemp), ci installa requirements.txt
#    da PyPI e avvia: python -m vtool <args> (default: web).
# 2. Senza Python: su Linux/macOS CPython non pubblica un pacchetto
#    embeddable ufficiale come su Windows, quindi NON scarichiamo
#    binari di terzi di nascosto. Puoi fornire tu un tarball con
#    bin/python3 (es. python-build-standalone) via --python-url +
#    --python-sha256 (checksum obbligatorio), oppure installare Python
#    dal gestore pacchetti: lo script stampa i comandi esatti.
# 3. A fine esecuzione rimuove la cartella temporanea, salvo
#    --keep-temp o --temp-dir esplicita (mai cancellata da noi).
#
# NESSUN download silenzioso: mostra il piano e chiede conferma;
# --yes la salta (CI/script). Env equivalenti:
# VTOOL_BOOTSTRAP_PYTHON_URL, VTOOL_BOOTSTRAP_PYTHON_SHA256, VTOOL_ROOT.
set -eu

YES=0; KEEP_TEMP=0; TEMP_DIR=""
PYTHON_URL="${VTOOL_BOOTSTRAP_PYTHON_URL:-}"
PYTHON_SHA256="${VTOOL_BOOTSTRAP_PYTHON_SHA256:-}"

while [ $# -gt 0 ]; do
  case "$1" in
    --yes|-y) YES=1; shift ;;
    --keep-temp) KEEP_TEMP=1; shift ;;
    --temp-dir) TEMP_DIR="$2"; shift 2 ;;
    --python-url) PYTHON_URL="$2"; shift 2 ;;
    --python-sha256) PYTHON_SHA256="$2"; shift 2 ;;
    --help|-h)
      echo "Uso: bootstrap.sh [--yes] [--keep-temp] [--temp-dir DIR] [-- <args VTool>]"
      echo "Esempi: bootstrap.sh --yes -- --version | bootstrap.sh --yes (web UI)"
      exit 0 ;;
    --) shift; break ;;
    *) break ;;
  esac
done
[ $# -eq 0 ] && set -- web

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
ROOT="${VTOOL_ROOT:-$(dirname -- "$SCRIPT_DIR")}"
if [ ! -f "$ROOT/requirements.txt" ] || [ ! -d "$ROOT/vtool" ]; then
  echo "Errore: root VTool non trovata in '$ROOT' (servono requirements.txt e vtool/)." >&2
  echo "Esegui lo script dalla copia del repo o imposta VTOOL_ROOT." >&2
  exit 1
fi

confirm() {
  echo ""
  printf '  %s\n' "$@"
  if [ "$YES" -eq 1 ]; then echo "  (--yes: conferma saltata)"; return 0; fi
  if [ -t 0 ] || [ -p /dev/stdin ] || [ -f /dev/stdin ]; then
    printf 'Procedo con i download sopra? [y/N] ' >&2
    read -r answer || answer=""
  elif (exec 3</dev/tty) 2>/dev/null; then
    # Sottoshell per il test: un redirect fallito su exec (special
    # builtin) ucciderebbe lo script nonostante set -e/condizione.
    printf 'Procedo con i download sopra? [y/N] ' > /dev/tty
    read -r answer < /dev/tty || answer=""
  else
    echo "Errore: sessione non interattiva, rilancia con --yes per confermare." >&2
    exit 1
  fi
  case "$answer" in
    y|Y|yes|YES|s|S|si|SI) ;;
    *) echo "Annullato: nessun download effettuato." >&2; exit 1 ;;
  esac
}

find_python() {
  for cand in python3.12 python3.11 python3 python; do
    if command -v "$cand" >/dev/null 2>&1; then
      if "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
        command -v "$cand"; return 0
      fi
    fi
  done
  return 1
}

OWN_TEMP=0
if [ -n "$TEMP_DIR" ]; then
  mkdir -p "$TEMP_DIR"
  WORK=$(CDPATH= cd -- "$TEMP_DIR" && pwd)
else
  WORK=$(mktemp -d "${TMPDIR:-/tmp}/VTool-bootstrap.XXXXXX")
  OWN_TEMP=1
fi
cleanup() {
  if [ "$OWN_TEMP" -eq 1 ] && [ "$KEEP_TEMP" -eq 0 ]; then
    rm -rf "$WORK"
    echo "Cartella temporanea rimossa: $WORK"
  else
    echo "Ambiente temporaneo conservato in: $WORK"
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

PY=$(find_python || true)
if [ -n "$PY" ]; then
  confirm "Python trovato: $PY" \
          "Creo un venv temporaneo in: $WORK/venv" \
          "Scarico le dipendenze di requirements.txt da PyPI (pip)." \
          "Poi avvio: python -m vtool $*"
elif [ -n "$PYTHON_URL" ]; then
  if [ -z "$PYTHON_SHA256" ]; then
    echo "Errore: --python-url richiede --python-sha256 (checksum obbligatorio)." >&2
    exit 1
  fi
  confirm "Nessun Python >= 3.11 trovato: uso il tarball fornito da te." \
          "Scarico: $PYTHON_URL" \
          "SHA256 atteso: $PYTHON_SHA256" \
          "Estraggo in: $WORK/python e creo un venv temporaneo." \
          "Scarico le dipendenze di requirements.txt da PyPI (pip)." \
          "Poi avvio: python -m vtool $*"
  TARBALL="$WORK/python.tar.gz"
  if command -v curl >/dev/null 2>&1; then
    curl -fL --proto '=https' -o "$TARBALL" "$PYTHON_URL"
  elif command -v wget >/dev/null 2>&1; then
    wget -O "$TARBALL" "$PYTHON_URL"
  else
    echo "Errore: servono curl o wget per scaricare Python." >&2; exit 1
  fi
  if command -v sha256sum >/dev/null 2>&1; then
    echo "$PYTHON_SHA256  $TARBALL" | sha256sum -c -
  else
    echo "$PYTHON_SHA256  $TARBALL" | shasum -a 256 -c -
  fi
  mkdir -p "$WORK/python"
  tar -xzf "$TARBALL" -C "$WORK/python"
  PY=$(find "$WORK/python" -type f -path '*/bin/python3*' ! -name '*-config' | sort | head -n 1)
  if [ -z "$PY" ] || [ ! -x "$PY" ]; then
    echo "Errore: bin/python3 non trovato nel tarball estratto." >&2; exit 1
  fi
  chmod +x "$PY" 2>/dev/null || true
else
  echo "Errore: nessun Python >= 3.11 trovato e nessun --python-url fornito." >&2
  echo "CPython non pubblica un embeddable ufficiale per Linux/macOS." >&2
  echo "Installa Python, poi rilancia questo script:" >&2
  echo "  Debian/Ubuntu: sudo apt install python3 python3-venv" >&2
  echo "  Fedora:        sudo dnf install python3" >&2
  echo "  Arch:          sudo pacman -S python" >&2
  echo "  macOS:         brew install python@3.12   (o python.org/downloads)" >&2
  echo "Oppure: bootstrap.sh --python-url <tarball con bin/python3> --python-sha256 <hex> --yes" >&2
  exit 1
fi

if ! "$PY" -m venv "$WORK/venv"; then
  echo "Errore: creazione venv fallita (su Debian/Ubuntu installa python3-venv)." >&2
  exit 1
fi
VENV_PY="$WORK/venv/bin/python"
"$VENV_PY" -m pip install --disable-pip-version-check -r "$ROOT/requirements.txt"

cd "$ROOT"
set +e
"$VENV_PY" -m vtool "$@"
CODE=$?
set -e
exit "$CODE"
