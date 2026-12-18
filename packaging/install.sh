#!/usr/bin/env bash
# Universal-ish installer helper for VTool (Linux/macOS).
set -euo pipefail
REPO="${VTOOL_REPO:-https://github.com/outfrancesco51-collab/VTool}"
BRANCH="${VTOOL_BRANCH:-v6.5.1.0}"
PREFIX="${VTOOL_PREFIX:-$HOME/.local/share/vtool}"

echo "VTool install → $PREFIX (branch $BRANCH)"
mkdir -p "$PREFIX"
if command -v git >/dev/null 2>&1; then
  if [ -d "$PREFIX/.git" ]; then
    git -C "$PREFIX" fetch --depth 1 origin "$BRANCH"
    git -C "$PREFIX" checkout "$BRANCH"
  else
    git clone --depth 1 --branch "$BRANCH" "$REPO" "$PREFIX"
  fi
else
  echo "git required" >&2
  exit 1
fi
python3 -m pip install --user -r "$PREFIX/requirements.txt"
mkdir -p "$HOME/.local/bin"
cat > "$HOME/.local/bin/vtool" <<EOF
#!/usr/bin/env bash
exec python3 -m vtool "\$@"
EOF
chmod +x "$HOME/.local/bin/vtool"
export PYTHONPATH="$PREFIX${PYTHONPATH:+:$PYTHONPATH}"
echo "Done. Ensure $HOME/.local/bin is on PATH."
echo "Try: vtool --version"
