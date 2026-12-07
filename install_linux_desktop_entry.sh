#!/usr/bin/env bash
set -euo pipefail

# Installs a clickable Linux desktop shortcut & application menu entry for RinPy GUI.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LAUNCHER="${SCRIPT_DIR}/launch_rinpy_gui.sh"
ICON_PATH="${SCRIPT_DIR}/assets/RinPy_128x128.png"

chmod +x "${LAUNCHER}"

APP_DIR="${HOME}/.local/share/applications"
mkdir -p "${APP_DIR}"

DESKTOP_CONTENT="[Desktop Entry]
Type=Application
Name=RinPy GUI
Comment=Residue Interaction Network for Protein Structures (GPU/CPU)
Exec=${LAUNCHER}
Icon=${ICON_PATH}
Terminal=false
Categories=Science;Biology;Chemistry;
StartupNotify=true
"

APP_DESKTOP_FILE="${APP_DIR}/rinpy-gui.desktop"
printf "%s" "${DESKTOP_CONTENT}" > "${APP_DESKTOP_FILE}"
chmod +x "${APP_DESKTOP_FILE}"
echo "Installed application menu entry: ${APP_DESKTOP_FILE}"

if [[ -d "${HOME}/Desktop" ]]; then
    DESKTOP_SHORTCUT="${HOME}/Desktop/RinPy-GUI.desktop"
    printf "%s" "${DESKTOP_CONTENT}" > "${DESKTOP_SHORTCUT}"
    chmod +x "${DESKTOP_SHORTCUT}"
    # Mark trusted on GNOME if gio is available
    if command -v gio >/dev/null 2>&1; then
        gio set "${DESKTOP_SHORTCUT}" metadata::trusted true 2>/dev/null || true
    fi
    echo "Installed desktop shortcut: ${DESKTOP_SHORTCUT}"
fi

if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "${APP_DIR}" 2>/dev/null || true
fi

echo "Done! You can now launch RinPy GUI by clicking its icon."
