"""Open the workstation in the host's default browser without a shell script."""
import os
import platform
import re
import shutil
import subprocess
import webbrowser


def open_default_browser(url):
    if not re.fullmatch(r'http://127\.0\.0\.1:[0-9]{1,5}/', url):
        raise ValueError('Only the local workstation URL can be opened')
    wsl = platform.system() == 'Linux' and (
        'microsoft' in platform.release().lower() or bool(os.environ.get('WSL_DISTRO_NAME')))
    if wsl:
        command = shutil.which('cmd.exe')
        if command is None:
            return False
        try:
            # URL is strictly validated above: no cmd metacharacters or user arguments.
            subprocess.run([command, '/d', '/c', 'start', '', url],
                           cwd='/mnt/c' if os.path.isdir('/mnt/c') else '/',
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=10, check=True, shell=False)
            return True
        except (OSError, subprocess.SubprocessError):
            return False
    try:
        return bool(webbrowser.open(url))
    except webbrowser.Error:
        return False
