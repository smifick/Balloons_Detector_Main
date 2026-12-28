"""Start the local camera + SimpleBGC panel: python web_app.py."""
import argparse
import threading
import time
import urllib.error
import urllib.request
import webbrowser


def open_panel(url):
    """Open the panel once the local server answers."""
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=0.5) as response:
                if response.status < 500:
                    webbrowser.open(url)
                    return
        except (OSError, urllib.error.URLError):
            time.sleep(0.2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--no-camera", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    import uvicorn
    from control_panel.server import create_app
    url = f"http://127.0.0.1:{args.port}"
    if not args.no_browser:
        threading.Thread(target=open_panel, args=(url,), name="open-panel", daemon=True).start()
    uvicorn.run(create_app(autostart_camera=not args.no_camera), host="127.0.0.1", port=args.port,
                access_log=False, log_level="info")


if __name__ == "__main__":
    main()
