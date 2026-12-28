"""Collect raw panel frames until SESSION/STOP exists; never control motors."""
import argparse
import base64
import json
import time
import urllib.request
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('session', type=Path)
    args = parser.parse_args()
    folder = args.session
    folder.mkdir(parents=True, exist_ok=True)
    count = len(list(folder.glob('frame_*.jpg')))
    last_number = None
    last_saved = 0
    while not (folder / 'STOP').exists():
        try:
            with urllib.request.urlopen('http://127.0.0.1:8787/api/events', timeout=5) as stream:
                for line in stream:
                    if (folder / 'STOP').exists():
                        return
                    if not line.startswith(b'data: '):
                        continue
                    state = json.loads(line[6:])
                    now = time.monotonic()
                    if not state.get('frame') or state['camera']['status'] != 'live':
                        continue
                    if state['frame_number'] == last_number or now-last_saved < .5:
                        continue
                    last_number, last_saved = state['frame_number'], now
                    name = f'frame_{count:06d}'
                    (folder / (name+'.jpg')).write_bytes(base64.b64decode(state.pop('frame')))
                    state['captured_unix'] = time.time()
                    (folder / (name+'.json')).write_text(json.dumps(state, ensure_ascii=False), encoding='utf-8')
                    count += 1
                    (folder / 'status.json').write_text(json.dumps({'frames':count,'last_capture':time.time()}))
        except Exception as error:
            print(type(error).__name__, str(error), flush=True)
            time.sleep(1)


if __name__ == '__main__':
    main()
