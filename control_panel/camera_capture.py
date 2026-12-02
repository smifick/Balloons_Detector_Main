"""Configure native capture without silently changing the requested dimensions."""


def configure_capture(cap, config):
    import cv2
    if config:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(config['capture_width']))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(config['capture_height']))
    if 'capture_fps' in config:
        cap.set(cv2.CAP_PROP_FPS, float(config['capture_fps']))
    # DirectShow may reset the pixel format on a size/FPS change. Apply FOURCC
    # last and inspect what was actually negotiated, not set()'s return value.
    requested = config.get('capture_fourcc')
    if requested:
        if requested not in ('YUY2', 'MJPG'):
            raise ValueError('Supported capture_fourcc values: YUY2, MJPG')
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*requested))
    code = int(cap.get(cv2.CAP_PROP_FOURCC))
    actual = code.to_bytes(4, 'little', signed=False).decode('ascii', errors='replace') if code >= 0 else None
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if requested and actual != requested:
        raise RuntimeError(f'Camera did not accept {requested}; actual format is {actual}')
    if requested and (width, height) != (int(config['capture_width']), int(config['capture_height'])):
        raise RuntimeError(f'Camera resolution mismatch: {width}x{height}')
    return {'capture_fourcc': actual, 'capture_width': width, 'capture_height': height}
