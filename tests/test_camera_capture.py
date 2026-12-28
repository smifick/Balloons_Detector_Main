import cv2
import pytest

from control_panel.camera_capture import configure_capture


class FakeCamera:
    def __init__(self, accepts_format=True):
        self.values={cv2.CAP_PROP_FRAME_WIDTH:640,cv2.CAP_PROP_FRAME_HEIGHT:480,
                     cv2.CAP_PROP_FOURCC:cv2.VideoWriter_fourcc(*'YUY2')}
        self.calls=[]
        self.accepts_format=accepts_format

    def set(self,key,value):
        self.calls.append(key)
        if key!=cv2.CAP_PROP_FOURCC or self.accepts_format:
            self.values[key]=value
        if key in (cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT,cv2.CAP_PROP_FPS):
            self.values[cv2.CAP_PROP_FOURCC]=cv2.VideoWriter_fourcc(*'YUY2')
        return True  # A driver can claim success while retaining another format.

    def get(self,key):
        return self.values.get(key,-1)


def test_format_is_set_after_size_and_fps_without_reducing_resolution():
    cap=FakeCamera()
    result=configure_capture(cap,{'capture_width':1920,'capture_height':1080,
                                  'capture_fps':60,'capture_fourcc':'MJPG'})
    assert cap.calls[-1]==cv2.CAP_PROP_FOURCC
    assert result=={'capture_fourcc':'MJPG','capture_width':1920,'capture_height':1080}


def test_driver_success_without_actual_format_change_is_rejected():
    with pytest.raises(RuntimeError,match='did not accept'):
        configure_capture(FakeCamera(False),{'capture_width':1920,'capture_height':1080,'capture_fourcc':'MJPG'})


def test_unspecified_codec_does_not_silently_enable_compression():
    cap=FakeCamera()
    result=configure_capture(cap,{'capture_width':1920,'capture_height':1080})
    assert cv2.CAP_PROP_FOURCC not in cap.calls
    assert result['capture_fourcc']=='YUY2'
