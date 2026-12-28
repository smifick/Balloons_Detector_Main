"""Manual control for the local LASER_CONTROL_V1 serial device."""
import threading
import time

class LaserSerial:
    def __init__(self):
        self.lock = threading.Lock()
        self.port = None
        self.owner = None
        self.last_on = 0.0

    def _connect(self, name):
        import serial

        port = serial.Serial(port=None, baudrate=115200, timeout=0.06, write_timeout=0.1)
        port.dtr = port.rts = False
        port.port = name
        try:
            port.open()
            deadline = time.monotonic() + 1.8
            while time.monotonic() < deadline:
                # The firmware in the supplied archive must receive OFF before it accepts manual control.
                port.write(b'0?')
                protocol = off = False
                for _ in range(4):
                    line = port.readline().strip()
                    protocol |= line == b'LASER_CONTROL_V1'
                    off |= line.startswith(b'STATE=OFF ') and b'DRIVE=Z' in line.split()
                    if protocol and off:
                        return port
            raise RuntimeError(f'{name} не подтвердил выключенное состояние LASER_CONTROL_V1 на 115200 бод')
        except Exception:
            port.close()
            raise

    def prepare(self, name):
        with self.lock:
            if self.owner is not None:
                raise ValueError('Сначала выключите лазер')
            self._release()
            self.port = self._connect(name)

    def hold(self, client, renew):
        with self.lock:
            if self.owner not in (None, client) or (renew and self.owner != client):
                raise ValueError('Ручное управление лазером недоступно')
            if self.port is None:
                raise ValueError('Сначала подключите NodeMCU')
            if renew and time.monotonic() - self.last_on >= 0.30:
                self._release()
                raise ValueError('Удержание прервано')
            try:
                self.port.reset_input_buffer()
                sent = time.monotonic()
                self.port.write(b'H')
                deadline = time.monotonic() + 0.15
                while time.monotonic() < deadline:
                    if self.port.readline().strip() == b'ON HIGH':
                        self.owner = client
                        self.last_on = sent
                        return
                raise RuntimeError('NodeMCU не подтвердила команду включения')
            except Exception:
                self._release()
                raise

    def _release(self):
        port, self.port = self.port, None
        self.owner = None
        if port:
            try:
                port.write(b'0')
            finally:
                port.close()

    def release(self, client=None):
        with self.lock:
            if client is None:
                self._release()
            elif client == self.owner and self.port:
                try:
                    self.port.write(b'0')
                finally:
                    self.owner = None
