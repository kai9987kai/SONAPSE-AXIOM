"""A bounded summary of contacts with one moving gate.

The coordinate pair is relative to a fixed but initially unknown gate column.
No clock, step counter, full terrain, log or second hidden contact register.
See research/CONTACT_PROTOCOL.md and research/CONTACT_PROOF.md.
"""

MODES = ("first", "streak", "count", "hybrid", "bank")
LATCH = 255


def token(side, row, offset):
    """Identify the actor at a blocked static step. Only the fixed column is omitted."""
    if (type(side) is not int or not 5 <= side <= 20 or type(row) is not int or not 0 <= row < side
            or type(offset) is not int or not -1 <= offset <= 1):
        raise ValueError("unknown contact coordinate")
    return 3*row + offset + 1


def valid_scalar(mode, size, code):
    if type(code) is not int or mode not in MODES[:4]:
        return False
    return code == LATCH or 0 <= code <= 2*size or (mode == "hybrid" and 2*size+2 <= code <= 4*size)


def update(mode, size, code, symbol):
    """Step one prevalidated scalar state through a contact. Absence is handled by the caller."""
    if code == LATCH:
        return LATCH
    if mode == "count":
        return code+1 if code < 2*size else LATCH
    if code == 0:
        return 1+symbol
    if code > 2*size:  # hybrid after the first mismatch
        return code+1 if code < 4*size else LATCH
    twice, saved = divmod(code-1, size)
    if saved == symbol:
        return LATCH if twice else code+size
    if mode == "first":
        return code
    if mode == "streak":
        return 1+symbol
    return 2*size + 2 + twice


class Contacts:
    """One controller instance per mission. Snapshot includes the latch.

    Side and algorithm are static configuration. The mutable recurrent state
    is exactly the snapshot bytes. The Python object occupies more memory.
    """
    __slots__ = ("mode", "size", "_data")

    def __init__(self, mode, side, snapshot=None):
        if mode not in MODES or type(side) is not int or not 5 <= side <= 20:
            raise ValueError("unsupported gate monitor")
        self.mode, self.size = mode, side*3
        width = (self.size+4)//5 if mode == "bank" else 1
        if snapshot is None:
            snapshot = bytes(width)
        if not isinstance(snapshot, bytes) or len(snapshot) != width:
            raise ValueError("wrong contact snapshot length")
        if mode == "bank":
            if snapshot != bytes([LATCH])+bytes(width-1) and any(
                    x >= 3**min(5, self.size-5*i) for i, x in enumerate(snapshot)):
                raise ValueError("reserved ternary code")
        elif not valid_scalar(mode, self.size, snapshot[0]):
            raise ValueError("reserved scalar code")
        self._data = bytearray(snapshot)

    @property
    def active(self):
        return self._data[0] == LATCH

    def snapshot(self):
        return bytes(self._data)

    def observe(self, symbol=None, *, reset=False):
        if type(reset) is not bool or (symbol is not None and
                (type(symbol) is not int or not 0 <= symbol < self.size)):
            raise ValueError("invalid monitor input")
        data = self._data
        if self.active:
            return True
        if reset:
            data[:] = bytes(len(data))
        if symbol is None:
            return False
        if self.mode == "bank":
            byte, pos = divmod(symbol, 5)
            scale = 3**pos
            if (data[byte]//scale) % 3 == 2:
                data[:] = bytes([LATCH])+bytes(len(data)-1)
            else:
                data[byte] += scale
        else:
            data[0] = update(self.mode, self.size, data[0], symbol)
        return self.active
