import pytest

from kaiba_zero.engine.ocgcore import OCGCore, RESPONSE_BUF_SIZE


class ResponseCapture:
    def __init__(self):
        self.response = None

    def set_responseb(self, duel, response):
        self.response = bytes(response)


def test_set_responseb_passes_zero_padded_core_buffer():
    core = OCGCore.__new__(OCGCore)
    core.duel = 1
    core.lib = ResponseCapture()

    core.set_responseb(b"\x01\x00")

    assert len(core.lib.response) == RESPONSE_BUF_SIZE
    assert core.lib.response[:2] == b"\x01\x00"
    assert core.lib.response[2:] == bytes(RESPONSE_BUF_SIZE - 2)

    core.set_responseb(bytes(RESPONSE_BUF_SIZE))
    assert core.lib.response == bytes(RESPONSE_BUF_SIZE)


def test_set_responseb_rejects_responses_larger_than_core_buffer():
    core = OCGCore.__new__(OCGCore)
    core.duel = 1
    core.lib = ResponseCapture()

    with pytest.raises(ValueError, match="exceeds 256-byte core buffer"):
        core.set_responseb(bytes(RESPONSE_BUF_SIZE + 1))

    assert core.lib.response is None

