"""The anemica film job client (`animation/anemica.py`): how its calls fail."""

import httpx
import pytest

from animation.anemica import AnemicaClient, AnemicaFailed, JobId

ANEMICA_URL = "https://anemica-client-test.example.invalid"
API_KEY = "ak_live_client_test_9Rm31"
JOB = JobId("4f1d2c8e-6a3b-4c51-9d0e-2b7f8a9c1e55")


def test_a_call_on_a_client_closed_by_a_pair_change_fails_as_unreachable():
    # A pair change closes the old client; a call still on it escaped as a bare RuntimeError.
    client = AnemicaClient(ANEMICA_URL, API_KEY,
                           transport=httpx.MockTransport(lambda request: httpx.Response(200)))
    client.close()

    with pytest.raises(AnemicaFailed, match="cannot be reached") as failure:
        client.status(JOB)

    assert ANEMICA_URL not in str(failure.value) and API_KEY not in str(failure.value)
