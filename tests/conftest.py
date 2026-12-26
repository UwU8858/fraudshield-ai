import copy
import json
import os

import pytest
from fastapi.testclient import TestClient

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="session")
def ejemplo_base():
    with open(os.path.join(RAIZ, "ejemplo_transaccion.json")) as f:
        return json.load(f)


@pytest.fixture
def ejemplo(ejemplo_base):
    """Fresh copy of the synthetic example payload ({"datos": {...}})."""
    return copy.deepcopy(ejemplo_base)


@pytest.fixture(scope="session")
def client():
    import api
    api.limitador.max_por_minuto = 0          # the suite sends hundreds of requests
    with TestClient(api.app) as c:            # `with` runs the lifespan (loads the model)
        yield c
