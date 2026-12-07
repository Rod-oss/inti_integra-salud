import os
import sys

import pytest

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
os.environ.setdefault("INTI_REGISTRO", os.path.join(RAIZ, "registros", "pruebas.jsonl"))


@pytest.fixture(scope="session")
def componentes():
    from api.app import cargar_componentes
    return cargar_componentes()


@pytest.fixture(scope="session")
def agente(componentes):
    return componentes[0]


@pytest.fixture()
def cliente(componentes):
    from api.app import crear_app
    app = crear_app(*componentes)
    app.config["TESTING"] = True
    return app.test_client()


@pytest.fixture(scope="session")
def imagen():
    def leer(nombre):
        return open(os.path.join(RAIZ, "pruebas", "imagenes", f"{nombre}.jpg"), "rb").read()
    return leer
