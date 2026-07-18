import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["DB_PATH"] = "./test_documents.db"
os.environ["OPENAI_API_KEY"] = ""

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

client = TestClient(app)


def setup_module():
    if os.path.exists("./test_documents.db"):
        os.remove("./test_documents.db")


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_upload_and_search():
    content = (
        b"Refund policy: customers can request a refund within 30 days of purchase. "
        b"Shipping policy: orders ship within 2 business days via courier. "
        b"Support hours: our team answers Monday to Friday, 9 to 18."
    )
    r = client.post("/documents", files={"file": ("policies.txt", content, "text/plain")})
    assert r.status_code == 201
    assert r.json()["chunks_indexed"] >= 1

    r2 = client.post("/search", json={"query": "refund within how many days", "top_k": 3})
    assert r2.status_code == 200
    assert "refund" in r2.json()[0]["text"].lower()


def test_ask_demo_mode():
    r = client.post("/ask", json={"question": "What is the refund policy?"})
    body = r.json()
    assert body["sources"]
    assert "refund" in body["answer"].lower()


def test_rejects_unknown_type():
    r = client.post("/documents", files={"file": ("x.exe", b"bin", "application/x-msdownload")})
    assert r.status_code == 415
