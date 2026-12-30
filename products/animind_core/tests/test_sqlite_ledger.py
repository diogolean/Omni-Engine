"""The file ledger enforces the same caps as Postgres, and only where a file can."""
from __future__ import annotations

import threading

import pytest

from products.animind_core.spend import ledger, sqlite_ledger
from products.animind_core.spend.guard import (
    SpendDenied,
    billable,
    frame_scope,
    open_frame,
    user_hash,
)
from products.animind_core.tests.test_spend_guard import _limits


@pytest.fixture()
def book(tmp_path, monkeypatch):
    def configure(**overrides: str) -> None:
        _limits(monkeypatch, "public", ANIMIND_SPEND_LEDGER="sqlite", **overrides)
        monkeypatch.delenv("ANIMIND_SPEND_DATABASE_URL")

    monkeypatch.setenv("ANIMIND_DATA_DIR", str(tmp_path))
    for name in ("ANIMIND_SERVERLESS", "VERCEL"):
        monkeypatch.delenv(name, raising=False)
    configure()
    return configure


def _spend(number: int, *, user: str = "user_abc", fail: bool = False) -> None:
    frame = open_frame(user_ref=user_hash(user), role="user", request=f"req_{number}", origin="test")
    with frame_scope(frame):
        with billable(provider="google", model="gemini-2.5-flash-image", operation="image", prompt="p", images=1) as call:
            if fail:
                raise RuntimeError("before the socket")
            call.mark_sent()


def _block(number: int, **kwargs) -> str:
    with pytest.raises(SpendDenied) as denied:
        _spend(number, **kwargs)
    return denied.value.block


def test_the_budget_holds_across_requests_and_restarts(book):
    book(ANIMIND_SPEND_BUDGET_CENTS="10")  # an image holds 4 cents at these token limits
    _spend(1)
    _spend(2)
    assert _block(3) == "budget"
    assert ledger.holds()["global"] == {"reserved": 0, "settled": 8, "limit": 10}
    assert sqlite_ledger.path().is_file()


def test_user_rate_and_replay_limits(book):
    book(ANIMIND_SPEND_USER_CENTS="5")
    _spend(1)
    assert _block(2) == "budget"
    _spend(3, user="someone_else")
    assert _block(1) == "replay"
    book(ANIMIND_SPEND_RATE_PER_MIN="2")
    assert _block(4) == "rate"


def test_a_call_that_never_left_gives_its_hold_back(book):
    with pytest.raises(RuntimeError):
        _spend(1, fail=True)
    assert ledger.holds()["global"]["settled"] == 0


def test_parallel_requests_cannot_pass_the_cap(book):
    book(ANIMIND_SPEND_BUDGET_CENTS="20", ANIMIND_SPEND_CONCURRENCY="50")
    results: list[str] = []

    def attempt(number: int) -> None:
        try:
            _spend(number)
            results.append("ok")
        except SpendDenied as exc:
            results.append(exc.block)

    threads = [threading.Thread(target=attempt, args=(n,)) for n in range(12)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(results) == ["budget"] * 7 + ["ok"] * 5
    assert ledger.holds()["global"]["settled"] == 20


def test_a_dead_process_frees_its_slot_but_not_its_money(book, monkeypatch):
    book(ANIMIND_SPEND_CONCURRENCY="1")
    with monkeypatch.context() as killed:
        killed.setattr(ledger, "settle", lambda *_args: None)
        _spend(1)
    assert _block(2) == "busy"
    monkeypatch.setattr(ledger, "ABANDONED_S", -1)
    _spend(3)
    assert ledger.holds()["global"] == {"reserved": 0, "settled": 8, "limit": 100}


@pytest.mark.parametrize("name", ["ANIMIND_SERVERLESS", "VERCEL", "K_SERVICE"])
def test_an_ephemeral_host_has_no_file_ledger(book, monkeypatch, name):
    monkeypatch.setenv(name, "1")
    assert ledger.backend() is None
    assert _block(1) == "ledger"


def test_it_is_off_unless_asked_for(book, monkeypatch):
    monkeypatch.delenv("ANIMIND_SPEND_LEDGER")
    assert ledger.backend() is None


def test_the_spend_book_lists_calls_and_holds(book):
    _spend(1)
    summary = ledger.admin_summary()
    assert summary["groups"][0]["calls"] == 1
    assert {row["scope"] for row in summary["holds"]} >= {"global"}
