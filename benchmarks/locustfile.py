from __future__ import annotations

import json
import random
from pathlib import Path
from typing import List

from locust import FastHttpUser, between, task

FALLBACK_TICKETS: List[str] = [
    # payment_billing
    "charged twice $9.99 on Apple Pay",
    "I bought the $9.99 weekend bundle via Apple Pay, money was charged but no gems arrived.",
    "Double charged for my VIP pass renewal, please refund the duplicate transaction ASAP.",
    "The app crashed right when I clicked buy on the $19.99 pack and my card got charged twice!",
    # withdrawal_issue
    "where is my $20 payout",
    "My PayPal withdrawal of $25 has been stuck in processing for 5 days.",
    "Why was my cash-out request rejected after I already verified my ID?",
    "I won $50 playing cash tournaments in Solitaire Cash over the weekend and submitted a withdrawal request to my verified PayPal account. It has now been 5 days and the status still says processing without any tracking number.",
    # account_ban
    "banned for no reason",
    "My account was suddenly suspended after switching to a new iPhone, please review.",
    "Can't log in with Facebook anymore, says account permanently locked.",
    # cheating_report
    "report ShadowKing99 using bot",
    "Opponent finished the bingo board in 12 seconds with impossible score, clearly a bot.",
    "Reporting player ShadowKing99 for using auto-tapper scripts in the $5 cash bracket.",
    # tournament_rules
    "how does tie breaker work",
    "How does the tie-breaker rule work when two players get the exact same solitaire score?",
    "Do bonus cash tickets expire if I don't join a tournament this week?",
    # technical_bug
    "game crashed mid match",
    "Game freezes on the loading screen at 80% right after the latest patch update.",
    "Lost connection mid-match and my entry fee wasn't returned even though WiFi was fine.",
]


def load_ticket_corpus() -> List[str]:
    test_path = Path(__file__).resolve().parent.parent / "data" / "test.jsonl"
    if test_path.exists():
        texts = []
        with test_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    texts.append(json.loads(line)["text"])
        if texts:
            return texts
    return FALLBACK_TICKETS


TICKET_CORPUS = load_ticket_corpus()


class IntentServiceUser(FastHttpUser):
    # Mild think time for realistic concurrency; set to between(0.0, 0.01) for saturation testing
    wait_time = between(0.01, 0.05)

    @task
    def classify_ticket(self):
        payload = {"text": random.choice(TICKET_CORPUS)}
        with self.client.post(
            "/v1/classify",
            json=payload,
            name="/v1/classify",
            catch_response=True,
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}: {resp.text}")
                return
            data = resp.json()
            if "intent" not in data or "confidence" not in data:
                resp.failure(f"Invalid response schema: {data}")
