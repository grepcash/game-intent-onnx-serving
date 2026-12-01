from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Dict, List

INTENT_LABELS: Dict[int, str] = {
    0: "payment_billing",
    1: "withdrawal_issue",
    2: "account_ban",
    3: "cheating_report",
    4: "tournament_rules",
    5: "technical_bug",
}

GAMES = [
    "Solitaire Cash",
    "Bingo Tour",
    "Bubble Buzz",
    "Pocket7Games",
    "8 Ball Strike",
    "Match N Flip",
    "21 Cash",
    "Brick Blitz",
]
AMOUNTS = ["$2.99", "$4.99", "$9.99", "$14.99", "$19.99", "$25", "$35", "$50", "$75", "$100"]
CHANNELS = ["Apple Pay", "PayPal", "Google Play", "Visa", "Mastercard", "Venmo", "debit card"]
DEVICES = [
    "iPhone 15 Pro",
    "iOS 18.1",
    "iPhone 13",
    "Samsung S24",
    "Android 14",
    "Pixel 8",
    "iPad Air",
    "OnePlus 12",
]
DURATIONS = ["12 hours", "24 hours", "2 days", "3 business days", "5 days", "over a week", "10 days"]
HANDLES = [
    "ShadowKing99",
    "LuckyBot77",
    "AceRunner",
    "FastTapper22",
    "User_88412",
    "ProSniperX",
    "BingoQueen01",
    "CashShark9",
    "TapMaster_07",
    "SolitaireGod",
]
ITEMS = ["gems", "starter bundle", "weekend pack", "VIP pass", "tournament tickets", "coin chest", "power-up pack"]


def inject_realistic_noise(text: str, rng: random.Random) -> str:
    openers = [
        "",
        "",
        "",
        "Hi support, ",
        "Hello team, ",
        "URGENT: ",
        "Hey, ",
        "Please help ASAP - ",
        "Excuse me, ",
        "Quick question: ",
        "Seriously annoyed right now, ",
        "Good morning, ",
    ]
    closers = [
        "",
        "",
        "",
        " Please fix this ASAP!",
        " Thanks in advance.",
        " Screenshot attached.",
        f" Ticket #{rng.randint(10000, 99999)}.",
        " Been waiting forever.",
        " plz check asap.",
        " Let me know what you need from me.",
        " Appreciate the help.",
    ]

    if len(text.split()) > 6 and rng.random() < 0.55:
        text = f"{rng.choice(openers)}{text}{rng.choice(closers)}"

    mode = rng.random()
    if mode < 0.25:
        text = text.lower()
    elif mode < 0.30:
        text = text.upper()

    if rng.random() < 0.25:
        text = re.sub(r"[.?!]+$", "", text)

    typos = {
        "payment": "paymnt",
        "withdrawal": "withdrawl",
        "account": "acount",
        "tournament": "tournamnt",
        "cheating": "cheatng",
        "crashing": "crashng",
        "received": "recieved",
        "purchase": "purchse",
        "please": "plz",
        "suspicious": "suspicous",
        "connection": "conecton",
        "charged": "chargd",
        "refund": "refnd",
        "suspended": "suspendd",
        "balance": "balnce",
    }
    if rng.random() < 0.20:
        for src, dst in typos.items():
            if src in text:
                text = text.replace(src, dst, 1)
                break

    return re.sub(r"\s+", " ", text).strip()


def _compose_payment_billing(rng: random.Random, bucket: str) -> str:
    ctx = {
        "game": rng.choice(GAMES),
        "amount": rng.choice(AMOUNTS),
        "channel": rng.choice(CHANNELS),
        "device": rng.choice(DEVICES),
        "duration": rng.choice(DURATIONS),
        "item": rng.choice(ITEMS),
    }
    if bucket == "short":
        return rng.choice(
            [
                "charged twice {amount} on {channel}",
                "missing {amount} {item}",
                "refund my {amount} purchase plz",
                "{channel} took {amount} no {item}",
                "promo code failed on {amount}",
                "cancel vip {amount} billing",
                "duplicate {amount} store charge",
                "bank charged {amount} zero gems",
                "accidental {amount} buy refund",
                "wrong {amount} receipt on {channel}",
            ]
        ).format(**ctx)
    if bucket == "hard":
        return rng.choice(
            [
                "The app crashed right when I hit buy on the {amount} {item} and my {channel} got billed twice!",
                "Game froze during checkout on {device}, now {channel} shows a {amount} charge with zero items credited.",
                "Tried joining a {amount} cash match, store spun forever, and billed my {channel} {amount} twice without adding funds.",
                "Before my account was locked I paid {amount} via {channel} that never arrived—can I get that charge refunded?",
                "My cash-out balance looks short because my {amount} {channel} deposit earlier today still hasn't credited.",
                "While trying to claim a tournament reward the shop popped up and billed me {amount} on {channel} by mistake.",
                "App lagged when I tapped the {amount} offer on {device} so it processed two {channel} transactions.",
                "Why did my {channel} statement get charged {amount} for {game} when the game timed out during payment?",
                "I know cash tournaments aren't refundable after entry, but this {amount} {channel} store charge happened while the lobby froze.",
                "My opponent disconnected and now I see an extra {amount} charge on my {channel} receipt—please reverse the billing error.",
            ]
        ).format(**ctx)
    if bucket == "long":
        part1 = rng.choice(
            [
                "I have been playing {game} on my {device} for months without billing trouble.",
                "Earlier tonight I tried picking up the {amount} {item} in {game} through {channel}.",
                "I checked my {channel} history just now and noticed a strange {amount} charge from {game}.",
            ]
        ).format(**ctx)
        part2 = rng.choice(
            [
                "My bank immediately notified me that {amount} left my account, and I even got the digital receipt, yet the store timed out and never delivered my {item}.",
                "I canceled my VIP auto-renewal two days ago in settings, yet {channel} still pushed through another {amount} renewal charge this morning.",
                "When I tapped once on {device} the payment sheet froze, so I tapped again and got billed {amount} twice for a single {item}.",
            ]
        ).format(**ctx)
        part3 = rng.choice(
            [
                "Please credit the missing items or issue a full refund back to {channel} within {duration}.",
                "I don't want duplicate perks—just reverse the extra {amount} transaction on my {channel} receipt.",
                "Can your billing desk verify receipt ID #{rid} and restore my balance or refund {amount}?",
            ]
        ).format(rid=rng.randint(100000, 999999), **ctx)
        return f"{part1} {part2} {part3}"

    lead = rng.choice(
        [
            "I bought the {amount} {item} in {game} via {channel}",
            "My {channel} account was billed {amount} twice for {item}",
            "Promo code WELCOME20 failed when depositing {amount} on {game}",
            "I canceled VIP yesterday yet {channel} charged {amount} again",
            "My {amount} deposit posted on {channel}",
            "An unauthorized {amount} purchase occurred on my {device}",
            "My kid accidentally bought the {amount} {item} in {game}",
            "Store receipt arrived for my {amount} {item}",
        ]
    ).format(**ctx)
    tail = rng.choice(
        [
            "but my in-game wallet never updated.",
            "and I need the duplicate transaction refunded.",
            "so please reverse the charge back to {channel}.",
            "yet zero {item} showed up in my inventory.",
            "can billing issue a credit or refund?",
            "please check why the payment didn't clear properly.",
        ]
    ).format(**ctx)
    return f"{lead} {tail}"


def _compose_withdrawal_issue(rng: random.Random, bucket: str) -> str:
    ctx = {
        "game": rng.choice(GAMES),
        "amount": rng.choice(AMOUNTS),
        "channel": rng.choice(CHANNELS),
        "device": rng.choice(DEVICES),
        "duration": rng.choice(DURATIONS),
    }
    if bucket == "short":
        return rng.choice(
            [
                "where is my {amount} payout",
                "{channel} withdrawal stuck {duration}",
                "cash out {amount} rejected why",
                "payout button greyed out",
                "missing {amount} to {channel}",
                "kyc pending {amount} cashout",
                "withdraw {amount} says completed nothing received",
                "minimum cashout limit {game}",
                "payout bounced back {channel}",
                "release my {amount} winnings",
            ]
        ).format(**ctx)
    if bucket == "hard":
        return rng.choice(
            [
                "The app crashed right after I confirmed my {amount} {channel} cash-out and now the payout vanished from history.",
                "I deposited {amount} last week and won cash matches—why can't I withdraw my {amount} winnings to {channel}?",
                "Wait, does the bonus cash rule explain why my {amount} redeemable payout to {channel} has been pending for {duration}?",
                "No I'm not banned and can still enter {game} matches, I just want to know why my {amount} {channel} cash-out failed.",
                "Every time I tap withdraw {amount} to {channel} on {device} it throws a payout verification error.",
                "After I reported a suspicious player yesterday, my own {amount} withdrawal to {channel} got stuck in review.",
                "My {amount} {channel} payout says completed in {game}, is there a bug with {channel} transfers right now?",
                "I updated my {channel} email after changing phones and now the {amount} cash-out option is locked.",
                "Why did {game} split my {amount} cash-out into two smaller {channel} transfers and only send one?",
                "Just passed ID check—do I have to wait another {duration} for my {amount} winnings to reach {channel}?",
            ]
        ).format(**ctx)
    if bucket == "long":
        part1 = rng.choice(
            [
                "I won {amount} in cash brackets on {game} and requested a payout to my verified {channel} account.",
                "Last week I submitted a {amount} withdrawal from {game} using {channel} on my {device}.",
                "I've withdrawn from {game} before without problems, so this {amount} delay is confusing.",
            ]
        ).format(**ctx)
        part2 = rng.choice(
            [
                "It has now been {duration} and the status is still stuck on processing with zero tracking info or email updates.",
                "The app marked my {amount} cash-out as completed {duration} ago, yet nothing has landed in my {channel} balance.",
                "Even after uploading my driver license and selfie for KYC review, the {amount} cash-out request got rejected with no reason.",
            ]
        ).format(**ctx)
        part3 = rng.choice(
            [
                "I double-checked my {channel} email for typos—can you trace the payout queue?",
                "Please check if the transfer bounced back and release my {amount} winnings.",
                "How many more business days until the {amount} cash-out settles in {channel}?",
            ]
        ).format(**ctx)
        return f"{part1} {part2} {part3}"

    lead = rng.choice(
        [
            "My {channel} withdrawal of {amount} from {game} has been pending for {duration}",
            "Why was my {amount} cash-out rejected right after I finished ID verification",
            "I requested a {amount} payout to {channel} {duration} ago",
            "Withdrawal status says completed for {amount} in {game}",
            "I changed my linked {channel} email yesterday",
            "How long does identity review usually take before {amount} gets released",
            "Is there a processing fee or minimum limit to withdraw {amount} via {channel}",
            "Only part of my {amount} payout arrived in {channel}",
        ]
    ).format(**ctx)
    tail = rng.choice(
        [
            "and nothing has arrived in my wallet yet.",
            "can you check the payout status for me?",
            "and now my cash-out button is completely greyed out.",
            "without any explanation email.",
            "while the rest is still stuck in processing.",
            "please let me know when the funds will clear.",
        ]
    ).format(**ctx)
    return f"{lead}, {tail}"


def _compose_account_ban(rng: random.Random, bucket: str) -> str:
    ctx = {
        "game": rng.choice(GAMES),
        "amount": rng.choice(AMOUNTS),
        "channel": rng.choice(CHANNELS),
        "device": rng.choice(DEVICES),
        "duration": rng.choice(DURATIONS),
    }
    if bucket == "short":
        return rng.choice(
            [
                "banned for no reason",
                "account locked error 403",
                "unban my {game} profile plz",
                "suspended after phone upgrade",
                "cant login facebook locked",
                "appeal permanent account ban",
                "account frozen under review",
                "profile disabled after login",
                "wrongful multi account ban",
                "unlock my suspended {game}",
            ]
        ).format(**ctx)
    if bucket == "hard":
        return rng.choice(
            [
                "I requested a {amount} {channel} withdrawal and the next morning my entire {game} account got suspended!",
                "Your anti-cheat flagged me in {game} and locked my login—I never used a bot, please lift the ban!",
                "I deposited {amount} via {channel} yesterday and now I'm locked out with a permanent suspension notice.",
                "Thought {game} was crashing on {device}, then saw error 403 saying my account was disabled.",
                "Someone falsely reported me after losing a cash match and now my account is frozen—how do I appeal?",
                "After updating {game} on {device} my profile popped up 'account restricted for security review'.",
                "Why did I get banned for multi-accounting when my brother just plays {game} on the same home WiFi?",
                "Can I still recover my {amount} wallet balance if my {game} profile was locked after using hotel VPN?",
                "I entered too many wrong passwords while trying to withdraw {amount} and now my account is suspended.",
                "No bug or network drop here—I literally get 'account permanently banned' every time I sign in with Apple.",
            ]
        ).format(**ctx)
    if bucket == "long":
        part1 = rng.choice(
            [
                "I opened {game} on my new {device} today and got hit with a popup saying my account is permanently suspended.",
                "Earlier this week I traveled overseas and forgot to switch off my VPN before launching {game}.",
                "I've been a loyal player on {game} for over a year with zero violations.",
            ]
        ).format(**ctx)
        part2 = rng.choice(
            [
                "I have never shared credentials, never installed third-party scripts, and never made a second profile—my spouse just plays on the same WiFi.",
                "Immediately after logging in I got error 403 account disabled, and now neither Facebook nor Apple login lets me enter the lobby.",
                "My account was frozen right after winning a {amount} bracket, and I still have {amount} sitting inside my wallet.",
            ]
        ).format(**ctx)
        part3 = rng.choice(
            [
                "Please escalate this to a human reviewer so I can verify my ID and get my account unlocked.",
                "Where do I submit my formal ban appeal and identity documents?",
                "Kindly check my login logs and remove the automated restriction.",
            ]
        ).format(**ctx)
        return f"{part1} {part2} {part3}"

    lead = rng.choice(
        [
            "My {game} account was suddenly suspended after switching to {device}",
            "Got a permanent ban notice claiming multiple accounts",
            "Can't sign in with Facebook anymore because it says account locked",
            "Please appeal my suspension on {game}",
            "My profile got restricted after accidentally leaving VPN on",
            "Locked out of {game} login with error 403 account disabled",
            "Account got flagged and frozen right after winning {amount}",
            "Locked myself out after too many failed password attempts",
        ]
    ).format(**ctx)
    tail = rng.choice(
        [
            "I never broke any fair play rules.",
            "and I still have {amount} in my balance.",
            "my partner just shares the same WiFi router.",
            "please tell me how to verify my identity and unlock it.",
            "can a moderator review and lift the ban?",
            "please restore access to my profile.",
        ]
    ).format(**ctx)
    return f"{lead}, {tail}"


def _compose_cheating_report(rng: random.Random, bucket: str) -> str:
    ctx = {
        "game": rng.choice(GAMES),
        "amount": rng.choice(AMOUNTS),
        "device": rng.choice(DEVICES),
        "handle": rng.choice(HANDLES),
    }
    if bucket == "short":
        return rng.choice(
            [
                "report {handle} using bot",
                "{handle} hacking in {game}",
                "impossible score by {handle}",
                "auto tapper cheat in match",
                "player {handle} is cheating",
                "rigged match vs {handle}",
                "{handle} speed hack {game}",
                "ban cheater {handle} plz",
                "bot script in {amount} room",
                "suspicious score jump {handle}",
            ]
        ).format(**ctx)
    if bucket == "hard":
        return rng.choice(
            [
                "Why wasn't {handle} banned yet? They finished {game} in 6 seconds with 99000 points—definitely a cheater!",
                "Forget refunding my {amount} entry fee, I just want {handle} audited and kicked for using speed hacks.",
                "At first I thought my {device} lagged, then I checked the replay and saw {handle} tapping impossibly fast.",
                "In the {amount} tournament, {handle} somehow exploited a freeze glitch to force opponents to time out.",
                "Is it allowed under tournament rules for {handle} to run an emulator bot? Please check match #{mid}.",
                "Lost {amount} head-to-head because {handle} manipulated the match clock—please inspect their cheat logs.",
                "My opponent {handle} scored 40k points after the timer already hit 0:00—clearly modded APK or hack.",
                "After {game} crashed on me, wait no, my opponent {handle} actually triggered an exploit when losing.",
                "Why did my {amount} match settle as a loss when {handle} cleared 52 cards in 4 seconds?",
                "Reporting {handle} for win-trading and collusion with another account in the {amount} weekend bracket.",
            ]
        ).format(mid=rng.randint(10000, 99999), **ctx)
    if bucket == "long":
        part1 = rng.choice(
            [
                "Submitting an urgent fair-play report against {handle} from my {amount} cash match in {game}.",
                "Something very suspicious happened in the {amount} {game} leaderboard tonight involving {handle}.",
                "Just finished two matches in a row against {handle} and both replays look completely automated.",
            ]
        ).format(**ctx)
        part2 = rng.choice(
            [
                "Normal top players take 45 to 70 seconds to clear a board, yet {handle} finished the entire deck in under 10 seconds with zero hesitation between moves.",
                "Right as the final second ticked down, {handle}'s score jumped by 25,000 points instantaneously, which is physically impossible on a touchscreen.",
                "Several players in our bracket noticed {handle} posting identical inhuman completion times every single round.",
            ]
        ).format(**ctx)
        part3 = rng.choice(
            [
                "Please review the server replay logs and ban any macro or modded client usage.",
                "Kindly audit {handle}'s account so real players get a fair competition.",
                "Hope your anti-cheat team investigates {handle} before they ruin more cash rooms.",
            ]
        ).format(**ctx)
        return f"{part1} {part2} {part3}"

    lead = rng.choice(
        [
            "Opponent {handle} finished the entire {game} board in 8 seconds",
            "Reporting player {handle} for auto-tapper scripts in the {amount} bracket",
            "Please inspect the replay against {handle}",
            "I suspect {handle} is colluding or exploiting a scoring glitch in {game}",
            "Matched against {handle} three times in {game}",
            "Want to report third-party cheat software used by {handle}",
            "How did {handle} clear every card before the timer moved 5 seconds",
            "Flagging unfair play by {handle} in the {amount} prize pool room",
        ]
    ).format(**ctx)
    tail = rng.choice(
        [
            "obviously running a bot.",
            "their score jumped impossibly at the last millisecond.",
            "and they posted inhuman scores every single round.",
            "please audit their account immediately.",
            "clearly using speed hacks or a macro.",
            "can anti-cheat check this match?",
        ]
    ).format(**ctx)
    return f"{lead}, {tail}"


def _compose_tournament_rules(rng: random.Random, bucket: str) -> str:
    ctx = {
        "game": rng.choice(GAMES),
        "amount": rng.choice(AMOUNTS),
        "device": rng.choice(DEVICES),
        "duration": rng.choice(DURATIONS),
    }
    if bucket == "short":
        return rng.choice(
            [
                "how does tie breaker work",
                "do bonus tickets expire",
                "bonus cash vs real cash",
                "tournament matchmaking rules",
                "prize pool split 10 players",
                "state eligibility cash games",
                "pending match timeout rule",
                "how leaderboard points calculate",
                "entry fee refund if cancelled",
                "can i play on two devices",
            ]
        ).format(**ctx)
    if bucket == "hard":
        return rng.choice(
            [
                "Before I deposit {amount}, can you confirm whether bonus cash from promos can ever be withdrawn or only used as entry fee?",
                "My opponent hasn't finished after 2 hours—not accusing them of cheating, just asking what the timeout rule is.",
                "Why did my {amount} tournament stay pending for {duration}? Is there a rule on minimum seats before it settles?",
                "No bug here, I just don't understand why 1st place paid {amount} when the lobby prize pool showed more.",
                "If my WiFi drops for 5 seconds mid-match, does the tournament rule forfeit my score or let me resume?",
                "Quick fair-play policy question: am I allowed to play {game} on both my iPad and {device} under one profile without getting banned?",
                "When a {amount} bracket cancels for low players, do we get real cash back or bonus cash?",
                "How does skill-based matchmaking work in {game} when someone with 10x my trophies enters the {amount} room?",
                "Does using a promo ticket in {game} exclude me from seasonal leaderboard points?",
                "Wait—if two players tie down to the exact millisecond in {game}, how is the {amount} prize split?",
            ]
        ).format(**ctx)
    if bucket == "long":
        part1 = rng.choice(
            [
                "Hey team, I'm new to {game} and want to understand the tournament rules before entering larger {amount} brackets.",
                "Could someone clarify how prize distribution and bonus cash rules work in {game}?",
                "Have a couple of policy questions regarding weekend cups and matchmaking in {game}.",
            ]
        ).format(**ctx)
        part2 = rng.choice(
            [
                "First, if two players tie for second place in a 12-player bracket, does the tie-breaker check completion time or remaining cards? Second, if a room doesn't fill within 24 hours, is the {amount} entry returned as withdrawable cash or bonus cash?",
                "Earlier I entered a {amount} event using half real cash and half bonus cash, placed third, and noticed my payout was split unevenly between redeemable and bonus balances.",
                "I'd also like to know whether unused seasonal tickets expire on Sunday at midnight UTC and which US states are restricted from paid cash rooms.",
            ]
        ).format(**ctx)
        part3 = rng.choice(
            [
                "Thanks for explaining how the rules work!",
                "Just want to be clear on the official rules before playing more.",
                "Appreciate a quick breakdown of the scoring and payout rules.",
            ]
        ).format(**ctx)
        return f"{part1} {part2} {part3}"

    lead = rng.choice(
        [
            "How does the tie-breaker rule work in {game}",
            "Do unused bonus cash tickets expire",
            "Why am I matched against higher-level players in the {amount} bracket",
            "Can you explain how leaderboard points are calculated",
            "What is the difference between redeemable cash and bonus cash",
            "How many finishers share the prize pool in a 10-player {game} event",
            "If an opponent never plays their round",
            "Are players from all US states eligible for paid {amount} tournaments",
        ]
    ).format(**ctx)
    tail = rng.choice(
        [
            "when two players finish with the same score?",
            "if I don't join an event before Sunday?",
            "during the weekend cup?",
            "when entering a cash match?",
            "how long until the tournament result officially settles?",
            "please clarify the official rules.",
        ]
    ).format(**ctx)
    return f"{lead}, {tail}"


def _compose_technical_bug(rng: random.Random, bucket: str) -> str:
    ctx = {
        "game": rng.choice(GAMES),
        "amount": rng.choice(AMOUNTS),
        "device": rng.choice(DEVICES),
    }
    if bucket == "short":
        return rng.choice(
            [
                "game crashed mid match",
                "stuck loading at 80%",
                "app freezes on {device}",
                "audio cuts out after ads",
                "laggy frames since update",
                "claim reward button broken",
                "black screen opening {game}",
                "touch controls not responding",
                "server disconnect error",
                "gallery upload hangs app",
            ]
        ).format(**ctx)
    if bucket == "hard":
        return rng.choice(
            [
                "Every time I tap the {amount} tournament lobby banner on {device}, {game} crashes straight to home screen.",
                "The withdrawal history page turns completely blank white on {device} after today's update so nothing loads.",
                "I wasn't disconnecting on purpose—the touch screen literally stopped registering card taps halfway through {game}.",
                "Store page UI overlaps the notch on {device} and the close button is unclickable, please fix the layout glitch.",
                "Whenever I enter a {amount} room my screen flips upside down and freezes the animation until I force restart.",
                "Push notifications fire 20 times a second and crash {game} in the background on {device}.",
                "After watching a rewarded video ad to earn bonus tickets, the X button freezes and locks the whole app.",
                "My opponent didn't cheat, the match timer itself glitched and skipped from 0:45 straight to 0:00 on {device}.",
                "Can't click the PayPal link button on {device} because the keyboard covers the form and won't dismiss.",
                "Update 4.8 broke {game} startup—stuck at 80% loading bar forever on solid fiber WiFi.",
            ]
        ).format(**ctx)
    if bucket == "long":
        part1 = rng.choice(
            [
                "Ever since updating {game} to the newest build on my {device} this morning, the client has been unstable.",
                "Reporting a reproducible UI and performance crash bug on {device}.",
                "Having severe technical issues with {game} right after installing the latest patch.",
            ]
        ).format(**ctx)
        part2 = rng.choice(
            [
                "Every second match, with around 15 seconds left, animations stutter badly, the background audio loops, and then the app crashes back to the home screen.",
                "When a rewarded ad finishes playing, the overlay fails to dismiss cleanly—the close X stops responding and frame rate drops to 5 FPS across the lobby until I force-kill the app.",
                "My WiFi connection is rock solid and every other app works fine, yet {game} freezes at 80% loading or drops server connection mid-board.",
            ]
        ).format(**ctx)
        part3 = rng.choice(
            [
                "It has happened four times today already—looks like a memory leak in the new update.",
                "Please pass crash logs and device info ({device}) to your mobile engineering team.",
                "Let me know if there's a hotfix patch or cache clear workaround.",
            ]
        ).format(**ctx)
        return f"{part1} {part2} {part3}"

    lead = rng.choice(
        [
            "{game} keeps crashing to home screen on my {device}",
            "The app froze at 80% loading during my {amount} match",
            "Lost server connection mid-game even with full WiFi bars",
            "Audio cuts out and screen flickers after video ads on {device}",
            "The daily reward claim button does nothing when tapped",
            "Match timer froze at 0:01 in {game}",
            "Can't upload screenshots in chat because the app hangs",
            "Severe lag and frame drops during blitz rounds on {device}",
        ]
    ).format(**ctx)
    tail = rng.choice(
        [
            "right after installing today's patch.",
            "and kicked me out of the round.",
            "and cards stopped responding completely.",
            "until I force-close and relaunch.",
            "ever since updating to the latest version.",
            "making the game nearly unplayable.",
        ]
    ).format(**ctx)
    return f"{lead}, {tail}"


COMPOSERS = {
    "payment_billing": _compose_payment_billing,
    "withdrawal_issue": _compose_withdrawal_issue,
    "account_ban": _compose_account_ban,
    "cheating_report": _compose_cheating_report,
    "tournament_rules": _compose_tournament_rules,
    "technical_bug": _compose_technical_bug,
}


def build_samples(samples_per_class: int = 300, seed: int = 42) -> List[Dict]:
    rng = random.Random(seed)
    records: List[Dict] = []

    for label_name, composer in COMPOSERS.items():
        n_short = int(samples_per_class * 0.15)
        n_hard = int(samples_per_class * 0.25)
        n_long = int(samples_per_class * 0.15)
        n_std = samples_per_class - n_short - n_hard - n_long

        bucket_plan = [("short", n_short), ("standard", n_std), ("hard", n_hard), ("long", n_long)]
        for bucket_name, count in bucket_plan:
            for _ in range(count):
                raw = composer(rng, bucket_name)
                text = inject_realistic_noise(raw, rng)
                records.append({"text": text, "label": label_name})

    # Inject ~3% realistic borderline/ambiguous multi-intent tickets to mirror real support queues
    borderline = [
        ("Game crashed during my $19.99 Apple Pay checkout and now the charge is pending—should I worry?", "payment_billing"),
        ("Tried to cash out $25 after winning a match, then got error 403 account disabled.", "account_ban"),
        ("Opponent finished in 7 seconds and stole my $10 entry fee, can I get refunded or ban them?", "cheating_report"),
        ("Lost connection in the middle of a $25 match because the app froze—refund entry fee or bug?", "technical_bug"),
        ("Bonus cash disappeared when I tried withdrawing $50 to PayPal—is that a payout bug or a rule?", "tournament_rules"),
        ("My $15 withdrawal failed after I updated the app on iOS 18, screen went white.", "withdrawal_issue"),
    ]
    n_border = max(1, int(len(records) * 0.02))
    for i in range(n_border):
        txt, lbl = borderline[i % len(borderline)]
        records.append({"text": inject_realistic_noise(txt, rng), "label": lbl})

    rng.shuffle(records)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate realistic English game CS dataset")
    parser.add_argument("--output", type=str, default="data/raw_tickets.jsonl")
    parser.add_argument("--samples-per-class", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    records = build_samples(samples_per_class=args.samples_per_class, seed=args.seed)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    word_counts = [len(r["text"].split()) for r in records]
    print(
        f"[Dataset] Saved {len(records)} tickets to {out_path} "
        f"(words min={min(word_counts)}, median={sorted(word_counts)[len(word_counts)//2]}, max={max(word_counts)})"
    )


if __name__ == "__main__":
    main()
