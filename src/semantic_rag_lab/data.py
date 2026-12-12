"""Deterministic fictional data: 240 help-center docs, 60 labeled questions.

Everything is generated from seeded templates in this file — no network,
no external dataset, no real company data. Gold labels are known by
construction, which makes the benchmark reproducible and the grader honest.
"""

from __future__ import annotations

from .models import Document, Question

# slug, category, product, title, symptom keywords (doc language),
# fix keywords, lay paraphrase (user language, avoids doc keywords)
SCENARIOS = [
    ("vpn-home", "vpn", "NorthGate VPN",
     "VPN tunnel fails from home network",
     "remote access tunnel disconnects on residential broadband, gateway unreachable, split tunnel routing",
     "restart tunnel service, flush DNS cache, disable IPv6 binding, reimport gateway profile",
     "my laptop connects fine at the office but at home I cannot reach anything internal"),
    ("vpn-mfa", "vpn", "NorthGate VPN",
     "VPN sign-in loop after MFA approval",
     "authentication loop, multifactor approval accepted then session token rejected, gateway re-prompts",
     "clear cached credentials, resync authenticator clock, re-enroll device certificate",
     "I approve the phone prompt and it just asks me to sign in again and again"),
    ("wifi-drop", "network", "Office Wi-Fi",
     "Wireless association drops every few minutes",
     "802.11 roaming, access point band steering, signal attenuation, channel congestion",
     "pin to 5 GHz band, update wireless driver, forget and rejoin SSID",
     "the internet keeps cutting out in the meeting rooms and coming back"),
    ("dns-internal", "network", "Office Wi-Fi",
     "Internal hostnames do not resolve",
     "DNS suffix search list, conditional forwarder, stale resolver cache, intranet records",
     "renew DHCP lease, verify suffix list, clear resolver cache",
     "public websites load but our internal pages say server not found"),
    ("email-sync", "email", "MailClient Pro",
     "Mailbox stops synchronizing new messages",
     "IMAP idle connection, ost file corruption, cached mode synchronization errors",
     "rebuild offline cache, compact mailbox store, toggle cached mode",
     "new emails stopped arriving on my laptop though they show on my phone"),
    ("email-attach", "email", "MailClient Pro",
     "Large attachments rejected by mail gateway",
     "message size limit, attachment quarantine, gateway policy threshold megabytes",
     "share via managed storage link, compress archive, request limit exception",
     "I cannot send the big presentation file, it bounces back every time"),
    ("password-reset", "account", "Identity Portal",
     "Password reset link expires immediately",
     "reset token lifetime, clock skew, single-use link invalidation, directory replication",
     "request fresh token, check system clock, complete reset within window",
     "the link they email me says expired the moment I click it"),
    ("account-locked", "account", "Identity Portal",
     "Account locked after sign-in attempts",
     "lockout threshold, stale credential retries, service account authentication failures",
     "wait lockout window, remove stale saved passwords, unlock via help desk",
     "it says my account is locked and I only typed my password twice"),
    ("laptop-battery", "hardware", "TravelBook 14",
     "Battery drains rapidly while lid closed",
     "sleep state power draw, wake timers, firmware standby consumption, background tasks",
     "disable wake timers, update firmware, calibrate battery gauge",
     "I close the lid at night with plenty of charge and it is dead by morning"),
    ("laptop-fan", "hardware", "TravelBook 14",
     "Fan noise and thermal throttling under load",
     "thermal paste degradation, heatsink dust, CPU frequency throttling, fan curve",
     "clean vents, update thermal firmware, check background CPU usage",
     "the machine sounds like a hair dryer and everything slows down"),
    ("dock-display", "hardware", "DockStation X2",
     "External monitor not detected through dock",
     "DisplayPort alt mode, dock firmware, EDID handshake, cable bandwidth",
     "reseat dock cable, update dock firmware, try certified cable",
     "my second screen stays black when plugged in through the hub"),
    ("software-install", "software", "AppStore Enterprise",
     "Managed application installation fails",
     "package signature verification, deployment ring assignment, installer exit code",
     "retry deployment sync, clear package cache, check ring membership",
     "the app I need for work will not install from the company store"),
    ("software-crash", "software", "SheetWorks",
     "Spreadsheet application crashes opening large files",
     "memory limit, add-in conflict, corrupted workbook calculation chain",
     "disable add-ins, open in safe mode, increase cache allocation",
     "the big spreadsheet closes itself every time I open it"),
    ("printer-queue", "printer", "PrintHub 400",
     "Print jobs stuck in queue",
     "spooler service hang, driver port mismatch, queued job corruption",
     "restart spooler, clear queue folder, reinstall driver port",
     "nothing prints and the documents just sit there waiting"),
    ("printer-badge", "printer", "PrintHub 400",
     "Badge release printing does not recognize card",
     "card reader enrollment, badge format mismatch, release station authentication",
     "re-enroll badge, verify card format, restart release station",
     "I tap my badge at the printer and it acts like I am nobody"),
    ("mfa-new-phone", "security", "Authenticator App",
     "Transfer authenticator to a new phone",
     "TOTP seed migration, device enrollment, backup codes, identity verification",
     "use backup code, enroll new device, revoke old device",
     "I got a new phone and now I cannot get the codes to sign in"),
    ("phishing-report", "security", "MailClient Pro",
     "Report a suspicious message",
     "phishing triage, header analysis, malicious attachment detonation, reporting button",
     "use report button, do not click links, forward headers to security",
     "I got a weird email asking for my password, what do I do with it"),
    ("storage-quota", "storage", "CloudDrive",
     "Cloud storage quota exceeded",
     "quota allocation, version history retention, shared folder ownership accounting",
     "delete old versions, transfer shared ownership, request quota increase",
     "it says my drive is full but I barely saved anything myself"),
    ("storage-sync", "storage", "CloudDrive",
     "Files show sync conflicts between devices",
     "conflict copies, simultaneous edits, sync client versioning, file locking",
     "merge conflict copies, pause sync, update sync client",
     "the same document keeps making copies of itself with different names"),
    ("meeting-audio", "meetings", "MeetRoom",
     "No audio in video meetings",
     "default playback device, microphone permission, headset pairing profile",
     "select headset device, grant microphone permission, re-pair headset",
     "people can see me on the call but nobody can hear me talk"),
    ("meeting-recording", "meetings", "MeetRoom",
     "Meeting recording missing after session",
     "recording retention policy, cloud processing delay, organizer permission",
     "check organizer library, wait processing, verify retention window",
     "we recorded the session yesterday and the video is nowhere to be found"),
    ("vpn-slow", "vpn", "NorthGate VPN",
     "VPN throughput far below office speed",
     "tunnel MTU fragmentation, gateway load balancing, encryption overhead, packet loss",
     "lower tunnel MTU, switch gateway region, test wired connection",
     "everything through the work connection is painfully slow at home"),
    ("laptop-boot", "hardware", "TravelBook 14",
     "Laptop stuck at manufacturer logo on boot",
     "UEFI boot order, corrupted bootloader, external device boot priority",
     "remove external devices, reset boot order, run startup repair",
     "my computer turns on and just sits on the logo screen forever"),
    ("email-search", "email", "MailClient Pro",
     "Search returns no results for older mail",
     "search index corruption, archive mailbox indexing, retention policy migration",
     "rebuild search index, include archive in scope, check retention",
     "I know that email exists but searching never finds the old ones"),
]

OSES = ["Windows 11", "macOS 14", "Ubuntu 22.04", "Windows 10", "macOS 15"]
LOCATIONS = ["home office", "branch office", "headquarters", "client site", "hotel network"]


def build_documents() -> list[Document]:
    docs: list[Document] = []
    n = 0
    for si, (slug, category, product, title, symptom, fix, _para) in enumerate(SCENARIOS):
        prefix = slug.split("-")[0].upper()[:4]
        for variant in range(10):
            n += 1
            os_name = OSES[variant % len(OSES)]
            location = LOCATIONS[(variant + si) % len(LOCATIONS)]
            code = f"{prefix}-{1000 + si * 10 + variant}"
            version = f"{2 + variant // 3}.{variant % 3}"
            body = (
                f"Applies to {product} version {version} on {os_name}, "
                f"reported from {location}. Error code {code}. "
                f"Symptoms: {symptom}. "
                f"Resolution: {fix}. "
                f"If the issue persists after these steps, collect diagnostic "
                f"logs and escalate to tier two support with error code {code}."
            )
            docs.append(Document(
                doc_id=f"DOC-{n:03d}",
                title=f"{title} ({product} {version}, {os_name})",
                body=body,
                category=category,
                product=product,
                error_code=code,
            ))
    return docs


def _doc(docs: list[Document], scenario: int, variant: int) -> Document:
    return docs[scenario * 10 + variant]


def build_questions(docs: list[Document]) -> list[Question]:
    qs: list[Question] = []

    def add(kind: str, text: str, gold) -> None:
        # Exact/multi questions name a specific variant; natural,
        # paraphrase, and negation questions only identify the scenario,
        # so any of its 10 variant articles is a correct answer.
        if gold is None:
            gold_ids: tuple[str, ...] = ()
        elif isinstance(gold, tuple):
            gold_ids = gold
        else:
            gold_ids = (gold.doc_id,)
        qs.append(Question(
            question_id=f"Q{len(qs) + 1:02d}", text=text, kind=kind,
            gold_doc_ids=gold_ids,
        ))

    def scenario_gold(si: int) -> tuple[str, ...]:
        return tuple(docs[si * 10 + v].doc_id for v in range(10))

    # 10 exact-identifier questions
    for i in range(10):
        d = _doc(docs, i * 2 % 24, i % 10)
        add("exact", f"What does error code {d.error_code} mean and how do I fix it?", d)
    # 10 natural questions (doc language, no code)
    for i in range(10):
        si = (i * 3 + 1) % 24
        d = _doc(docs, si, (i + 2) % 10)
        add("natural", f"Help with {SCENARIOS[si][3].lower()} on {d.product}", scenario_gold(si))
    # 15 paraphrase questions (lay language, avoids doc keywords)
    for i in range(15):
        si = (i * 5 + 2) % 24
        d = _doc(docs, si, (i + 4) % 10)
        add("paraphrase", SCENARIOS[si][6].capitalize() + "?", scenario_gold(si))
    # 10 negation / exclusion questions
    neg = [
        (0, "My laptop connects at the office but not at home, and it is not a Wi-Fi password problem"),
        (4, "New mail is not arriving on my laptop, not a phone problem, phone shows everything"),
        (8, "Battery dies overnight with the lid closed, not while I am using it"),
        (13, "Documents sit in the print queue without printing, no error shown"),
        (15, "New phone, cannot get sign-in codes, I do not have the old phone anymore"),
        (17, "Drive says full but not because of my own files"),
        (19, "Nobody can hear me on calls, video works fine, it is not the camera"),
        (1, "I approve the sign-in prompt but it loops, not a wrong password"),
        (10, "Second monitor black through the dock, not when plugged directly into the laptop"),
        (22, "Laptop stuck on logo screen, it never reaches the sign-in page"),
    ]
    for si, text in neg:
        add("negation", text, scenario_gold(si))
    # 10 multi-constraint questions (product + OS + code/version)
    for i in range(10):
        si = (i * 7 + 3) % 24
        d = _doc(docs, si, (i * 3) % 10)
        os_name = OSES[(i * 3) % len(OSES)]
        add("multi",
            f"{d.product} on {os_name} shows {d.error_code} — "
            f"{SCENARIOS[si][6]}", d)
    # 5 unanswerable (outside the help center's scope)
    for text in [
        "How do I book a company car for next Tuesday?",
        "What is the cafeteria menu this Friday?",
        "Can I expense a standing desk for my home?",
        "Who won the office football pool last week?",
        "How many vacation days do I have left this year?",
    ]:
        add("unanswerable", text, None)
    return qs


JOHN_QUESTION = (
    "John's laptop connects fine at the office but at home he cannot "
    "reach anything internal. It is not a Wi-Fi password problem."
)
