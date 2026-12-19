"""Synthetic support-ticket intent dataset, generated with a fixed seed.

Six intents: billing, delivery, bug_report, account_access, returns,
feature_request. Each example is built from a per-class template with
slot fillers (product, order number, amount, days, error code), then
one of four "kinds" is applied:

- clean (55%): the template as written. About a quarter of clean
  templates are "hard": they deliberately use vocabulary from a
  neighbouring intent (a returns ticket asking where the refund is, a
  billing ticket about a parcel that never arrived), so keyword
  matching alone is not enough.
- short (10%): a terse 2-5 word version of the intent.
- ambiguous (20%): the primary template plus material from a
  different intent — either a borrowed clause (appended or placed
  first) or, half the time, a full second template, making a genuine
  two-intent ticket. The label stays with the primary intent (the
  first-named problem wins, a common triage convention), so these
  examples carry genuinely misleading signal.
- noisy (15%): character-level typos (swaps, drops, duplications),
  sometimes with a content word dropped entirely.

About 30% of examples also get a shared filler sentence ("This is
urgent, please help") that appears across all classes and carries no
label signal.

The kind is stored on every example so error analysis can group real
mistakes by cause instead of guessing. Generation is deterministic:
the same seed always produces the same dataset, splits included.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

CLASSES = [
    "billing",
    "delivery",
    "bug_report",
    "account_access",
    "returns",
    "feature_request",
]

PRODUCTS = [
    "photo editor app",
    "fitness tracker",
    "smart speaker",
    "cloud drive",
    "video call app",
    "note taking app",
    "weather app",
    "music player",
]

TEMPLATES: dict[str, list[str]] = {
    "billing": [
        "I was charged {amount} dollars twice for my {product} subscription this month",
        "Why did my {product} plan price increase to {amount} dollars without notice",
        "Please send me an invoice for order {order} for my records",
        "My card was billed {amount} dollars but I cancelled the {product} plan last week",
        "I need a receipt showing the tax breakdown for my {product} payment",
        "The renewal charge for {product} failed but my card has enough balance",
        "Can I switch my {product} billing from monthly to yearly payments",
        "I was charged for the premium tier of {product} but I only signed up for the free trial",
        "Please explain the {amount} dollar charge from your company on my statement",
        "How do I update the payment method for my {product} subscription",
        "My {product} invoice shows a discount missing that was promised at signup",
        "I want to dispute a charge of {amount} dollars for {product}",
        # Hard templates: neighbouring-intent vocabulary, billing label.
        "I paid {amount} dollars for the {product} but the parcel never arrived, I want my money back",
        "You refunded my returned {product} to the wrong card, please fix the payment",
        "I cancelled my {product} subscription but I cannot log in to check the final bill",
        "The {product} stopped working after one day and I refuse to pay the remaining installments",
    ],
    "delivery": [
        "My {product} order {order} was supposed to arrive {days} days ago and still has not",
        "The tracking page for order {order} has not updated in {days} days",
        "Can I change the delivery address for order {order} before it ships",
        "My parcel arrived but the box was empty, order {order}",
        "How long does shipping take for the {product} to my city",
        "The courier marked order {order} as delivered but I never received it",
        "I missed the delivery attempt for order {order}, how do I reschedule",
        "My {product} shipment is stuck at the sorting facility since {days} days",
        "Please expedite order {order}, I need the {product} this week",
        "The delivery driver left my {product} at the wrong house",
        "Order {order} shows two tracking numbers, which one is correct",
        "Can I pick up my {product} from a local store instead of home delivery",
        # Hard templates.
        "I paid for express shipping on order {order} but the {product} is still not here",
        "The replacement {product} you shipped after my return is also delayed",
        "Tracking says my {product} was delivered but the app shows it in transit",
        "I want a refund of the shipping fee because order {order} arrived {days} days late",
    ],
    "bug_report": [
        "The {product} crashes every time I open the settings screen, error {code}",
        "Since the last update the {product} freezes when I try to save my work",
        "I keep getting error {code} when exporting files from the {product}",
        "The {product} shows a blank screen after login on my phone",
        "Buttons in the {product} stopped responding after the {days} day trial ended",
        "My {product} syncs only half of my files and then stops with error {code}",
        "The search function in the {product} returns wrong results since yesterday",
        "Notifications from the {product} arrive {days} hours late",
        "The {product} drains my battery completely within two hours of use",
        "Text overlaps the buttons on the {product} home screen on small displays",
        "Uploading photos to the {product} fails at 90 percent every time",
        "The {product} logs me out randomly several times a day",
        # Hard templates.
        "I cannot log in because the {product} crashes on the sign in screen with error {code}",
        "The {product} charged me after crashing during checkout, error {code}",
        "My order history page in the {product} shows the wrong delivery dates",
        "The {product} says my returned item was received but the status never updates",
    ],
    "account_access": [
        "I forgot my password and the reset email for my {product} account never arrives",
        "My {product} account was locked after too many login attempts",
        "How do I enable two factor authentication on my {product} account",
        "I changed my email address and now I cannot sign in to the {product}",
        "Someone else may have accessed my {product} account, how do I secure it",
        "The verification code for my {product} login never arrives by text",
        "I want to merge two {product} accounts into one",
        "My {product} session expires every few minutes and asks me to log in again",
        "Can I change the username on my {product} account",
        "I deleted my {product} account by mistake, can it be restored",
        "The sign in button on the {product} does nothing when I tap it",
        "How do I add a recovery email to my {product} account",
        # Hard templates.
        "I cannot access my {product} account to download the invoice I need",
        "The password reset link opens the {product} but shows an error page",
        "I need to sign in to track my {product} delivery but my account is locked",
        "My {product} account was closed after I requested a return, now I cannot log in",
    ],
    "returns": [
        "I want to return my {product} from order {order}, it does not fit my needs",
        "How do I start a return for the {product} I bought {days} days ago",
        "The {product} I received is the wrong color, I would like an exchange",
        "Can I return a {product} without the original packaging",
        "My return parcel for order {order} was received {days} days ago, where is my refund",
        "I would like to exchange my {product} for the larger model",
        "The return label for order {order} does not print correctly",
        "Is the {product} eligible for return after {days} days of use",
        "I changed my mind about the {product}, please arrange a pickup for the return",
        "The replacement {product} you sent is also faulty, I want to send it back",
        "How long does a refund take after you receive my returned {product}",
        "Can I return the {product} to a physical store instead of shipping it",
        # Hard templates.
        "Where is my refund, I sent the {product} back {days} days ago and paid return shipping",
        "The {product} keeps crashing so I want to send it back for a refund",
        "I cannot print the return label because I am locked out of my {product} account",
        "Please refund my card for the {product} I returned, the money has not arrived",
    ],
    "feature_request": [
        "Please add dark mode to the {product}, the bright screen hurts my eyes at night",
        "It would be great if the {product} supported exporting to PDF",
        "Can you add a way to schedule automatic backups in the {product}",
        "I wish the {product} had offline mode for travel",
        "Please add support for multiple languages in the {product}",
        "A bulk edit option in the {product} would save me hours every week",
        "Can the {product} get a widget for the home screen",
        "I would love keyboard shortcuts in the {product} for power users",
        "Please integrate the {product} with my calendar app",
        "It would help if the {product} let me set custom reminders",
        "Can you add a trash folder to the {product} so deletions can be undone",
        "I want the {product} to support shared folders with my team",
        # Hard templates.
        "Please add delivery tracking notifications inside the {product} account page",
        "It would help if the {product} showed refund status for returned orders",
        "Can you add a button to download invoices from the {product} billing page",
        "I wish the {product} let me report a crash with one tap instead of emailing support",
    ],
}

SHORT_TEMPLATES: dict[str, list[str]] = {
    "billing": ["refund my payment", "charged twice", "send invoice please", "wrong charge amount",
                "refund please", "bill is wrong", "payment taken twice", "invoice missing"],
    "delivery": ["where is my parcel", "order not arrived", "tracking not updating", "delivery late again",
                 "parcel missing", "still no delivery", "courier never came", "package lost"],
    "bug_report": ["app crashes", "it freezes constantly", "error on startup", "sync broken",
                   "keeps crashing", "blank screen again", "export fails", "app not working"],
    "account_access": ["cant log in", "password reset broken", "account locked", "login code missing",
                       "locked out", "sign in fails", "forgot password", "access denied"],
    "returns": ["want to return this", "exchange please", "send it back", "return label needed",
                "refund for return", "take it back", "wrong size exchange", "return pickup please"],
    "feature_request": ["add dark mode", "please add offline mode", "need export option", "widget please",
                        "add reminders please", "want pdf export", "calendar sync please", "add trash folder"],
}

# Clauses borrowed from other intents for ambiguous examples.
CROSS_CLAUSES: dict[str, str] = {
    "billing": "Also I still have not received the invoice email",
    "delivery": "Also the parcel for my other order is late",
    "bug_report": "Also the app crashed once while I was doing this",
    "account_access": "Also I had trouble signing in earlier today",
    "returns": "Also I may want to send the old one back",
    "feature_request": "Also a dark mode would be nice someday",
}

# Lead-in versions, used when the borrowed clause comes first.
CROSS_LEADS: dict[str, str] = {
    "billing": "I still have not received the invoice email",
    "delivery": "The parcel for my other order is late",
    "bug_report": "The app crashed once while I was doing this",
    "account_access": "I had trouble signing in earlier today",
    "returns": "I may want to send the old one back",
    "feature_request": "A dark mode would be nice someday",
}

# Filler sentences shared by every class: no label signal.
FILLERS = [
    "This is urgent, please help",
    "I have been a customer for years",
    "Please reply as soon as possible",
    "Thank you for your time",
    "I already checked the help pages",
]

KIND_WEIGHTS = [("clean", 0.55), ("short", 0.10), ("ambiguous", 0.20), ("noisy", 0.15)]


@dataclass(frozen=True)
class Example:
    text: str
    label: str
    kind: str  # clean | short | ambiguous | noisy
    template_id: str


def _fill(template: str, rng: random.Random) -> str:
    return template.format(
        product=rng.choice(PRODUCTS),
        order=rng.randint(1000, 9999),
        amount=rng.choice([5, 9, 12, 15, 19, 25, 30, 49, 79, 99]),
        days=rng.randint(2, 21),
        code=rng.choice(["E104", "E207", "E315", "E402", "E518", "E600"]),
    )


def _add_typos(text: str, rng: random.Random, n_typos: int = 3) -> str:
    words = text.split()
    # Sometimes a whole content word goes missing, as in hurried typing.
    if rng.random() < 0.3:
        idxs = [i for i, w in enumerate(words) if len(w) >= 4]
        if idxs:
            words.pop(rng.choice(idxs))
    for _ in range(n_typos):
        idxs = [i for i, w in enumerate(words) if len(w) >= 4]
        if not idxs:
            break
        i = rng.choice(idxs)
        w = words[i]
        op = rng.choice(["swap", "drop", "dup"])
        j = rng.randrange(len(w) - 1)
        if op == "swap":
            w = w[:j] + w[j + 1] + w[j] + w[j + 2 :]
        elif op == "drop":
            w = w[:j] + w[j + 1 :]
        else:
            w = w[:j] + w[j] + w[j:]
        words[i] = w
    return " ".join(words)


def _pick_kind(rng: random.Random) -> str:
    r = rng.random()
    acc = 0.0
    for kind, w in KIND_WEIGHTS:
        acc += w
        if r < acc:
            return kind
    return "clean"


def generate_dataset(n: int = 1500, seed: int = 42) -> list[Example]:
    """Generate ``n`` examples, balanced across the six classes."""
    rng = random.Random(seed)
    examples: list[Example] = []
    per_class = n // len(CLASSES)
    for label in CLASSES:
        for _ in range(per_class):
            kind = _pick_kind(rng)
            if kind == "short":
                tid = rng.randrange(len(SHORT_TEMPLATES[label]))
                text = SHORT_TEMPLATES[label][tid]
                template_id = f"{label}:short{tid}"
            else:
                tid = rng.randrange(len(TEMPLATES[label]))
                text = _fill(TEMPLATES[label][tid], rng)
                template_id = f"{label}:t{tid}"
                if kind == "ambiguous":
                    other = rng.choice([c for c in CLASSES if c != label])
                    roll = rng.random()
                    if roll < 0.25:
                        text = f"{text}. {CROSS_CLAUSES[other]}"
                    elif roll < 0.5:
                        text = f"{CROSS_LEADS[other]}. {text}"
                    else:
                        # Full two-intent ticket: a complete template from
                        # another class follows the primary one.
                        other_text = _fill(rng.choice(TEMPLATES[other]), rng)
                        text = f"{text}. {other_text}"
                        template_id = f"{template_id}+conflict:{other}"
                elif kind == "noisy":
                    text = _add_typos(text.lower(), rng)
                if kind in ("clean", "ambiguous") and rng.random() < 0.3:
                    text = f"{text}. {rng.choice(FILLERS)}"
            examples.append(Example(text=text, label=label, kind=kind, template_id=template_id))
    rng.shuffle(examples)
    return examples


def stratified_split(
    examples: list[Example], seed: int = 42
) -> tuple[list[Example], list[Example], list[Example]]:
    """~70/15/15 train/val/test split, stratified by (label, kind) and
    grouped by text: identical texts (common for short templates
    sampled with replacement) always land in the same split, so the
    test set never contains a verbatim copy of a training example, and
    every split carries the same share of clean/short/ambiguous/noisy
    examples. Split sizes are therefore approximate rather than exact."""
    rng = random.Random(seed)
    train, val, test = [], [], []
    buckets: dict[tuple[str, str], dict[str, list[Example]]] = {}
    for ex in examples:
        buckets.setdefault((ex.label, ex.kind), {}).setdefault(ex.text, []).append(ex)
    for key in sorted(buckets):
        groups = buckets[key]
        texts = list(groups)
        rng.shuffle(texts)
        n = sum(len(g) for g in groups.values())
        target_train, target_val = n * 0.70, n * 0.15
        counts = [0, 0, 0]
        for text in texts:
            group = groups[text]
            if counts[0] < target_train:
                train.extend(group)
                counts[0] += len(group)
            elif counts[1] < target_val:
                val.extend(group)
                counts[1] += len(group)
            else:
                test.extend(group)
                counts[2] += len(group)
    for split in (train, val, test):
        rng.shuffle(split)
    return train, val, test


def word_count(text: str) -> int:
    return len(re.findall(r"[a-z0-9]+", text.lower()))
