"""One-time email codes of the account flows (design §3.2): a login's second factor, a
new email's confirmation and a password restore."""

from enum import StrEnum

CODE_DIGITS = 6
CODE_MINUTES = 10
MAX_TRIES = 5
RESEND_SECONDS = 60
MAX_SENDS_PER_DAY = 10


class CodePurpose(StrEnum):
    LOGIN = "login"
    EMAIL = "email"
    RESET = "reset"
