"""I-686 ordinary confirmation only. E24 on lb-test, without scoring."""

from jobs.specs.i686_confirm import Approval, nominated

PROFILE = nominated(Approval(
    "i686_confirm_lb", "lb-test", "Owner ordinary E24 authorization b09826be22",
    "653a8d9251dd0aa6f5c77205b82e158b9d4942ecc9e95c5d805d23667a7056de",
    "1b93c74027e308bcc0f8544123cd43ca0ced8c5f1273719049689f3292458cff",
))
