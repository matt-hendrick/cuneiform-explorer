"""I-686 ordinary confirmation only. E24 on na-test, without scoring."""

from jobs.specs.i686_confirm import Approval, nominated

PROFILE = nominated(Approval(
    "i686_confirm_na", "na-test", "Owner ordinary E24 authorization b09826be22",
    "db5880a5c1f4b8178de6217194f071bbc07bea33a4e7b3ad89ed3d34b6ffa4f6",
    "d095df8191509b48358fd6c8945be49fe828bcf1a9a28c0b2135bf7aec346cf1",
))
