"""I-686 ordinary confirmation only. E24 on ed3-test, without scoring."""

from jobs.specs.i686_confirm import Approval, nominated

PROFILE = nominated(Approval(
    "i686_confirm_ed3", "ed3-test", "Owner ordinary E24 authorization b09826be22",
    "8e19552d64f6a690fd34c837098f8656339cb4c563247725a1dc570ec5ec98ab",
    "0dc50508fded7f53016e5dc3149514994a0e7b9e0711cc4c591eaa2724c432d5",
))
