"""I-686 ordinary confirmation only. E24 on oakk-test, without scoring."""

from jobs.specs.i686_confirm import Approval, nominated

PROFILE = nominated(Approval(
    "i686_confirm_oakk", "oakk-test", "Owner ordinary E24 authorization b09826be22",
    "4d3d3d504bdab3f336395f31699cada4993a8093397641cc40587379c208895a",
    "d2744e23ac00a7149a76590ef26d9991d470300fa1208d789c8e0c9e2d73dc05",
))
