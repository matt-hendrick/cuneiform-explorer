"""I-686 ordinary confirmation only. E24 on ach-test, without scoring."""

from jobs.specs.i686_confirm import Approval, nominated

PROFILE = nominated(Approval(
    "i686_confirm_ach", "ach-test", "Owner ordinary E24 authorization b09826be22",
    "a068171d743dd69f6d23de91f938f2564bd69fb286689b28b4866032b55f2b8b",
    "12f37ccf96453f5422880670dde6882b1576bae7c50965332b2718d283ebabc1",
))
