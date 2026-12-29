"""I-686 ordinary confirmation only. E24 on oa-test, without scoring."""

from jobs.specs.i686_confirm import Approval, nominated

PROFILE = nominated(Approval(
    "i686_confirm_oa", "oa-test", "Owner ordinary E24 authorization b09826be22",
    "ac9deb8a0bb23f7020ee58fcd9a529899831c9d1ed5cd118b5eb5f7977417979",
    "155796461149e00de92b739fb3ab1b9aca7edf784ed04bb5413187ca67413b80",
))
