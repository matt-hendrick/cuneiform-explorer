"""I-686 ordinary confirmation only. E24 on mb-test2v3, without scoring."""

from jobs.specs.i686_confirm import Approval, nominated

PROFILE = nominated(Approval(
    "i686_confirm_mb", "mb-test2v3", "Owner ordinary E24 authorization b09826be22",
    "c366eabc0696b2f426fca3ecdfafc24f01f58489cd87e45117b2b8cbd2690002",
    "d294bcec31ebe0674ea983b147407f8c842b8e48bf598dbbb80745f5b4b9f6d1",
))
