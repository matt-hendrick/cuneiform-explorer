"""I-686 ordinary confirmation only. E24 on nb-ebl-test, without scoring."""

from jobs.specs.i686_confirm import Approval, nominated

PROFILE = nominated(Approval(
    "i686_confirm_nb", "nb-ebl-test", "Owner ordinary E24 authorization b09826be22",
    "dbdc259542870332c37a9d56ccfe57fd67a9b37898a59a2c373c931316bbd102",
    "4f809dab9b47f18ddf67a72da6889aecd3eed5baa1a68735bf4200ae298ea17d",
))
