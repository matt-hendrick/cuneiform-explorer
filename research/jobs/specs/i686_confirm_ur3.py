"""I-686 ordinary confirmation only. E24 on ur3-t150, without scoring."""

from jobs.specs.i686_confirm import Approval, nominated

PROFILE = nominated(Approval(
    "i686_confirm_ur3", "ur3-t150", "Owner ordinary E24 authorization b09826be22",
    "58afa04db4bab5da1199430a924b2c7733d712a1eb4963e0255d75ab9b2fd05f",
    "553e5d5c3bf3f60606f153bde6f14a237bc7938364de6d52713495c5018f3697",
))
