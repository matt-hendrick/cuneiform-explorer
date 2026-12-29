"""I-686 ordinary confirmation only. E24 on ob-genres, without scoring."""

from jobs.specs.i686_confirm import Approval, nominated

PROFILE = nominated(Approval(
    "i686_confirm_ob", "ob-genres", "Owner ordinary E24 authorization b09826be22",
    "0d9ad8e7424c9d8ab5db722cd83b82300514e554be971a198ba8ba23319d1946",
    "f960389c7e3c032321982e4156acbcf5e113c66959c9578ffd338f124eeb78ff",
))
