"""Run all 4 weeks of Ultralearning drills for micro_lie_theory_for_slam."""

from __future__ import annotations

import week1_linalg_gaussian
import week2_ekf_2d
import week3_lie_groups
import week4_icp_2d


def main() -> None:
    week1_linalg_gaussian.main()
    week2_ekf_2d.main()
    week3_lie_groups.main()
    week4_icp_2d.main()
    print("All 4-week SLAM foundation drills passed!")


if __name__ == "__main__":
    main()
