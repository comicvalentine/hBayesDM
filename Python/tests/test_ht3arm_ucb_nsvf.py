import pytest

from hbayesdm.models import ht3arm_ucb_nsvf


def test_ht3arm_ucb_nsvf():
    _ = ht3arm_ucb_nsvf(
        data="example", niter=10, nwarmup=5, nchain=1, ncore=1)


if __name__ == '__main__':
    pytest.main()
