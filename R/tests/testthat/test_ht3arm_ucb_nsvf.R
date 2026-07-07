context("Test ht3arm_ucb_nsvf")
library(hBayesDM)

test_that("Test ht3arm_ucb_nsvf", {
  # Do not run this test on CRAN
  skip_on_cran()

  expect_output(ht3arm_ucb_nsvf(
      data = "example", niter = 10, nwarmup = 5, nchain = 1, ncore = 1))
})
