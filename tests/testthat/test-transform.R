rel <- function(a,b) norm(a-b,"F")/max(norm(b,"F"),.Machine$double.eps)
set.seed(2026)
make_x <- function(n,p) {
  x <- matrix(rnorm(n*p),n,p)
  colnames(x) <- paste0("x",seq_len(p)); x
}
test_that("public engines agree on training and genuinely new rows", {
  for (dims in list(c(40,20),c(30,30),c(20,60))) {
    x <- make_x(dims[1],dims[2]); y <- make_x(7,dims[2])
    for (a in c(.001,.25,.75,.9999,1)) {
      f <- cr_transform(x,alpha=a,engine="factorized")
      d <- cr_transform(x,alpha=a,engine="dense")
      z <- predict(f,x); w <- predict(f,y)
      expect_lt(rel(z,predict(d,x)),1e-8)
      expect_lt(rel(w,predict(d,y)),1e-8)
      expect_lt(rel(inverse_transform(f,w),y),1e-8)
      expect_lt(rel(inverse_transform(d,predict(d,y)),y),1e-8)
      expect_lt(abs(mean(rowSums(z^2))/f$state$tau-1),1e-8)
      expect_lt(abs(mean(rowSums(predict(d,x)^2))/d$state$tau-1),1e-8)
      expect_lt(rel(w[1,,drop=FALSE],predict(f,y[1,,drop=FALSE])),1e-8)
      if (a==1) expect_identical(z,sweep(x,2,colMeans(x),"-")/sqrt(ncol(x)))
    }
  }
})
test_that("calibration handles singular and full-rank spectra", {
  for (s in list(list(d=c(1,2,4,8),p=10,K=c(1,1.2,2,100,10000)),
                 list(d=c(1,2,4,8),p=4,K=c(1,2,5,7.9)))) {
    r <- cr_alpha_from_condition(s$d,s$p,s$K)
    expect_true(all(r$calibration_relative_error<1e-8))
    expect_identical(r$alpha[1],1)
  }
  expect_error(cr_alpha_from_condition(c(1,2),2,2),"Unattainable")
  expect_error(cr_alpha_from_condition(rep(1,3),3,2),"Unattainable")
  expect_equal(cr_alpha_from_condition(rep(1,3),3,1)$alpha,1)
  x <- make_x(20,60)
  f <- cr_transform(x,target_condition=10)
  expect_equal(cr_diagnostics(f)$covariance_condition,10,tolerance=1e-8)
  g <- cr_retarget(f,target_condition=2)
  expect_identical(g$state,f$state)
  expect_equal(cr_diagnostics(g)$covariance_condition,2,tolerance=1e-8)
})
test_that("fitted state, persistence and feature contract hold", {
  x <- make_x(20,40); y <- make_x(5,40)
  f <- cr_transform(x,alpha=.25); snapshot <- serialize(f,NULL)
  w <- predict(f,y)
  expect_identical(serialize(f,NULL),snapshot)
  expect_identical(predict(unserialize(snapshot),y),w)
  expect_error(predict(f,y[,40:1]),"Feature")
  expect_error(predict(f,unname(y)),"Feature")
  y[1,1] <- NA_real_; expect_error(predict(f,y),"Invalid")
  expect_error(cr_transform(matrix(1,4,4)),"variance")
  expect_error(cr_transform(x,alpha=.5,target_condition=2),"not both")
  expect_error(cr_transform(x,engine="dense",dense_limit_mib=.001),"limit")
  expect_equal(cr_transform(x)$engine,"factorized")
  expect_equal(cr_transform(make_x(40,10))$engine,"dense")
  expect_equal(cr_transform(make_x(40,10),dense_limit_mib=.001)$engine,"factorized")
})
test_that("scale and permutation equivariance survive public wrapping", {
  x <- make_x(30,50); y <- make_x(8,50); a <- .25
  f <- cr_transform(x,alpha=a); z <- predict(f,y)
  g <- cr_transform(10*x,alpha=a)
  expect_lt(rel(predict(g,10*y),10*z),1e-8)
  ix <- 50:1; h <- cr_transform(x[,ix],alpha=a)
  expect_lt(rel(predict(h,y[,ix]),z[,ix]),1e-8)
})
