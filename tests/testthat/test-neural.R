test_that("independent objective is stable and excludes output and biases", {
  z <- matrix(c(1,-1,2,-2),2)
  w <- list(matrix(c(1,2),2,1),3,matrix(4,1,1),5)
  g <- crdnn:::.cr_forward(z,w)
  expect_equal(g,as.numeric(pmax(z%*%w[[1]]+3,0)*4+5))
  a <- crdnn:::.cr_objective(z,c(0,1),w,.1,.5)
  expect_equal(unname(a['l1']),.15)
  expect_equal(unname(a['l2']),.5)
  expect_equal(crdnn:::.cr_logloss(c(-1000,1000),c(0,1)),0)
  expect_error(crdnn_control(epochs=0),"epochs")
  expect_error(crdnn(z,c(0,0)),"binary")
})
test_that("backend objective, endpoint, persistence and fold isolation", {
  skip_if_not(identical(Sys.getenv("CRDNN_TEST_NEURAL"),"true"))
  set.seed(2026); x <- matrix(rnorm(96),24,4)
  y <- rep(c(0,1),12); ctl <- crdnn_control(epochs=2,batch_size=8)
  # Reproduce a float32 caller while the classifier trains in float64.
  a <- (function() {
    old_floatx <- keras3::config_floatx()
    old_policy <- keras3::keras$mixed_precision$global_policy()
    on.exit({
      keras3::config_set_floatx(old_floatx)
      keras3::keras$mixed_precision$set_dtype_policy(old_policy)
    }, add=TRUE)
    keras3::config_set_floatx("float32")
    keras3::keras$mixed_precision$set_dtype_policy("float32")
    obj <- crdnn(x,y,alpha=1,hidden=4,control=ctl)
    expect_identical(keras3::config_floatx(), "float32")
    expect_identical(
      as.character(keras3::keras$mixed_precision$global_policy()$name),
      "float32")
    obj
  })()
  b <- crdnn:::.cr_train(sweep(x,2,colMeans(x),"-")/sqrt(ncol(x)),
                        y,4L,.001,.5,ctl)
  expect_equal(a$initial_weights,b$initial_weights,tolerance=1e-8)
  expect_equal(a$weights,b$weights,tolerance=1e-6)
  expect_equal(a$history,b$history,tolerance=1e-6)
  expect_true(a$objective_error<1e-6)
  expect_true(a$logit_error<1e-6)
  expect_equal(predict(a,x),predict(unserialize(serialize(a,NULL)),x))
  expect_true(all(predict(a,x)>=0 & predict(a,x)<=1))
  fold <- rep(1:3,each=8)
  grid <- data.frame(alpha=c(.25,1),lambda=.001,eta=.5)
  t <- tune_crdnn(x,y,grid,fold,hidden=4,control=ctl)
  tr <- fold!=1
  manual <- crdnn(x[tr,,drop=FALSE],y[tr],alpha=.25,hidden=4,control=ctl)
  expect_equal(t$oof_logits[!tr,1],predict(manual,x[!tr,,drop=FALSE],
               type="logit"),tolerance=1e-6)
  expect_true(all(is.finite(t$oof_logits)))
  expect_equal(t$baseline$transform$coefficients$alpha,1)
})
