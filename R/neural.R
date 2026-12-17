# Fixed-epoch neural estimation; fitted parameters are plain R arrays.
.cr_number <- function(x, name, min=0, max=Inf, integer=FALSE) {
  if (!is.numeric(x) || length(x)!=1L || !is.finite(x) ||
      x<min || x>max || (integer && x!=floor(x))) stop("Invalid ",name)
  invisible(x)
}
crdnn_control <- function(epochs=200L, batch_size=32L,
                          learning_rate=0.001, seed=2026L, verbose=0L) {
  .cr_number(epochs,"epochs",1,.Machine$integer.max,TRUE)
  .cr_number(batch_size,"batch_size",1,.Machine$integer.max,TRUE)
  .cr_number(learning_rate,"learning_rate",.Machine$double.xmin)
  .cr_number(seed,"seed",0,.Machine$integer.max,TRUE)
  .cr_number(verbose,"verbose",0,2,TRUE)
  list(epochs=as.integer(epochs),batch_size=as.integer(batch_size),
       learning_rate=learning_rate,seed=as.integer(seed),
       verbose=as.integer(verbose))
}
.cr_y <- function(y,n,both=TRUE) {
  if (!(is.numeric(y)||is.logical(y)) || !is.null(dim(y)) ||
      length(y)!=n || anyNA(y) || !all(y %in% c(0,1)) ||
      (both && length(unique(y))!=2L)) stop("Expected binary 0/1 response")
  as.numeric(y)
}
.cr_hidden <- function(hidden) {
  if (!is.numeric(hidden)||!length(hidden)||any(!is.finite(hidden))||
      any(hidden<1|hidden>.Machine$integer.max|hidden!=floor(hidden)))
    stop("Invalid hidden layer sizes")
  as.integer(hidden)
}
.cr_forward <- function(z,weights) {
  for (i in seq_len(length(weights)/2L)) {
    z <- sweep(z %*% weights[[2L*i-1L]],2L,weights[[2L*i]],"+")
    if (2L*i<length(weights)) z[z<0] <- 0
  }
  out <- as.numeric(z)
  if (any(!is.finite(out))) stop("Nonfinite logits")
  out
}
.cr_logloss <- function(logit,y) {
  mean(pmax(logit,0)-y*logit+log1p(exp(-abs(logit))))
}
.cr_objective <- function(z,y,weights,lambda,eta) {
  kernels <- weights[seq.int(1L,length(weights)-2L,by=2L)]
  l1 <- lambda*eta*sum(vapply(kernels,function(w)sum(abs(w)),numeric(1)))
  l2 <- lambda*sum(vapply(kernels,function(w)sum(w^2),numeric(1)))
  risk <- .cr_logloss(.cr_forward(z,weights),y)
  c(logloss=risk,l1=l1,l2=l2,objective=risk+l1+l2)
}
.cr_train <- function(z,y,hidden,lambda,eta,control) {
  if (!requireNamespace("keras3",quietly=TRUE)) stop("Install keras3 and configure TensorFlow")
  if (!identical(keras3::config_backend(),"tensorflow"))
    stop("Configure TensorFlow in a fresh R session before training")
  # Restore R RNG state; Python/backend RNG is intentionally reset.
  had <- exists(".Random.seed",.GlobalEnv,inherits=FALSE)
  if(had) old <- get(".Random.seed",.GlobalEnv,inherits=FALSE)
  on.exit(if(had) assign(".Random.seed",old,.GlobalEnv) else
    if(exists(".Random.seed",.GlobalEnv,inherits=FALSE))
      rm(".Random.seed",envir=.GlobalEnv),add=TRUE)
  # Keras also creates model-level loss aggregation and optimizer state.
  # Explicit layer/loss dtypes alone do not determine those dtypes.
  # Temporarily use a consistent double-precision backend policy.
  old_floatx <- keras3::config_floatx()
  old_policy <- keras3::keras$mixed_precision$global_policy()
  on.exit({
    keras3::config_set_floatx(old_floatx)
    keras3::keras$mixed_precision$set_dtype_policy(old_policy)
  }, add=TRUE)
  keras3::config_set_floatx("float64")
  keras3::keras$mixed_precision$set_dtype_policy("float64")
  keras3::set_random_seed(control$seed)
  model <- keras3::keras_model_sequential(input_shape=c(ncol(z)),input_dtype="float64")
  for(h in hidden) model <- keras3::layer_dense(model,units=h,
    activation="relu",dtype="float64",kernel_regularizer=
    keras3::regularizer_l1_l2(l1=lambda*eta,l2=lambda))
  model <- keras3::layer_dense(model,units=1L,activation="linear",dtype="float64")
  keras3::compile(model,optimizer=keras3::optimizer_adam(
    learning_rate=control$learning_rate),loss=keras3::loss_binary_crossentropy(
      from_logits=TRUE,dtype="float64"),jit_compile=FALSE)
  initial <- keras3::get_weights(model)
  history <- keras3::fit(model,x=z,y=matrix(y,ncol=1L),
    epochs=control$epochs,batch_size=control$batch_size,shuffle=FALSE,
    verbose=control$verbose)
  weights <- keras3::get_weights(model)
  logits <- as.numeric(stats::predict(model,z,verbose=0L))
  reference <- .cr_forward(z,weights)
  err <- max(abs(logits-reference))/max(1,max(abs(reference)))
  obj <- .cr_objective(z,y,weights,lambda,eta)
  backend_loss <- as.numeric(keras3::evaluate(model,z,matrix(y,ncol=1L),
    batch_size=as.integer(nrow(z)),verbose=0L))
  loss_error <- abs(backend_loss-obj[["objective"]])/max(1,abs(obj[["objective"]]))
  if (!all(is.finite(c(err,obj,loss_error)))||err>1e-6||loss_error>1e-6)
    stop("Backend forward/objective verification failed")
  list(weights=weights,initial_weights=initial,history=as.numeric(history$metrics$loss),
       objective=obj,backend_loss=backend_loss,logit_error=err,
       objective_error=loss_error)
}
.cr_fit_state <- function(tr,x,y,hidden,lambda,eta,control) {
  z <- stats::predict(tr,x)
  fit <- .cr_train(z,y,hidden,lambda,eta,control)
  structure(c(list(transform=tr,hidden=hidden,lambda=lambda,eta=eta,
                   control=control),fit),class="crdnn")
}
crdnn <- function(x,y,alpha=NULL,target_condition=NULL,lambda=0.001,
                  eta=0.5,hidden=c(32L,16L),engine="auto",
                  control=crdnn_control()) {
  x <- .cr_input(x); y <- .cr_y(y,nrow(x)); hidden <- .cr_hidden(hidden)
  .cr_number(lambda,"lambda"); .cr_number(eta,"eta")
  control <- do.call(crdnn_control,control)
  tr <- cr_transform(x,alpha=alpha,target_condition=target_condition,engine=engine)
  .cr_fit_state(tr,x,y,hidden,lambda,eta,control)
}
predict.crdnn <- function(object,newdata,type=c("response","logit","class"),
                          threshold=0.5,...) {
  type <- match.arg(type)
  g <- .cr_forward(stats::predict(object$transform,newdata),object$weights)
  if(type=="logit") return(g)
  p <- stats::plogis(g)
  if(type=="response") return(p)
  .cr_number(threshold,"threshold",0,1)
  as.integer(p>=threshold)
}
summary.crdnn <- function(object,...) {
  list(transform=cr_diagnostics(object$transform),hidden=object$hidden,
       lambda=object$lambda,eta=object$eta,control=object$control,
       parameters=sum(lengths(object$weights)),objective=object$objective,
       logit_error=object$logit_error,objective_error=object$objective_error)
}
print.crdnn <- function(x,...) {
  cat("Covariance-adaptive binary neural classifier\n")
  print(summary(x)); invisible(x)
}
