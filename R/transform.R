# Public API. The factorized arithmetic is retained from prototype 06.
.cr_input <- function(x) {
  if (!is.matrix(x) && !is.data.frame(x)) stop("Supply a matrix or data frame")
  x <- cr_matrix(x)
  nm <- colnames(x)
  if (!is.null(nm) && (anyNA(nm) || any(!nzchar(nm)) || anyDuplicated(nm)))
    stop("Feature names must be nonempty and unique")
  x
}
.cr_scalar <- function(x, name, lower=0) {
  if (!is.numeric(x) || length(x)!=1L || !is.finite(x) || x <= lower)
    stop("Invalid ", name)
  invisible(x)
}
.cr_dense_state <- function(x) {
  n <- nrow(x); p <- ncol(x); center <- colMeans(x)
  e <- eigen(crossprod(sweep(x,2L,center,"-"))/n, symmetric=TRUE)
  d <- e$values
  tol <- 100*.Machine$double.eps*p*max(abs(d))
  if (any(d < -tol)) stop("Unexpected negative covariance eigenvalue")
  d <- pmax(d,0)
  # Centering implies at least p-n+1 structural zero eigenvalues.
  if (p >= n) d[n:p] <- 0
  tau <- sum(d)/p
  if (!is.finite(tau) || tau <= 0) stop("Invalid mean variance")
  list(n=n,p=p,k=p,center=center,vectors=e$vectors,eigenvalues=d,
       tau=tau,feature_names=colnames(x))
}
.cr_choose <- function(st, engine, alpha, target_condition) {
  if (!is.null(target_condition)) {
    .cr_scalar(target_condition,"target_condition",0)
    alpha <- cr_alpha_from_condition(st$eigenvalues,st$p,
                                     target_condition)$alpha
  }
  cf <- cr_spectral_coefficients(st,alpha)
  A <- if (engine=="dense" && alpha!=1)
    tcrossprod(sweep(st$vectors,2L,cf$directional,"*"),st$vectors) else NULL
  structure(list(state=st,coefficients=cf,engine=engine,
                 target_condition=target_condition,operator=A),
            class="cr_transform")
}
cr_transform <- function(x, alpha=NULL, target_condition=NULL,
                         engine=c("auto","dense","factorized"),
                         dense_limit_mib=512) {
  x <- .cr_input(x)
  if (nrow(x)<2L) stop("At least two training observations required")
  engine <- match.arg(engine)
  .cr_scalar(dense_limit_mib,"dense_limit_mib")
  if (!is.null(alpha) && !is.null(target_condition))
    stop("Specify alpha or target_condition, not both")
  if (is.null(alpha) && is.null(target_condition)) alpha <- 1
  # Conservative screening estimate; not a hard peak-memory limit.
  estimate <- 8*as.double(ncol(x))^2*6
  allowed <- estimate <= dense_limit_mib*1024^2
  if (engine=="auto") engine <- if (ncol(x)<=nrow(x) && allowed)
    "dense" else "factorized"
  if (engine=="dense" && !allowed) stop("Dense resource screening limit exceeded")
  st <- if (engine=="dense") .cr_dense_state(x) else cr_spectral_state(x)
  if (engine=="factorized" && st$p >= st$n) {
    st$eigenvalues[st$n] <- 0
    st$tau <- sum(st$eigenvalues)/st$p
  }
  .cr_choose(st,engine,alpha,target_condition)
}
cr_retarget <- function(object, alpha=NULL, target_condition=NULL) {
  if (!inherits(object,"cr_transform")) stop("Expected cr_transform object")
  if (is.null(alpha)==is.null(target_condition))
    stop("Specify exactly one of alpha or target_condition")
  .cr_choose(object$state,object$engine,alpha,target_condition)
}
.cr_new <- function(object,x) {
  x <- .cr_input(x)
  if (!identical(colnames(x),object$state$feature_names))
    stop("Feature names/order mismatch")
  cr_check_new(x,object$state)
}
predict.cr_transform <- function(object,newdata,...) {
  x <- .cr_new(object,newdata); st <- object$state; cf <- object$coefficients
  if (object$engine=="factorized") z <- cr_apply_factorized(x,st,cf) else {
    xc <- sweep(x,2L,st$center,"-")
    z <- if (cf$alpha==1) xc/sqrt(st$p) else xc %*% object$operator
    dimnames(z) <- dimnames(x)
  }
  if (any(!is.finite(z))) stop("Nonfinite transformed values")
  z
}
inverse_transform <- function(object,newdata,...) UseMethod("inverse_transform")
inverse_transform.cr_transform <- function(object,newdata,...) {
  z <- .cr_new(object,newdata); st <- object$state; cf <- object$coefficients
  if (object$engine=="factorized") x <- cr_inverse_factorized(z,st,cf) else {
    xc <- if (cf$alpha==1) z*sqrt(st$p) else {
      V <- st$vectors
      tcrossprod(sweep(z %*% V,2L,1/cf$directional,"*"),V)
    }
    x <- sweep(xc,2L,st$center,"+"); dimnames(x) <- dimnames(z)
  }
  if (any(!is.finite(x))) stop("Nonfinite reconstructed values")
  x
}
cr_diagnostics <- function(object) {
  if (!inherits(object,"cr_transform")) stop("Expected cr_transform object")
  st <- object$state; cf <- object$coefficients; d <- st$eigenvalues
  rho <- d/st$tau; r <- (1-cf$alpha)*rho+cf$alpha
  omega <- (st$tau/st$p/cf$v)*rho/r
  er <- function(v) 1/sum((v/sum(v))^2)
  data.frame(engine=object$engine,n=st$n,p=st$p,p_over_n=st$p/st$n,
             alpha=cf$alpha,target_condition=if(is.null(object$target_condition))
               NA_real_ else object$target_condition,
             tau=st$tau,scale=cf$scale,
             covariance_condition=cf$covariance_condition,
             transformation_condition=cf$transformation_condition,
             effective_rank=er(d),transformed_effective_rank=er(omega),
             spectral_energy=sum(omega),state_bytes=as.numeric(object.size(st)),
             object_bytes=as.numeric(object.size(object)))
}
summary.cr_transform <- function(object,...) cr_diagnostics(object)
print.cr_transform <- function(x,...) {
  cat("Covariance-adaptive transformation (",x$engine,")\n",sep="")
  print(cr_diagnostics(x),row.names=FALSE)
  invisible(x)
}
