# crdnn: exact factorized covariance engine (base R prototype)
cr_matrix <- function(x) {
  x <- as.matrix(x)
  if (!is.numeric(x) || is.complex(x) || any(!is.finite(x)) ||
      nrow(x) < 1L || ncol(x) < 1L) stop("Invalid predictor matrix")
  x
}
cr_spectral_state <- function(x) {
  x <- cr_matrix(x); n <- nrow(x); p <- ncol(x)
  if (n < 2L) stop("At least two training observations required")
  center <- colMeans(x); xc <- sweep(x, 2L, center, "-")
  s <- svd(xc, nu = 0L, nv = min(n,p))
  d <- s$d^2/n; tau <- sum(d)/p
  if (!is.finite(tau) || tau <= 0) stop("Invalid mean variance")
  list(n=n,p=p,k=length(d),center=center,vectors=s$v,
       eigenvalues=d,tau=tau,feature_names=colnames(x))
}
cr_spectral_coefficients <- function(state, alpha) {
  if (!is.numeric(alpha) || length(alpha)!=1L || !is.finite(alpha) ||
      alpha<=0 || alpha>1) stop("alpha must belong to (0,1]")
  p <- state$p; rho <- state$eigenvalues/state$tau
  r <- (1-alpha)*rho+alpha
  v <- if(alpha==1) 1 else sum(rho/r)/p
  a0 <- 1/sqrt(p*v*alpha); a <- 1/sqrt(p*v*r)
  # Stable relative correction without forming rho/alpha.
  adj <- a0 * expm1(-0.5*(log(r)-log(alpha)))
  # log1p is more accurate for small relative differences.
  t <- ((1-alpha)*rho)/alpha
  ok <- is.finite(t) & t < 0.5
  adj[ok] <- a0 * expm1(-0.5*log1p(t[ok]))
  if(alpha==1) { a0 <- 1/sqrt(p); a[] <- a0; adj[] <- 0 }
  cond <- max(r)/(if(state$k<p) alpha else min(r))
  if(any(!is.finite(c(v,a0,a,adj,cond))) || v<=0 || any(a<=0))
    stop("Invalid spectral coefficients")
  list(alpha=alpha,v=v,scale=sqrt(state$tau/v),baseline=a0,
       directional=a,adjustment=adj,covariance_condition=cond,
       transformation_condition=sqrt(cond))
}
cr_check_new <- function(x,state) {
  x <- cr_matrix(x)
  if(ncol(x)!=state$p || (!is.null(state$feature_names) &&
     !identical(colnames(x),state$feature_names))) stop("Feature mismatch")
  x
}
cr_apply_factorized <- function(x,state,coefficients) {
  x <- cr_check_new(x,state); xc <- sweep(x,2L,state$center,"-")
  if(coefficients$alpha==1) return(xc/sqrt(state$p))
  V <- state$vectors
  z <- coefficients$baseline*xc + tcrossprod(
    sweep(xc %*% V,2L,coefficients$adjustment,"*"),V)
  dimnames(z) <- dimnames(x); z
}
cr_inverse_factorized <- function(z,state,coefficients) {
  z <- cr_check_new(z,state)
  if(coefficients$alpha==1) return(sweep(z*sqrt(state$p),2L,state$center,"+"))
  V <- state$vectors; a0 <- coefficients$baseline
  adj <- -coefficients$adjustment/(a0*coefficients$directional)
  xc <- z/a0 + tcrossprod(sweep(z %*% V,2L,adj,"*"),V)
  x <- sweep(xc,2L,state$center,"+"); dimnames(x) <- dimnames(z); x
}
