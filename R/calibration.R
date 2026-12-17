# Omitted eigenvalues must be structural zeros, not truncated positives.
cr_alpha_from_condition <- function(eigenvalues, p, target_condition,
                                    tolerance = 1e-8) {
  d <- eigenvalues
  if (!is.numeric(d) || is.complex(d) || !length(d) ||
      any(!is.finite(d)) || any(d < 0) ||
      !is.numeric(p) || length(p) != 1L || !is.finite(p) ||
      p < length(d) || p != floor(p) ||
      !is.numeric(target_condition) || !length(target_condition) ||
      any(!is.finite(target_condition)) || any(target_condition < 1) ||
      !is.numeric(tolerance) || length(tolerance) != 1L ||
      !is.finite(tolerance) || tolerance <= 0)
    stop("Invalid spectrum or calibration arguments")
  tau <- sum(d)/p
  if (!is.finite(tau) || tau <= 0) stop("Invalid mean variance")
  hi <- max(d)/tau
  lo <- if (length(d) < p) 0 else min(d)/tau
  a <- vapply(target_condition, function(K) {
    if (K == 1) return(1)
    if (lo > 0 && K >= hi/lo) stop("Unattainable target condition")
    q <- hi - K*lo
    z <- q/(q + K - 1)
    if (!is.finite(z) || z <= 0 || z > 1) stop("Invalid calibrated alpha")
    z
  }, numeric(1))
  achieved <- ((1-a)*hi+a)/((1-a)*lo+a)
  error <- abs(achieved/target_condition-1)
  if (any(!is.finite(error)) || any(error >= tolerance))
    stop("Condition calibration exceeded tolerance")
  data.frame(target_condition=target_condition, alpha=a,
             empirical_covariance_weight=1-a,
             achieved_condition=achieved,
             transformation_condition=sqrt(achieved),
             calibration_relative_error=error)
}
