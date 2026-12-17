\name{cr_alpha_from_condition}
\alias{cr_alpha_from_condition}
\title{Calibrate covariance shrinkage to a condition number}
\usage{
cr_alpha_from_condition(eigenvalues, p, target_condition,
                        tolerance = 1e-8)
}
\arguments{
\item{eigenvalues}{Nonnegative finite covariance eigenvalues. Omitted
entries must represent structural zeros, not discarded positive values.}
\item{p}{Full predictor dimension.}
\item{target_condition}{Vector of finite attainable condition numbers
at least one.}
\item{tolerance}{Positive relative calibration tolerance.}
}
\description{Computes the shrinkage intensity giving the prescribed
condition number for a scaled-identity covariance shrinkage target.}
\details{The identity endpoint is used for target one, including exact
isotropy. Unattainable targets and zero mean variance are rejected.}
\value{A data frame with target, alpha, empirical covariance weight,
achieved condition, transformation condition and relative error.}
\examples{
cr_alpha_from_condition(c(1, 2, 4), 10, c(1, 2, 10))
}
