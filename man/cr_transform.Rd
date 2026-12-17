\name{cr_transform}
\alias{cr_transform}
\alias{cr_retarget}
\alias{predict.cr_transform}
\alias{inverse_transform}
\alias{inverse_transform.cr_transform}
\alias{cr_diagnostics}
\alias{print.cr_transform}
\alias{summary.cr_transform}
\title{Fit and apply a scale-matched covariance transformation}
\usage{
cr_transform(x, alpha = NULL, target_condition = NULL,
             engine = c("auto", "dense", "factorized"),
             dense_limit_mib = 512)
cr_retarget(object, alpha = NULL, target_condition = NULL)
\method{predict}{cr_transform}(object, newdata, ...)
inverse_transform(object, newdata, ...)
\method{inverse_transform}{cr_transform}(object, newdata, ...)
cr_diagnostics(object)
\method{print}{cr_transform}(x, ...)
\method{summary}{cr_transform}(object, ...)
}
\arguments{
\item{x}{Finite numeric training matrix or data frame with at least two
rows; for the print method, a fitted transformation object.}
\item{alpha}{Shrinkage intensity in (0, 1]. Defaults to one when neither
parameterization is supplied.}
\item{target_condition}{An attainable covariance condition number at least
one, mutually exclusive with alpha.}
\item{engine}{Computational representation.}
\item{dense_limit_mib}{Positive analytical screening budget in MiB for
six dense double-precision matrices; not a peak-memory guarantee.}
\item{object}{Fitted cr_transform object.}
\item{newdata}{Finite numeric matrix or data frame with identical feature
names and order, or unnamed columns when training was unnamed.}
\item{...}{Reserved for future methods.}
}
\description{Fits a centered, invertible, scale-matched covariance-adaptive
representation with covariance normalization by the number of training rows.
The identity endpoint returns centered observations divided by the square
root of the predictor dimension.}
\details{Automatic selection uses the dense representation when the
predictor dimension does not exceed the sample size and the resource
screening estimate permits it, and otherwise uses the factorized engine.
This is a heuristic, not a universal optimality guarantee. Retargeting
reuses the fitted spectral state; prediction and inversion never refit it.
Only use fitting-partition observations to estimate a state during resampling.
Spectral energy in diagnostics is calculated from eigenvalues rather than
measured directly on a transformed matrix.}
\value{The fit and retarget functions return a cr_transform object.
Prediction and inversion return matrices. Diagnostics and summary return
a one-row data frame. Print invisibly returns its input.}
\examples{
set.seed(2026)
x <- matrix(rnorm(40 * 80), 40, 80)
f <- cr_transform(x, alpha = 0.25)
z <- predict(f, x)
cr_diagnostics(f)
max(abs(inverse_transform(f, z) - x))
g <- cr_retarget(f, target_condition = 10)
summary(g)
}
