\name{crdnn}
\alias{crdnn}
\alias{predict.crdnn}
\alias{summary.crdnn}
\alias{print.crdnn}
\alias{crdnn_control}
\title{Fixed-Configuration Covariance-Adaptive Neural Classification}
\usage{
crdnn(x, y, alpha = NULL, target_condition = NULL, lambda = 0.001,
      eta = 0.5, hidden = c(32L, 16L), engine = "auto",
      control = crdnn_control())
crdnn_control(epochs = 200L, batch_size = 32L,
              learning_rate = 0.001, seed = 2026L, verbose = 0L)
\method{predict}{crdnn}(object, newdata,
  type = c("response", "logit", "class"), threshold = 0.5, ...)
\method{summary}{crdnn}(object, ...)
\method{print}{crdnn}(x, ...)
}
\arguments{
\item{x}{Numeric fitting predictors, or a fitted classifier for printing.}
\item{y}{Binary numeric or logical response containing both classes.}
\item{alpha,target_condition}{Alternative covariance adjustment specifications. If both are omitted, alpha is one.}
\item{lambda}{Nonnegative overall hidden-kernel penalty.}
\item{eta}{Nonnegative relative L1 multiplier, not a mixing proportion.}
\item{hidden}{Positive integer hidden-layer widths.}
\item{engine}{Transformation engine.}
\item{control}{Optimization controls.}
\item{epochs,batch_size}{Positive integer training budget and batch size.}
\item{learning_rate}{Positive Adam learning rate.}
\item{seed}{Nonnegative integer initialization seed.}
\item{verbose}{Keras verbosity, zero to two.}
\item{object}{Fitted classifier.}
\item{newdata}{Predictors with the same feature contract as fitting data.}
\item{type}{Probability, logit or integer class prediction.}
\item{threshold}{Class probability threshold; ties predict one.}
\item{...}{Unused method arguments.}
}
\description{Fits a binary ReLU network with an unpenalized linear output
and stable logistic loss, using the optional Keras TensorFlow backend.}
\details{Hidden kernels receive lambda times the sum of eta times their
entrywise absolute values and their squared Frobenius norms. Biases and
output weights are unpenalized. Training uses fixed epochs, no shuffling,
and no validation or early stopping. Configure TensorFlow before fitting.
Training temporarily sets the Keras floating-point default and dtype policy
to float64, restoring both on exit. Backend random seeds are reset; the R
random seed is restored. Determinism
across hardware and backend versions is not guaranteed. Fitted weights are
stored as R arrays; prediction uses R matrix arithmetic, without Python.
The fit checks backend logits and the final full-data penalized objective
against independent R calculations with tolerance 1e-6, scaled by at least
one. Training history is a batch-aggregated trajectory, not the final
full-data objective. No optimizer state is retained.}
\value{A fitted \code{crdnn} object, a control list, predictions, or a summary.}
\seealso{\code{\link{cr_transform}}, \code{\link{tune_crdnn}}}
