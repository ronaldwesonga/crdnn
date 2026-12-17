\name{tune_crdnn}
\alias{tune_crdnn}
\alias{cr_evaluate}
\title{Matched Cross-Validated Selection and Predictive Evaluation}
\usage{
tune_crdnn(x, y, grid, fold, hidden = c(32L, 16L), engine = "auto",
           control = crdnn_control())
cr_evaluate(object, x, y, threshold = 0.5)
}
\arguments{
\item{x}{Numeric predictors.}
\item{y}{Binary response.}
\item{grid}{Data frame containing alpha or target_condition, lambda and eta.
Include the identity endpoint (one).}
\item{fold}{Prespecified nonmissing assessment-fold identifiers.}
\item{hidden}{Hidden-layer widths.}
\item{engine}{Transformation engine.}
\item{control}{Fixed optimization controls.}
\item{object}{Fitted classifier.}
\item{threshold}{Prespecified probability threshold.}
}
\description{Selects a configuration by pooled out-of-fold logistic loss
and separately selects the identity-endpoint baseline. Refits both using
all development data.}
\details{Each fold fits its own spectral state using fitting rows only.
Unattainable condition targets cause an error before neural fitting.
Both methods use the same folds, architecture, seed and fixed epoch budget.
The grid should offer the same penalty candidates for each adjustment.
Exact ties favor less covariance adjustment, then grid order.
The minimum cross-validation score is a selection criterion, not an
independent estimate of generalization performance. Evaluate on untouched
data or use an outer resampling loop for independent assessment.
Evaluation reports stable log-loss, Brier score, rank-based AUC and
threshold-dependent sensitivity and specificity. Undefined metrics are NA.}
\value{A list containing refitted selected and baseline classifiers, grid
scores, indices, fold identifiers and out-of-fold logits; or a named
numeric vector of performance metrics.}
