# Fixed-epoch, pooled out-of-fold log-loss; no external data accepted.
tune_crdnn <- function(x,y,grid,fold,hidden=c(32L,16L),engine="auto",
                       control=crdnn_control()) {
  x <- .cr_input(x); y <- .cr_y(y,nrow(x)); hidden <- .cr_hidden(hidden)
  control <- do.call(crdnn_control,control)
  if (!is.data.frame(grid)||!nrow(grid)||anyDuplicated(grid)) stop("Invalid grid")
  mode <- intersect(c("alpha","target_condition"),names(grid))
  if(length(mode)!=1L||!setequal(names(grid),c(mode,"lambda","eta")))
    stop("Grid must contain alpha or target_condition, lambda, eta")
  for(nm in names(grid)) if(!is.numeric(grid[[nm]])||any(!is.finite(grid[[nm]])))
    stop("Nonfinite or nonnumeric grid")
  if(any(grid$lambda<0|grid$eta<0)) stop("Invalid penalty")
  if(mode=="alpha" && any(grid$alpha<=0|grid$alpha>1)) stop("Invalid alpha")
  if(mode=="target_condition" && any(grid$target_condition<1)) stop("Invalid target")
  if(length(fold)!=nrow(x)||anyNA(fold)||length(unique(fold))<2L) stop("Invalid folds")
  endpoint <- which(grid[[mode]]==1)
  if(!length(endpoint)) stop("Include the identity endpoint in the grid")
  # Preflight every fold: reject unattainable targets before training any model.
  folds <- split(seq_len(nrow(x)),fold,drop=TRUE)
  states <- lapply(folds,function(te) {
    tr <- setdiff(seq_len(nrow(x)),te)
    .cr_y(y[tr],length(tr))
    cr_transform(x[tr,,drop=FALSE],alpha=1,engine=engine)
  })
  retarget <- function(st,j) do.call(cr_retarget,c(list(object=st),
    stats::setNames(list(grid[[mode]][j]),mode)))
  for(st in states) for(j in seq_len(nrow(grid))) invisible(retarget(st,j))
  oof <- matrix(NA_real_,nrow(x),nrow(grid))
  for(i in seq_along(folds)) {
    te <- folds[[i]]; tr <- setdiff(seq_len(nrow(x)),te)
    for(j in seq_len(nrow(grid))) {
      obj <- .cr_fit_state(retarget(states[[i]],j),x[tr,,drop=FALSE],y[tr],
                           hidden,grid$lambda[j],grid$eta[j],control)
      oof[te,j] <- stats::predict(obj,x[te,,drop=FALSE],type="logit")
    }
  }
  if(any(!is.finite(oof))) stop("Incomplete out-of-fold predictions")
  risk <- apply(oof,2L,.cr_logloss,y=y)
  # Exact ties favor identity/less covariance adjustment, then grid order.
  preference <- if(mode=="alpha") -grid[[mode]] else grid[[mode]]
  best <- order(risk,preference,seq_along(risk))[1L]
  baseline <- endpoint[which.min(risk[endpoint])]
  full <- cr_transform(x,alpha=1,engine=engine)
  refit <- function(j) .cr_fit_state(retarget(full,j),x,y,hidden,
    grid$lambda[j],grid$eta[j],control)
  selected <- refit(best)
  list(selected=selected,baseline=if(best==baseline) selected else refit(baseline),
       scores=cbind(grid,cv_logloss=risk),selected_index=best,
       baseline_index=baseline,fold=fold,oof_logits=oof)
}
cr_evaluate <- function(object,x,y,threshold=0.5) {
  g <- stats::predict(object,x,type="logit")
  y <- .cr_y(y,length(g),both=FALSE); p <- stats::plogis(g)
  .cr_number(threshold,"threshold",0,1)
  a <- sum(y==1); b <- sum(y==0)
  auc <- if(a&&b) (sum(rank(p)[y==1])-a*(a+1)/2)/(a*b) else NA_real_
  class <- p>=threshold
  c(n=length(y),logloss=.cr_logloss(g,y),brier=mean((p-y)^2),auc=auc,
    sensitivity=if(a) mean(class[y==1]) else NA_real_,
    specificity=if(b) mean(!class[y==0]) else NA_real_)
}
