# High-level R interface
multiresponse_lm <- function(X, Y, method = c("gpu", "cpu", "auto"), 
                             add_intercept = TRUE) {
  method <- match.arg(method)
  
  # Convert to matrices if needed
  if (is.data.frame(X)) X <- as.matrix(X)
  if (is.data.frame(Y)) Y <- as.matrix(Y)
  if (is.vector(Y)) Y <- matrix(Y, ncol = 1)
  
  # Validate dimensions
  if (nrow(X) != nrow(Y)) {
    stop("X and Y must have the same number of rows")
  }
  
  # Choose method
  if (method == "auto") {
    # Use GPU for large problems
    method <- if (ncol(Y) > 10 || nrow(X) > 1000) "gpu" else "cpu"
  }
  
  # Fit model
  if (method == "gpu") {
    result <- fit_multiresponse_gpu(X, Y, add_intercept)
  } else {
    result <- fit_multiresponse_cpu(X, Y, add_intercept)
  }
  
  # Add rownames for coefficients
  if (add_intercept) {
    coef_names <- c("(Intercept)", colnames(X))
  } else {
    coef_names <- colnames(X)
  }
  
  if (!is.null(coef_names)) {
    rownames(result$coefficients) <- coef_names
    rownames(result$std.errors) <- coef_names
  }
  
  if (!is.null(colnames(Y))) {
    colnames(result$coefficients) <- colnames(Y)
    colnames(result$fitted.values) <- colnames(Y)
    colnames(result$residuals) <- colnames(Y)
    colnames(result$std.errors) <- colnames(Y)
    names(result$r.squared) <- colnames(Y)
    names(result$rss) <- colnames(Y)
  }
  
  result$method <- method
  class(result) <- "multiresponse_lm"
  
  return(result)
}

# Print method
print.multiresponse_lm <- function(x, ...) {
  cat("Multiple Response Linear Regression\n")
  cat("Method:", x$method, "\n")
  cat("Observations:", x$n, "\n")
  cat("Predictors:", x$p, "\n")
  cat("Responses:", x$m, "\n\n")
  
  cat("R-squared values:\n")
  print(round(x$r.squared, 4))
  
  cat("\nCoefficients (first response):\n")
  coef_summary <- data.frame(
    Estimate = x$coefficients[, 1],
    Std.Error = x$std.errors[, 1],
    t.value = x$coefficients[, 1] / x$std.errors[, 1]
  )
  print(round(coef_summary, 4))
}

# Summary method
summary.multiresponse_lm <- function(object, response = 1, ...) {
  if (response > object$m) {
    stop("Response index out of bounds")
  }
  
  cat("Summary for response", response, "\n")
  if (!is.null(colnames(object$coefficients))) {
    cat("Response name:", colnames(object$coefficients)[response], "\n")
  }
  cat("\n")
  
  # Coefficient table
  coef_table <- data.frame(
    Estimate = object$coefficients[, response],
    Std.Error = object$std.errors[, response],
    t.value = object$coefficients[, response] / object$std.errors[, response]
  )
  coef_table$`Pr(>|t|)` <- 2 * pt(-abs(coef_table$t.value), 
                                  df = object$df.residual)
  
  cat("Coefficients:\n")
  print(coef_table)
  
  cat("\n")
  cat("Residual standard error:", 
      sqrt(object$rss[response] / object$df.residual), "\n")
  cat("Multiple R-squared:", object$r.squared[response], "\n")
  cat("Degrees of freedom:", object$df.residual, "\n")
  
  invisible(coef_table)
}

# Predict method
predict.multiresponse_lm <- function(object, newdata = NULL, ...) {
  if (is.null(newdata)) {
    return(object$fitted.values)
  }
  
  if (is.data.frame(newdata)) {
    newdata <- as.matrix(newdata)
  }
  
  # Add intercept if needed
  if ("(Intercept)" %in% rownames(object$coefficients)) {
    newdata <- cbind(1, newdata)
  }
  
  # Predictions
  predictions <- newdata %*% object$coefficients
  
  return(predictions)
}
