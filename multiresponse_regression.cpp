# Save as multiresponse_regression.cpp
library(Rcpp)

sourceCpp(code = '
#include <RcppArmadillo.h>
#include <arrayfire.h>

// [[Rcpp::depends(RcppArmadillo)]]
// [[Rcpp::plugins(cpp11)]]

using namespace Rcpp;

// Helper: Convert Rcpp matrix to ArrayFire array
af::array rcppToArrayFire(const arma::mat& m) {
  // ArrayFire uses column-major order (like R and Armadillo)
  af::array result(m.n_rows, m.n_cols, m.memptr());
  return result;
}

// Helper: Convert ArrayFire array to Rcpp matrix
arma::mat arrayFireToRcpp(const af::array& arr) {
  arma::mat result(arr.dims(0), arr.dims(1));
  arr.host(result.memptr());
  return result;
}

// [[Rcpp::export]]
List fit_multiresponse_gpu(const arma::mat& X, const arma::mat& Y, 
                           bool add_intercept = true) {
  try {
    // Set ArrayFire to use CUDA backend
    af::setBackend(AF_BACKEND_CUDA);
    
    int n = X.n_rows;
    int p = X.n_cols;
    int m = Y.n_cols;  // number of responses
    
    // Add intercept if requested
    arma::mat X_design;
    if (add_intercept) {
      X_design = arma::mat(n, p + 1);
      X_design.col(0).ones();
      X_design.cols(1, p) = X;
      p = p + 1;
    } else {
      X_design = X;
    }
    
    // Transfer to GPU
    af::array X_gpu = rcppToArrayFire(X_design);
    af::array Y_gpu = rcppToArrayFire(Y);
    
    // Compute X^T X (p x p)
    af::array XtX = af::matmul(X_gpu.T(), X_gpu);
    
    // Compute X^T Y (p x m)
    af::array XtY = af::matmul(X_gpu.T(), Y_gpu);
    
    // Solve: (X^T X) B = X^T Y for coefficients B (p x m)
    // af::solve handles multiple right-hand sides efficiently
    af::array B_gpu = af::solve(XtX, XtY);
    
    // Compute fitted values: Y_hat = X * B
    af::array Y_hat_gpu = af::matmul(X_gpu, B_gpu);
    
    // Compute residuals: e = Y - Y_hat
    af::array residuals_gpu = Y_gpu - Y_hat_gpu;
    
    // Compute residual sum of squares for each response
    af::array rss_gpu = af::sum(residuals_gpu * residuals_gpu, 0);
    
    // Compute R-squared for each response
    af::array Y_mean = af::mean(Y_gpu, 0);
    af::array tss_gpu = af::sum(af::pow(Y_gpu - af::tile(Y_mean, n, 1), 2), 0);
    af::array r_squared_gpu = 1.0 - (rss_gpu / tss_gpu);
    
    // Transfer results back to CPU
    arma::mat coefficients = arrayFireToRcpp(B_gpu);
    arma::mat fitted_values = arrayFireToRcpp(Y_hat_gpu);
    arma::mat residuals = arrayFireToRcpp(residuals_gpu);
    arma::vec rss = arma::vec(m);
    arma::vec r_squared = arma::vec(m);
    
    rss_gpu.host(rss.memptr());
    r_squared_gpu.host(r_squared.memptr());
    
    // Compute standard errors (sigma^2 * (X^T X)^-1)
    af::array XtX_inv = af::inverse(XtX);
    arma::mat XtX_inv_cpu = arrayFireToRcpp(XtX_inv);
    
    arma::mat std_errors(p, m);
    for (int j = 0; j < m; j++) {
      double sigma2 = rss(j) / (n - p);
      arma::vec se = arma::sqrt(sigma2 * XtX_inv_cpu.diag());
      std_errors.col(j) = se;
    }
    
    return List::create(
      Named("coefficients") = coefficients,
      Named("fitted.values") = fitted_values,
      Named("residuals") = residuals,
      Named("rss") = rss,
      Named("r.squared") = r_squared,
      Named("std.errors") = std_errors,
      Named("df.residual") = n - p,
      Named("n") = n,
      Named("p") = p,
      Named("m") = m
    );
    
  } catch(af::exception& e) {
    stop("ArrayFire error: " + std::string(e.what()));
  }
}

// CPU version for comparison
// [[Rcpp::export]]
List fit_multiresponse_cpu(const arma::mat& X, const arma::mat& Y,
                           bool add_intercept = true) {
  int n = X.n_rows;
  int p = X.n_cols;
  int m = Y.n_cols;
  
  // Add intercept if requested
  arma::mat X_design;
  if (add_intercept) {
    X_design = arma::mat(n, p + 1);
    X_design.col(0).ones();
    X_design.cols(1, p) = X;
    p = p + 1;
  } else {
    X_design = X;
  }
  
  // Compute coefficients: B = (X^T X)^-1 X^T Y
  arma::mat XtX = X_design.t() * X_design;
  arma::mat XtY = X_design.t() * Y;
  arma::mat B = arma::solve(XtX, XtY);
  
  // Fitted values and residuals
  arma::mat Y_hat = X_design * B;
  arma::mat residuals = Y - Y_hat;
  
  // RSS and R-squared
  arma::vec rss = arma::sum(arma::square(residuals), 0).t();
  arma::rowvec Y_mean = arma::mean(Y, 0);
  arma::vec tss = arma::sum(arma::square(Y.each_row() - Y_mean), 0).t();
  arma::vec r_squared = 1.0 - (rss / tss);
  
  // Standard errors
  arma::mat XtX_inv = arma::inv(XtX);
  arma::mat std_errors(p, m);
  for (int j = 0; j < m; j++) {
    double sigma2 = rss(j) / (n - p);
    std_errors.col(j) = arma::sqrt(sigma2 * XtX_inv.diag());
  }
  
  return List::create(
    Named("coefficients") = B,
    Named("fitted.values") = Y_hat,
    Named("residuals") = residuals,
    Named("rss") = rss,
    Named("r.squared") = r_squared,
    Named("std.errors") = std_errors,
    Named("df.residual") = n - p,
    Named("n") = n,
    Named("p") = p,
    Named("m") = m
  );
}

// Get ArrayFire device info
// [[Rcpp::export]]
void print_gpu_info() {
  try {
    af::setBackend(AF_BACKEND_CUDA);
    af::info();
    Rcout << "ArrayFire backend: CUDA\\n";
  } catch(af::exception& e) {
    Rcout << "CUDA not available, trying OpenCL...\\n";
    try {
      af::setBackend(AF_BACKEND_OPENCL);
      af::info();
      Rcout << "ArrayFire backend: OpenCL\\n";
    } catch(af::exception& e2) {
      Rcout << "No GPU backend available, using CPU\\n";
      af::setBackend(AF_BACKEND_CPU);
      af::info();
    }
  }
}
')

