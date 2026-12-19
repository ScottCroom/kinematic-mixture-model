// As SAMI_data_MixtureModel_lambda_mass_age_agefloor.stan, but the FR beta is a *scaled* beta with an
// upper cutoff L = lmax_FR (constant), so the FR lambda_R distribution ends at L rather than at 1:
//   p_FR(lambda) = Beta(lambda/L | A_FR, B_FR) / L      for 0 < lambda < L, zero above.
// The SR beta is unchanged (on [0,1]).  L must exceed every observed lambda_R, so its lower bound is
// max(lambda_r) (plus 1e-4 to keep lambda/L < 1); its prior is uniform on [max(lambda_r)+1e-4, 1].
// Gate (m, a = mass and age centred on the sample means):
//   f0(a)  = 1 / (1 + exp(-(phi0 + phi1*a)))
//   p(SR)  = f0(a) + (1-f0(a)) / (1 + exp(-[(m-mu)/sigma + gamma_age*a]))
functions{
  real sigmoid(real m, real mu, real sigma) {
    return 1.0 /(1.0 + exp(-(m-mu)/sigma));
  }

}

data{
  // Number of observations
  int N;

  // Lambda_r, mass and age values
  array[N] real lambda_r;
  array[N] real mass;
  array[N] real age;

  // prior locations
}


parameters{

  // The parameters which control the dependence of mixture probability on mass
  real mu;
  real log_sigma;

  // age-dependent floor on the SR fraction: f0(a) = inv_logit(phi0 + phi1*a)
  real phi0;
  real phi1;

  // age dependence of the logistic part of the gate (logit units per Gyr):
  real gamma_age;


  // The parameters of 'a' (alpha), which is a constant for the SRs
  real a_a_SR;
  
  // The parameters of 'b' (beta), which is a constant for the SRs
  real a_b_SR;

  // The parameters of 'a' (alpha), which is a quadratic function of age and mass for the FRs
  real a_a_FR;
  real b_a_FR;
  real c_a_FR;
  real d_a_FR;
  real e_a_FR;

  // The parameters of 'b' (beta), which is a quadratic function of age and mass for the FRs
  real a_b_FR;
  real b_b_FR;
  real c_b_FR;
  real d_b_FR;
  real e_b_FR;

  // upper cutoff of the FR lambda_R distribution (scaled beta on [0, lmax_FR]):
  real<lower=max(lambda_r) + 1e-4, upper=1> lmax_FR;

}

transformed parameters{

  // Mixture probability
  array[N] real<lower=0, upper=1> lambda;

  // A and B values for the FR and SR beta functions
  // These are a function of age and mass
  vector[N] A_FR;
  vector[N] A_SR;
  vector[N] B_FR;
  vector[N] B_SR;


  for (n in 1:N){

  // Lambda is a sigmoid function of mass, with parameters mu and sigma
  // plus a constant floor f0, so low mass SRs are not forced to zero by the logistic tail
  {
    real f0n = inv_logit(phi0 + phi1*age[n]);
    lambda[n] = f0n + (1.0 - f0n) * inv_logit((mass[n] - mu)/exp(log_sigma) + gamma_age*age[n]);
  }

  // 'a' and 'b' are linear functions of mass
  //A_SR[n] = exp(c_SR + d_SR * mass[n] + e_SR * mass[n] * mass[n]);
  //A_FR[n] = exp(c_FR + d_FR * mass[n] + e_FR * mass[n] * mass[n]);

  //B_FR[n] = exp(intercept_FR + m_FR * mass[n] + m_FR_2 * mass[n] * mass[n]);
  //B_SR[n] = exp(intercept_SR + m_SR * mass[n] + m_SR_2 * mass[n] * mass[n]);
  // change to make a and b function of age:
  // SR parameters aare a linear function of age:
  //A_SR[n] = exp(c_SR + d_SR * age[n]);
  //B_SR[n] = exp(intercept_SR + m_SR * age[n]);

// SR parameters are constant:
  A_SR[n] = exp(a_a_SR);
  B_SR[n] = exp(a_b_SR);

 // FR parameters are a quadratic fn of age and mass:
  A_FR[n] = exp(a_a_FR + b_a_FR * age[n] + c_a_FR * age[n] * age[n] + d_a_FR*mass[n] + e_a_FR*mass[n]*mass[n]);
  B_FR[n] = exp(a_b_FR + b_b_FR * age[n] + c_b_FR * age[n] * age[n] + d_b_FR*mass[n] + e_b_FR*mass[n]*mass[n]);

  }
}

// this bit sets the priors for the model
model{

  // priors for SR parameters (this is just the intercept, assuming
  // that SR mean spin does not change):
  a_b_SR ~ normal(log(1000), 1.0);
  a_a_SR ~ normal(log(6.9), 1.0);

  // priors for FRs (const term):
  a_b_FR ~ normal(log(4.5), 1.0);
  a_a_FR ~ normal(log(4.5), 1.0);

  // priors for FRs (age and mass terms):	 
  b_a_FR ~ normal(0, 1);
  c_a_FR ~ normal(0, 1);
  d_a_FR ~ normal(0, 1);
  e_a_FR ~ normal(0, 1);

  // a_b_FR ~ normal(0, 1);
  b_b_FR ~ normal(0, 1);
  c_b_FR ~ normal(0, 1);
  d_b_FR ~ normal(0, 1);
  e_b_FR ~ normal(0, 1);

  // priors for mass dep of SR/FR fraction

  mu ~ normal(0, 1);
  log_sigma ~ normal(0, 2);
  // priors on the floor: f0 ~ 0.03 at the mean age (inv_logit(-3.5)), weak age slope
  phi0 ~ normal(-3.5, 1);
  phi1 ~ normal(0, 0.5);
  gamma_age ~ normal(0, 1);

  for (n in 1:N){

    //lambda = sigmoid(mass[n], mu, sigma);
    // print("~~~~~~~~~~~~~~~~~~~")
    // print(n, " x[n] ", x[n], " locFR: ", locFR[n], " phiFR: ", phiFR, " lambda: ", lambda[n], "beta: ", beta_lpdf(x[n] | locFR[n] * phiFR, phiFR * (1-locFR[n])))
    // print(n, " x[n] ", x[n], " locSR: ", locSR[n], " phiSR: ", phiSR, " lambda: ", lambda[n], "beta: ", beta_lpdf(x[n] | locSR[n] * phiSR, phiSR * (1-locSR[n])))
    // print("~~~~~~~~~~~~~~~~~~~")
    target += log_mix(lambda[n],
                     beta_lpdf(lambda_r[n] | A_SR[n], B_SR[n]),
                     beta_lpdf(lambda_r[n] / lmax_FR | A_FR[n], B_FR[n]) - log(lmax_FR)
                     );

  }
}

generated quantities{

  vector[N] log_lik;
  vector[N] x_tilde;
  vector[N] SR_flag;


  //PPC checks
  for (i in 1:N){

    // pointwise log-likelihood (same as the model block), for WAIC / LOO / AIC / BIC:
    log_lik[i] = log_mix(lambda[i],
                         beta_lpdf(lambda_r[i] | A_SR[i], B_SR[i]),
                         beta_lpdf(lambda_r[i] / lmax_FR | A_FR[i], B_FR[i]) - log(lmax_FR));

    //Random numbers- bernoulli trial with prob. lamda to see if we have an FR or SR
    // Once we decide, based on the sigmoid function result (lambda), which it is,
    // draw a value from the beta distribution which describes spin.
    if (bernoulli_rng(lambda[i])) {
      x_tilde[i] = beta_rng(A_SR[i], B_SR[i]);
      SR_flag[i] = 0;
      }

    else {
      x_tilde[i] = lmax_FR * beta_rng(A_FR[i], B_FR[i]);
      SR_flag[i] = 1;
      }
    }

  // PRedictions

  // for (j in 1:N){



  //   pred_lam = sigmoid(mass_pred[j], mu, exp(log_sigma));
  //   // phiSR[n] = a_SR + b_SR * mass[n];
  //   // phiFR[n] = a_FR + b_FR * mass[n];
  //   if (bernoulli_rng(pred_lam)) {
  //   tmp_SR = c_SR + d_SR * mass_pred[j] + e_SR * mass_pred[j] .* mass_pred[j];
    
  //   loc_SR = sigmoid(tmp_SR, 0.0, 1.0); // Slow Rotators
  //    // Fast rotators

  //   else {
  //     tmp_FR = c_FR + d_FR * mass_pred[j] + e_FR * mass_pred[j] .* mass_pred[j];
  //   }

  // }
  }
