// Model 4: hierarchical opening effects on both the level and the rating slope.
//   y_g ~ Binomial(n_g, p_g)
//   logit(p_g) = theta[family_g] + beta_fam[family_g] * rating_g
//   theta_j ~ Normal(alpha, tau)          family log-odds at average rating (centered)
//   beta_fam_j ~ Normal(beta, tau_beta)   family rating slope (non-centered)
// Intercepts are centered because the data pin each theta_j down well (Iteration 3).
// Slopes are non-centered because most families say little about their own slope:
// they need games across a wide range of ratings.
data {
  int<lower=1> G;                          // number of player-games (two per game, one per player)
  int<lower=1> J;                          // number of opening families
  array[G] int<lower=0> n;                 // live moves the player made in player-game g
  array[G] int<lower=0> y;                 // blunders among those moves
  vector[G] rating;                        // standardized rating of the player
  array[G] int<lower=1, upper=J> family;   // opening family of player-game g

  real alpha_mean;                         // prior settings
  real<lower=0> alpha_sd;
  real<lower=0> beta_sd;
  real<lower=0> tau_sd;
  real<lower=0> tau_beta_sd;
  int<lower=0, upper=1> use_likelihood;    // 0 = sample from the prior only
}
parameters {
  real alpha;                              // log-odds of a blunder: average rating, typical opening
  real beta;                               // rating slope of a typical opening
  real<lower=0> tau;                       // spread of opening levels
  real<lower=0> tau_beta;                  // spread of opening rating slopes
  vector[J] theta;                         // log-odds of a blunder in family j, average rating
  vector[J] w;                             // standardized slope deviations
}
transformed parameters {
  vector[J] u = theta - alpha;             // opening effects at average rating, as in Models 2-3
  vector[J] beta_fam = beta + tau_beta * w;  // rating slope in family j
}
model {
  alpha ~ normal(alpha_mean, alpha_sd);
  beta ~ normal(0, beta_sd);
  tau ~ normal(0, tau_sd);                 // half-normal, since tau > 0
  tau_beta ~ normal(0, tau_beta_sd);       // half-normal
  theta ~ normal(alpha, tau);
  w ~ std_normal();
  if (use_likelihood) {
    y ~ binomial_logit(n, theta[family] + beta_fam[family] .* rating);
  }
}
generated quantities {
  array[G] int y_rep;
  vector[G] log_lik;
  {
    vector[G] eta = theta[family] + beta_fam[family] .* rating;
    y_rep = binomial_rng(n, inv_logit(eta));
    for (g in 1:G) {
      log_lik[g] = binomial_logit_lpmf(y[g] | n[g], eta[g]);
    }
  }
}
