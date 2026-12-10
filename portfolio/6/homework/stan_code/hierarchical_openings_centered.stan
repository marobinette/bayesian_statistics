// Model 2, centered: hierarchical opening effects (partial pooling).
//   y_g ~ Binomial(n_g, p_g)
//   logit(p_g) = theta[family_g] + beta * rating_g
//   theta_j ~ Normal(alpha, tau)    population distribution of family log-odds
// Same model as hierarchical_openings.stan, with theta_j = alpha + u_j.
// Most families have enough data to pin down theta_j = alpha + u_j directly, so
// sampling theta (not alpha and u separately) removes the alpha-u ridge.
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
  int<lower=0, upper=1> use_likelihood;    // 0 = sample from the prior only
}
parameters {
  real alpha;                              // log-odds of a blunder: average rating, typical opening
  real beta;                               // change in log-odds per SD of rating
  real<lower=0> tau;                       // spread of opening effects
  vector[J] theta;                         // log-odds of a blunder in family j, average rating
}
transformed parameters {
  vector[J] u = theta - alpha;             // opening effects, as in Model 2
}
model {
  alpha ~ normal(alpha_mean, alpha_sd);
  beta ~ normal(0, beta_sd);
  tau ~ normal(0, tau_sd);                 // half-normal, since tau > 0
  theta ~ normal(alpha, tau);
  if (use_likelihood) {
    y ~ binomial_logit(n, theta[family] + beta * rating);
  }
}
generated quantities {
  array[G] int y_rep;
  vector[G] log_lik;
  {
    vector[G] eta = theta[family] + beta * rating;
    y_rep = binomial_rng(n, inv_logit(eta));
    for (g in 1:G) {
      log_lik[g] = binomial_logit_lpmf(y[g] | n[g], eta[g]);
    }
  }
}
