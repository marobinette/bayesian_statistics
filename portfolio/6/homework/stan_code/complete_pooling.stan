// Model 1: complete pooling.
// Every opening family shares the same blunder probability, given rating.
//   y_g ~ Binomial(n_g, p_g),  logit(p_g) = alpha + beta * rating_g
// g indexes player-games: one player's moves in one game.
data {
  int<lower=1> G;                       // number of player-games (two per game, one per player)
  array[G] int<lower=0> n;              // live moves the player made in player-game g
  array[G] int<lower=0> y;              // blunders among those moves
  vector[G] rating;                     // standardized rating of the player

  real alpha_mean;                      // prior settings, passed in so we can vary them
  real<lower=0> alpha_sd;
  real<lower=0> beta_sd;
  int<lower=0, upper=1> use_likelihood; // 0 = sample from the prior only
}
parameters {
  real alpha;                           // log-odds of a blunder for an average-rated player
  real beta;                            // change in log-odds per SD of rating
}
model {
  alpha ~ normal(alpha_mean, alpha_sd);
  beta ~ normal(0, beta_sd);
  if (use_likelihood) {
    y ~ binomial_logit(n, alpha + beta * rating);
  }
}
generated quantities {
  array[G] int y_rep = binomial_rng(n, inv_logit(alpha + beta * rating));
  vector[G] log_lik;
  for (g in 1:G) {
    log_lik[g] = binomial_logit_lpmf(y[g] | n[g], alpha + beta * rating[g]);
  }
}
