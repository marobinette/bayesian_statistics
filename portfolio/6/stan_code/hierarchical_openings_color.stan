// Model 5: Model 4 plus an opening-specific color effect.
//   y_g ~ Binomial(n_g, p_g)
//   logit(p_g) = theta[family_g] + beta_fam[family_g] * rating_g + gamma_fam[family_g] * color_g
//   theta_j ~ Normal(alpha, tau)              family log-odds, average rating, averaged over colors (centered)
//   beta_fam_j ~ Normal(beta, tau_beta)       family rating slope (non-centered)
//   gamma_fam_j ~ Normal(gamma, tau_gamma)    family color effect: White minus Black log-odds (non-centered)
// color_g = +1/2 for White, -1/2 for Black, so theta_j keeps its Model 4 meaning
// and gamma_fam_j is the difference in log-odds between the two sides.
// Like the slopes, a family's color effect is hard to estimate, so it is non-centered.
// No log_lik: we do not compare Model 5 by LOO.
data {
  int<lower=1> G;                          // number of player-games (two per game, one per player)
  int<lower=1> J;                          // number of opening families
  array[G] int<lower=0> n;                 // live moves the player made in player-game g
  array[G] int<lower=0> y;                 // blunders among those moves
  vector[G] rating;                        // standardized rating of the player
  vector[G] color;                         // +1/2 if the player had White, -1/2 if Black
  array[G] int<lower=1, upper=J> family;   // opening family of player-game g

  real alpha_mean;                         // prior settings
  real<lower=0> alpha_sd;
  real<lower=0> beta_sd;
  real<lower=0> gamma_sd;
  real<lower=0> tau_sd;
  real<lower=0> tau_beta_sd;
  real<lower=0> tau_gamma_sd;
  int<lower=0, upper=1> use_likelihood;    // 0 = sample from the prior only
}
parameters {
  real alpha;                              // log-odds of a blunder: average rating, typical opening
  real beta;                               // rating slope of a typical opening
  real gamma;                              // White minus Black log-odds, typical opening
  real<lower=0> tau;                       // spread of opening levels
  real<lower=0> tau_beta;                  // spread of opening rating slopes
  real<lower=0> tau_gamma;                 // spread of opening color effects
  vector[J] theta;                         // log-odds of a blunder in family j, average rating
  vector[J] w;                             // standardized slope deviations
  vector[J] v;                             // standardized color-effect deviations
}
transformed parameters {
  vector[J] u = theta - alpha;                   // opening effects at average rating
  vector[J] beta_fam = beta + tau_beta * w;      // rating slope in family j
  vector[J] gamma_fam = gamma + tau_gamma * v;   // color effect in family j
}
model {
  alpha ~ normal(alpha_mean, alpha_sd);
  beta ~ normal(0, beta_sd);
  gamma ~ normal(0, gamma_sd);
  tau ~ normal(0, tau_sd);                 // half-normal, since tau > 0
  tau_beta ~ normal(0, tau_beta_sd);       // half-normal
  tau_gamma ~ normal(0, tau_gamma_sd);     // half-normal
  theta ~ normal(alpha, tau);
  w ~ std_normal();
  v ~ std_normal();
  if (use_likelihood) {
    y ~ binomial_logit(n, theta[family] + beta_fam[family] .* rating + gamma_fam[family] .* color);
  }
}
generated quantities {
  array[G] int y_rep = binomial_rng(n, inv_logit(theta[family] + beta_fam[family] .* rating
                                                 + gamma_fam[family] .* color));
}
