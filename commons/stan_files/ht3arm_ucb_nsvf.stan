data {
    int<lower=1> N; // number of subjects
    int<lower=1> H; // number of horizon conditions
    int<lower=1> BT; // maximum number of block trials for a subject-horizon pair
    array[N, H] int<lower=1, upper=BT> BTsubjs; // block trials for each subject and horizon

    array[N, H, BT] vector[3] r_sum; // sum of observed reward for each bandit
    array[N, H, BT] vector[3] obs_cnt; // number of observations for each bandit
    array[N, H, BT] vector[3] novelty; // indicator for a non-sampled bandit
    array[N, H, BT] int<lower=0, upper=3> fst_chos; // first choice; 0 denotes padding

    real<lower=0> sgm_samp; 
    real<lower=0> sgm0_fixed;
    real mu_q0_mean;
    real<lower=0> mu_q0_std;
    real<lower=0> q0_lower;
    real<lower=q0_lower> q0_upper;
    real<lower=0> gamma_lower;
    real<lower=gamma_lower> gamma_upper;
    real<lower=0> beta_lower;
    real<lower=beta_lower> beta_upper;
    real<lower=0> eta_lower;
    real<lower=eta_lower> eta_upper;
    real<lower=0> epsilon_lower;
    real<lower=epsilon_lower> epsilon_upper;
}

transformed data{
    vector[3] tau_S;
    vector[3] tau_0;
    tau_S = rep_vector(inv_square(sgm_samp), 3); // sampling precision
    tau_0 = rep_vector(inv_square(sgm0_fixed), 3); // prior precision (fixed in UCB model)
}

parameters {
    // mu_q0 is sampled directly on the reward scale so that its prior is
    // interpretable with respect to the empirical bandit reward distribution.
    // It is inverse-transformed to the probit scale only to center the
    // non-centered subject-level q0 transformation used in hBayesDM.    real<lower=q0_lower, upper=q0_upper> mu_q0;

    real<lower=q0_lower, upper=q0_upper> mu_q0;
    real<lower=0> sigma_q0;
    vector[N] q0_pr;

    // Horizon-specific group-level raw parameters.
    array[H] vector[4] mu_pr;
    array[H] vector<lower=0>[4] sigma;

    // Subject-level raw parameters (non-centered parameterization).
    array[N] vector[H] gamma_pr;
    array[N] vector[H] beta_pr;
    array[N] vector[H] eta_pr;
    array[N] vector[H] epsilon_pr;
}

transformed parameters {
    vector<lower=q0_lower, upper=q0_upper>[N] q0;
    array[N] vector<lower=gamma_lower, upper=gamma_upper>[H] gamma;
    array[N] vector<lower=beta_lower, upper=beta_upper>[H] beta;
    array[N] vector<lower=eta_lower, upper=eta_upper>[H] eta;
    array[N] vector<lower=epsilon_lower, upper=epsilon_upper>[H] epsilon;
    real mu_q0_pr;

    mu_q0_pr = inv_Phi(fmin(1 - 1e-9, fmax(1e-9, (mu_q0 - q0_lower) / (q0_upper - q0_lower))));

    for (s_idx in 1:N) {
        q0[s_idx] = Phi_approx(mu_q0_pr + sigma_q0 * q0_pr[s_idx]) * (q0_upper - q0_lower) + q0_lower;

        for (h_idx in 1:H) {
            gamma[s_idx][h_idx] = Phi_approx(mu_pr[h_idx][1] + sigma[h_idx][1] * gamma_pr[s_idx][h_idx]) * (gamma_upper - gamma_lower) + gamma_lower;
            beta[s_idx][h_idx] = Phi_approx(mu_pr[h_idx][2] + sigma[h_idx][2] * beta_pr[s_idx][h_idx]) * (beta_upper - beta_lower) + beta_lower;
            eta[s_idx][h_idx] = Phi_approx(mu_pr[h_idx][3] + sigma[h_idx][3] * eta_pr[s_idx][h_idx]) * (eta_upper - eta_lower) + eta_lower;
            epsilon[s_idx][h_idx] = Phi_approx(mu_pr[h_idx][4] + sigma[h_idx][4] * epsilon_pr[s_idx][h_idx]) * (epsilon_upper - epsilon_lower) + epsilon_lower;
        }
    }
}

model {
    mu_q0 ~ normal(mu_q0_mean, mu_q0_std);
    sigma_q0 ~ normal(0, 1);
    q0_pr ~ normal(0, 1);

    for (h_idx in 1:H) {
        mu_pr[h_idx] ~ normal(0, 1);
        sigma[h_idx] ~ normal(0, 1);
    }
    for (s_idx in 1:N) {
        gamma_pr[s_idx] ~ normal(0, 1);
        beta_pr[s_idx] ~ normal(0, 1);
        eta_pr[s_idx] ~ normal(0, 1);
        epsilon_pr[s_idx] ~ normal(0, 1);
    }

    for (h_idx in 1:H) {
        for (s_idx in 1:N) {
            for (bt_idx in 1:BTsubjs[s_idx, h_idx]) {
                vector[3] tau_n;
                vector[3] sigma_n;
                vector[3] Q_n;
                vector[3] V_n;
                vector[3] P_softmax;
                vector[3] P_final;

                //compute Q and sigma at the first choice trial using closed-form kalman filter
                tau_n = tau_0 + obs_cnt[s_idx, h_idx, bt_idx] .* tau_S;
                Q_n = (tau_0.*q0[s_idx] + tau_S.* r_sum[s_idx, h_idx, bt_idx])./tau_n;
                sigma_n = inv_sqrt(tau_n);
                
                //compute V by adding information bonus and novelty bonus
                V_n = Q_n + gamma[s_idx][h_idx] .* sigma_n + eta[s_idx][h_idx] .* novelty[s_idx, h_idx, bt_idx];
                
                //Probability: value-based(softmax with inverse temperature) + value-free(epsilon)
                P_softmax = softmax(beta[s_idx][h_idx]*V_n);
                P_final = (1-epsilon[s_idx][h_idx])*P_softmax + rep_vector(epsilon[s_idx][h_idx]/3.0, 3);
                fst_chos[s_idx, h_idx, bt_idx] ~ categorical(P_final);
            }

        }

    }

}

generated quantities{
    array[H] real mu_gamma;
    array[H] real mu_beta;
    array[H] real mu_eta;
    array[H] real mu_epsilon;

    for (h_idx in 1:H){
        mu_gamma[h_idx] = Phi_approx(mu_pr[h_idx][1]) * (gamma_upper - gamma_lower) + gamma_lower;
        mu_beta[h_idx] = Phi_approx(mu_pr[h_idx][2]) * (beta_upper - beta_lower) + beta_lower;
        mu_eta[h_idx] = Phi_approx(mu_pr[h_idx][3]) * (eta_upper - eta_lower) + eta_lower;
        mu_epsilon[h_idx] = Phi_approx(mu_pr[h_idx][4]) * (epsilon_upper - epsilon_lower) + epsilon_lower;
    }

    // For log likelihood calculation
    array[N, H, BT] real log_lik = rep_array(0.0, N, H, BT);
    
    // For posterior predictive check
    array[N, H, BT] real y_pred = rep_array(-1.0, N, H, BT);

    for (h_idx in 1:H) {

        for (s_idx in 1:N) {

            for (bt_idx in 1:BTsubjs[s_idx, h_idx]) {
                vector[3] tau_n;
                vector[3] sigma_n;
                vector[3] Q_n;
                vector[3] V_n;
                vector[3] P_softmax;
                vector[3] P_final;

                //compute Q and sigma at the first choice trial using closed-form kalman filter
                tau_n = tau_0 + obs_cnt[s_idx, h_idx, bt_idx] .* tau_S;
                Q_n = (tau_0.*q0[s_idx] + tau_S.* r_sum[s_idx, h_idx, bt_idx])./tau_n;
                sigma_n = inv_sqrt(tau_n);
                
                //compute V by adding information bonus and novelty bonus
                V_n = Q_n + gamma[s_idx][h_idx] .* sigma_n + eta[s_idx][h_idx] .* novelty[s_idx, h_idx, bt_idx];
                
                //Probability: value-based(softmax with inverse temperature) + value-free(epsilon)
                P_softmax = softmax(beta[s_idx][h_idx]*V_n);
                P_final = (1-epsilon[s_idx][h_idx])*P_softmax + rep_vector(epsilon[s_idx][h_idx]/3.0, 3);
                log_lik[s_idx, h_idx, bt_idx] = categorical_lpmf(fst_chos[s_idx, h_idx, bt_idx] | P_final);
                y_pred[s_idx, h_idx, bt_idx] = categorical_rng(P_final);

            }

        }

    }
}
