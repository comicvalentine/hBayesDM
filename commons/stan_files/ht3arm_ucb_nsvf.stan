data {
    int<lower=1> N; // number of subjects
    int<lower=1> H; // number of horizon conditions
    int<lower=1> BT; // maximum number of block trials for a subject-horizon pair
    array[N, H] int<lower=1, upper=BT> BTsubjs; // block trials for each subject and horizon

    array[N, H, BT] vector[3] r_sum; // sum of observed reward for each bandit
    array[N, H, BT] vector[3] obs_cnt; // number of observations for each bandit
    array[N, H, BT] vector[3] novelty; // indicator for a non-sampled bandit
    array[N, H, BT] int<lower=0, upper=3> fst_chos; // first choice; 0 denotes padding
}

transformed data{
    vector[3] tau_S;
    vector[3] tau_0;
    tau_S = rep_vector(inv_square(0.8), 3); // sampling precision
    tau_0 = rep_vector(inv_square(1.5), 3); // prior precision (fixed in UCB model)
}

parameters {
    // Shared prior mean for q0 on the raw scale; transformed to [1, 10]
    // and assigned an informative prior on the bounded scale.
    real mu_q0_pr;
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
    real<lower=1, upper=10> mu_q0;
    vector<lower=1, upper=10>[N] q0;
    array[N] vector<lower=0, upper=3>[H] gamma;
    array[N] vector<lower=0.5, upper=5>[H] beta;
    array[N] vector<lower=0, upper=5>[H] eta;
    array[N] vector<lower=0, upper=0.5>[H] epsilon;

    mu_q0 = Phi_approx(mu_q0_pr) * 9 + 1;

    for (s_idx in 1:N) {
        q0[s_idx] = Phi_approx(mu_q0_pr + sigma_q0 * q0_pr[s_idx]) * 9 + 1;

        for (h_idx in 1:H) {
            gamma[s_idx][h_idx] = Phi_approx(mu_pr[h_idx][1] + sigma[h_idx][1] * gamma_pr[s_idx][h_idx]) * 3;
            beta[s_idx][h_idx] = Phi_approx(mu_pr[h_idx][2] + sigma[h_idx][2] * beta_pr[s_idx][h_idx]) * 4.5 + 0.5;
            eta[s_idx][h_idx] = Phi_approx(mu_pr[h_idx][3] + sigma[h_idx][3] * eta_pr[s_idx][h_idx]) * 5;
            epsilon[s_idx][h_idx] = Phi_approx(mu_pr[h_idx][4] + sigma[h_idx][4] * epsilon_pr[s_idx][h_idx]) * 0.5;
        }
    }
}

model {
    mu_q0 ~ normal(5, 0.5);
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
        mu_gamma[h_idx] = Phi_approx(mu_pr[h_idx][1]) * 3;
        mu_beta[h_idx] = Phi_approx(mu_pr[h_idx][2]) * 4.5 + 0.5;
        mu_eta[h_idx] = Phi_approx(mu_pr[h_idx][3]) * 5;
        mu_epsilon[h_idx] = Phi_approx(mu_pr[h_idx][4]) * 0.5;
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
