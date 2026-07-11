
functions{
    // bivariate normal cdf implemented on "Stan User's Guide".
    // https://mc-stan.org/docs/stan-users-guide/custom-probability.html
    // This computes p(x1 > z1 & x2 > z2) when x1 and x2 follows normal distribution, with zero mean, unit variance, correlation of "rho"

    real binormal_cdf(tuple(real, real) z, real rho) {
    real z1 = z.1;
    real z2 = z.2;
    if (z1 == 0 && z2 == 0) {
        return 0.25 + asin(rho) / (2 * pi());
    }
    real denom = sqrt((1 + rho) * (1 - rho));
    real term1 = z1 == 0
        ? (z2 > 0 ? 0.25 : -0.25)
        :  owens_t(z1, (z2 / z1 - rho) / denom);
    real term2 = z2 == 0
        ? (z1 > 0 ? 0.25 : -0.25)
        : owens_t(z2, (z1 / z2 - rho) / denom);
    real z1z2 = z1 * z2;
    real delta = z1z2 < 0 || (z1z2 == 0 && (z1 + z2) < 0);
    return 0.5 * (Phi(z1) + Phi(z2) - delta) - term1 - term2;
    }
}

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
    real mu_q0_mean;
    real<lower=0> mu_q0_std;
    real<lower=0> q0_lower;
    real<lower=q0_lower> q0_upper;
    real<lower=0> sgm0_lower;
    real<lower=sgm0_lower> sgm0_upper;
    real<lower=0> eta_lower;
    real<lower=eta_lower> eta_upper;
    real<lower=0> epsilon_lower;
    real<lower=epsilon_lower> epsilon_upper;
}

transformed data {

   vector[3] tau_S;
   tau_S = rep_vector(inv_square(sgm_samp), 3);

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
    array[H] vector[3] mu_pr;
    array[H] vector<lower=0>[3] sigma;

    // Subject-level raw parameters (non-centered parameterization).
    array[N] vector[H] sgm0_pr;
    array[N] vector[H] eta_pr;
    array[N] vector[H] epsilon_pr;
}

transformed parameters {
    vector<lower=q0_lower, upper=q0_upper>[N] q0;
    array[N] vector<lower=sgm0_lower, upper=sgm0_upper>[H] sgm0;
    array[N] vector<lower=eta_lower, upper=eta_upper>[H] eta;
    array[N] vector<lower=epsilon_lower, upper=epsilon_upper>[H] epsilon;
    real mu_q0_pr;

    mu_q0_pr = inv_Phi(fmin(1 - 1e-9, fmax(1e-9, (mu_q0 - q0_lower) / (q0_upper - q0_lower))));

    for (s_idx in 1:N) {
        q0[s_idx] = Phi_approx(mu_q0_pr + sigma_q0 * q0_pr[s_idx]) * (q0_upper - q0_lower) + q0_lower;

        for (h_idx in 1:H) {
            sgm0[s_idx][h_idx] = Phi_approx(mu_pr[h_idx][1] + sigma[h_idx][1] * sgm0_pr[s_idx][h_idx]) * (sgm0_upper - sgm0_lower) + sgm0_lower;
            eta[s_idx][h_idx] = Phi_approx(mu_pr[h_idx][2] + sigma[h_idx][2] * eta_pr[s_idx][h_idx]) * (eta_upper - eta_lower) + eta_lower;
            epsilon[s_idx][h_idx] = Phi_approx(mu_pr[h_idx][3] + sigma[h_idx][3] * epsilon_pr[s_idx][h_idx]) * (epsilon_upper - epsilon_lower) + epsilon_lower;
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
        sgm0_pr[s_idx] ~ normal(0, 1);
        eta_pr[s_idx] ~ normal(0, 1);
        epsilon_pr[s_idx] ~ normal(0, 1);
    }

    for (h_idx in 1:H) {
        for (s_idx in 1:N) {
            for (bt_idx in 1:BTsubjs[s_idx, h_idx]) {
                vector[3] tau_0;
                vector[3] tau_n;
                vector[3] sigma_n;
                vector[3] Q_n;
                vector[3] V_n;
                vector[3] P_n_raw;
                vector[3] P_n;
                vector[3] P_final;

                //convert variance to precision for readability (more simple expression)
                tau_0 = rep_vector(inv_square(sgm0[s_idx][h_idx]), 3); 
                
                //compute Q and sigma at the first choice trial using closed-form kalman filter
                tau_n = tau_0 + obs_cnt[s_idx, h_idx, bt_idx] .* tau_S;
                Q_n = (tau_0.*q0[s_idx] + tau_S.* r_sum[s_idx, h_idx, bt_idx])./tau_n;
                sigma_n = inv_sqrt(tau_n);
                
                //compute V by adding novelty bonus
                V_n = Q_n + eta[s_idx][h_idx] .* novelty[s_idx, h_idx, bt_idx];

                // Thompson sampling
                // Although the original code from Dubois & Hauser (2022) used "A matrix", repeating matrix computation for all bandit makes HMC really slow.
                // Instead, manually compute choice probability for each bandit
                vector[3] sq_sigma = square(sigma_n);

                real m1_1 = V_n[1] - V_n[2];
                real m1_2 = V_n[1] - V_n[3];
                real c1_11 = sq_sigma[1]+sq_sigma[2];
                real c1_22 = sq_sigma[1]+sq_sigma[3];
                real c1_12 = sq_sigma[1];
                
                P_n_raw[1] = binormal_cdf( (m1_1 / sqrt(c1_11), m1_2 / sqrt(c1_22)) | c1_12 / sqrt(c1_11*c1_22));
                P_n_raw[1] = fmax(1e-12, P_n_raw[1]);

                real m2_1 = V_n[2] - V_n[1];
                real m2_2 = V_n[2] - V_n[3];
                real c2_11 = sq_sigma[2]+sq_sigma[1];
                real c2_22 = sq_sigma[2]+sq_sigma[3];
                real c2_12 = sq_sigma[2];
                
                P_n_raw[2] = binormal_cdf( (m2_1 / sqrt(c2_11), m2_2 / sqrt(c2_22)) | c2_12 / sqrt(c2_11*c2_22));
                P_n_raw[2] = fmax(1e-12, P_n_raw[2]);

                real m3_1 = V_n[3] - V_n[1];
                real m3_2 = V_n[3] - V_n[2];
                real c3_11 = sq_sigma[3] + sq_sigma[1];
                real c3_22 = sq_sigma[3] + sq_sigma[2];
                real c3_12 = sq_sigma[3];
                
                P_n_raw[3] = binormal_cdf( (m3_1 / sqrt(c3_11), m3_2 / sqrt(c3_22)) | c3_12 / sqrt(c3_11*c3_22));
                P_n_raw[3] = fmax(1e-12, P_n_raw[3]);

                P_n = P_n_raw/sum(P_n_raw);
                P_final = (1-epsilon[s_idx][h_idx])*P_n + epsilon[s_idx][h_idx]/3.0;
                fst_chos[s_idx, h_idx, bt_idx] ~ categorical(P_final);
            }

        }

    }

}

generated quantities{
    array[H] real mu_sgm0;
    array[H] real mu_eta;
    array[H] real mu_epsilon;

    for (h_idx in 1:H){
        mu_sgm0[h_idx] = Phi_approx(mu_pr[h_idx][1]) * (sgm0_upper - sgm0_lower) + sgm0_lower;
        mu_eta[h_idx] = Phi_approx(mu_pr[h_idx][2]) * (eta_upper - eta_lower) + eta_lower;
        mu_epsilon[h_idx] = Phi_approx(mu_pr[h_idx][3]) * (epsilon_upper - epsilon_lower) + epsilon_lower;

    }

    // For log likelihood calculation
    array[N, H, BT] real log_lik = rep_array(0.0, N, H, BT);
    
    // For posterior predictive check
    array[N, H, BT] real y_pred = rep_array(-1.0, N, H, BT);

    for (h_idx in 1:H) {

        for (s_idx in 1:N) {
            
            for (bt_idx in 1:BTsubjs[s_idx, h_idx]) {
                vector[3] tau_0;
                vector[3] tau_n;
                vector[3] sigma_n;
                vector[3] Q_n;
                vector[3] V_n;
                vector[3] P_n_raw;
                vector[3] P_n;
                vector[3] P_final;

                //convert sigma to precision for readability (more simple expression)
                tau_0 = rep_vector(inv_square(sgm0[s_idx][h_idx]), 3); 
                
                //compute Q and sigma at the first choice trial using closed-form kalman filter
                tau_n = tau_0 + obs_cnt[s_idx, h_idx, bt_idx] .* tau_S;
                Q_n = (tau_0.*q0[s_idx] + tau_S.* r_sum[s_idx, h_idx, bt_idx])./tau_n;
                sigma_n = inv_sqrt(tau_n);
                
                //compute V by adding novelty bonus
                V_n = Q_n + eta[s_idx][h_idx] .* novelty[s_idx, h_idx, bt_idx];

                // Thompson sampling
                // Although the original code from Dubois & Hauser (2022) used "A matrix", repeating matrix computation for all bandit may make HMC slow.
                // Instead, manually compute choice probability for each bandit
                vector[3] sq_sigma = square(sigma_n);

                real m1_1 = V_n[1] - V_n[2];
                real m1_2 = V_n[1] - V_n[3];
                real c1_11 = sq_sigma[1]+sq_sigma[2];
                real c1_22 = sq_sigma[1]+sq_sigma[3];
                real c1_12 = sq_sigma[1];
                
                P_n_raw[1] = binormal_cdf( (m1_1 / sqrt(c1_11), m1_2 / sqrt(c1_22)) | c1_12 / sqrt(c1_11*c1_22));
                P_n_raw[1] = fmax(1e-12, P_n_raw[1]);
                
                real m2_1 = V_n[2] - V_n[1];
                real m2_2 = V_n[2] - V_n[3];
                real c2_11 = sq_sigma[2]+sq_sigma[1];
                real c2_22 = sq_sigma[2]+sq_sigma[3];
                real c2_12 = sq_sigma[2];
                
                P_n_raw[2] = binormal_cdf( (m2_1 / sqrt(c2_11), m2_2 / sqrt(c2_22)) | c2_12 / sqrt(c2_11*c2_22));
                P_n_raw[2] = fmax(1e-12, P_n_raw[2]);

                real m3_1 = V_n[3] - V_n[1];
                real m3_2 = V_n[3] - V_n[2];
                real c3_11 = sq_sigma[3] + sq_sigma[1];
                real c3_22 = sq_sigma[3] + sq_sigma[2];
                real c3_12 = sq_sigma[3];
                
                P_n_raw[3] = binormal_cdf( (m3_1 / sqrt(c3_11), m3_2 / sqrt(c3_22)) | c3_12 / sqrt(c3_11*c3_22));
                P_n_raw[3] = fmax(1e-12, P_n_raw[3]);

                P_n = P_n_raw/sum(P_n_raw);
                P_final = (1-epsilon[s_idx][h_idx])*P_n + epsilon[s_idx][h_idx]/3.0;
                log_lik[s_idx, h_idx, bt_idx] = categorical_lpmf(fst_chos[s_idx, h_idx, bt_idx] | P_final);
                y_pred[s_idx, h_idx, bt_idx] = categorical_rng(P_final);

            }

        }

    }

}
