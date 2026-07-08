#' @templateVar MODEL_FUNCTION ht3arm_ts_nsvf
#' @templateVar CONTRIBUTOR \href{https://github.com/comicvalentine}{Joonha Kim} <\email{tim0610@@snu.ac.kr}>
#' @templateVar TASK_NAME 3-armed Horizon Task (Maggie's Farm)
#' @templateVar TASK_CODE ht3arm
#' @templateVar MODEL_NAME Thompson Sampling (ts) + Novelty Seeking (ns) + Value-free Random Exploration (vf)
#' @templateVar MODEL_CODE ts_nsvf
#' @templateVar MODEL_CITE (Dubois et al., 2022)
#' @templateVar MODEL_TYPE Hierarchical
#' @templateVar DATA_COLUMNS "subjID", "blocktrial", "trial", "horizon", "is_choice", "sample", "outcome"
#' @templateVar PARAMETERS \code{q0} (prior mean (horizon-fixed)), \code{sgm0} (prior uncertainty (horizon-specific)), \code{epsilon} (value-free random exploration (horizon-specific)), \code{eta} (novelty bonus (horizon-specific))
#' @templateVar POSTPREDS "y_pred"
#' @templateVar LENGTH_DATA_COLUMNS 7
#' @templateVar DETAILS_DATA_1 \item{subjID}{A unique identifier for each subject in the data-set.}
#' @templateVar DETAILS_DATA_2 \item{blocktrial}{Identifier of each observation-choice sequence.}
#' @templateVar DETAILS_DATA_3 \item{trial}{Sequential trial index within each subject.}
#' @templateVar DETAILS_DATA_4 \item{horizon}{Identifier of the horizon condition: 0 = short, 1 = long.}
#' @templateVar DETAILS_DATA_5 \item{is_choice}{Indicates whether the participant chose or observed at that trial: 1 = choice, 0 = observation.}
#' @templateVar DETAILS_DATA_6 \item{sample}{Identifier of the sampled bandit: 1, 2, or 3.}
#' @templateVar DETAILS_DATA_7 \item{outcome}{Amount of reward received on that trial.}
#' @templateVar LENGTH_ADDITIONAL_ARGS 11
#' @templateVar ADDITIONAL_ARGS_1 \item{sgm_samp}{Sampling standard deviation used for mean-variance update during observation phase.}
#' @templateVar ADDITIONAL_ARGS_2 \item{mu_q0_mean}{Prior mean for the group-level prior mean.}
#' @templateVar ADDITIONAL_ARGS_3 \item{mu_q0_std}{Prior standard deviation for the group-level prior mean.}
#' @templateVar ADDITIONAL_ARGS_4 \item{q0_lower}{Lower bound for prior mean.}
#' @templateVar ADDITIONAL_ARGS_5 \item{q0_upper}{Upper bound for prior mean.}
#' @templateVar ADDITIONAL_ARGS_6 \item{sgm0_lower}{Lower bound for prior uncertainty.}
#' @templateVar ADDITIONAL_ARGS_7 \item{sgm0_upper}{Upper bound for prior uncertainty.}
#' @templateVar ADDITIONAL_ARGS_8 \item{eta_lower}{Lower bound for novelty bonus.}
#' @templateVar ADDITIONAL_ARGS_9 \item{eta_upper}{Upper bound for novelty bonus.}
#' @templateVar ADDITIONAL_ARGS_10 \item{epsilon_lower}{Lower bound for value-free random exploration.}
#' @templateVar ADDITIONAL_ARGS_11 \item{epsilon_upper}{Upper bound for value-free random exploration.}
#'
#' @template model-documentation
#'
#' @export
#' @include hBayesDM_model.R
#' @include preprocess_funcs.R

#' @references
#' Dubois, M., & Hauser, T. U. (2022). Value-free random exploration is linked to impulsivity. Nature Communications, 13(1), 4542.
#'


ht3arm_ts_nsvf <- hBayesDM_model(
  task_name       = "ht3arm",
  model_name      = "ts_nsvf",
  model_type      = "",
  data_columns    = c("subjID", "blocktrial", "trial", "horizon", "is_choice", "sample", "outcome"),
  parameters      = list(
    "q0" = c(1, 5, 10),
    "sgm0" = c(0.01, 1, 6),
    "epsilon" = c(0, 0.1, 0.5),
    "eta" = c(0, 2.5, 5)
  ),
  additional_args = list(
    'sgm_samp' = 0.8,
    'mu_q0_mean' = 5,
    'mu_q0_std' = 0.5,
    'q0_lower' = 1,
    'q0_upper' = 10,
    'sgm0_lower' = 0.01,
    'sgm0_upper' = 6,
    'eta_lower' = 0,
    'eta_upper' = 5,
    'epsilon_lower' = 0,
    'epsilon_upper' = 0.5
  ),
  regressors      = NULL,
  postpreds       = c("y_pred"),
  preprocess_func = ht3arm_preprocess_func)

# TODO: Remove once R VB initialization supports horizon-specific Stan arrays.
formals(ht3arm_ts_nsvf)$inits <- "random"