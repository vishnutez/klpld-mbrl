#!/usr/bin/env bash
set -euo pipefail

# ------------------------------------------------------------------------------
# Train one smoothness-regularizer arm, all seeds serially. No SLURM, so this
# runs unchanged locally, on a workstation, or in a Colab cell.
#
#   ARM=baseline ENV_NAME=dmc_walker_run SEEDS="0 1 2" ./run_arm.sh
#   ARM=gpld POST_LAM=0.25 ./run_arm.sh
#   ARM=fisher POST_LAM=0.125 FISHER_ESTIMATOR=score ./run_arm.sh
#   ARM=sn COEFF_OUT=60 ./run_arm.sh
#   DRY_RUN=1 ARM=vat ./run_arm.sh      # print the command, run nothing
#
# Exactly one arm is active per run; the code refuses configurations where two
# are set, or where the selector disagrees with the settings.
# ------------------------------------------------------------------------------

ARM="${ARM:-baseline}"          # baseline | gpld | fisher | sn | vat | noisec | noisei
ENV_NAME="${ENV_NAME:-dmc_walker_run}"
SEEDS="${SEEDS:-0 1 2 3 4}"
STEPS="${STEPS:-500000}"        # AGENT steps; env steps = STEPS * REPEAT
REPEAT="${REPEAT:-2}"
TRAIN_RATIO="${TRAIN_RATIO:-512}"
IMAG_LEN="${IMAG_LEN:-25}"
ENVS="${ENVS:-16}"
EVAL_ENVS="${EVAL_ENVS:-4}"
CONFIGS="${CONFIGS:-dmc_proprio size12m}"
SAVE_EVERY="${SAVE_EVERY:-100000}"   # AGENT steps; 0 disables checkpoints
KEEP_CKPTS="${KEEP_CKPTS:-0}"        # 0 keeps ALL checkpoints
LOGDIR_ROOT="${LOGDIR_ROOT:-./logdir/arms}"
PLATFORM="${PLATFORM:-cuda}"
COMPUTE_DTYPE="${COMPUTE_DTYPE:-bfloat16}"
PREALLOC="${PREALLOC:-True}"
DRY_RUN="${DRY_RUN:-0}"
EXTRA_ARGS="${EXTRA_ARGS:-}"     # appended verbatim to the dreamerv3.main command
WANDB="${WANDB:-0}"              # 1 = also log to wandb (WANDB_PROJECT, WANDB_ENTITY, ... from env)

# ---- shared penalty knobs ----------------------------------------------------
# Posterior head only is the protocol default: the published comparators are all
# prior_lam=0. These lambdas both WEIGHT the penalty and SELECT the head, so a
# head with lambda 0 is not regularized at all.
PRIOR_LAM="${PRIOR_LAM:-0.0}"
POST_LAM="${POST_LAM:-0.25}"
SAMPLE_FRAC="${SAMPLE_FRAC:-0.5}"
START_STEP="${START_STEP:-0}"
DECAY_TYPE="${DECAY_TYPE:-sqrt_time}"  # none|linear|exponential|cosine|step|sqrt_time
DECAY_STEPS="${DECAY_STEPS:-100000}"
MIN_LAM="${MIN_LAM:-0.001}"
DECAY_INTERVAL="${DECAY_INTERVAL:-5000}"
DECAY_FACTOR="${DECAY_FACTOR:-0.9}"

# ---- per-arm knobs -----------------------------------------------------------
GP_ROWS="${GP_ROWS:-32}"
GP_ROWS_RANDOM="${GP_ROWS_RANDOM:-False}"

FISHER_ESTIMATOR="${FISHER_ESTIMATOR:-score}"   # score | weighted | logit
FISHER_ROWS="${FISHER_ROWS:-32}"
FISHER_PROBES="${FISHER_PROBES:-1}"
FISHER_WEIGHT_GRAD="${FISHER_WEIGHT_GRAD:-True}"  # weighted only

VAT_EPS="${VAT_EPS:-0.1}"
VAT_MODE="${VAT_MODE:-finite_diff}"
VAT_XI="${VAT_XI:-3.0}"                # multiplier on eps, see xi_mode
VAT_XI_MODE="${VAT_XI_MODE:-relative_to_eps}"
POWER_ITERS="${POWER_ITERS:-1}"

NOISE_SIGMA="${NOISE_SIGMA:-0.1}"
NOISE_SIGMA_MODE="${NOISE_SIGMA_MODE:-relative}"
NOISE_PRIOR="${NOISE_PRIOR:-False}"
NOISE_POST="${NOISE_POST:-True}"

COEFF_OUT="${COEFF_OUT:-60.0}"
COEFF="${COEFF:-0.0}"
ALLOW_HIDDEN_ONLY="${ALLOW_HIDDEN_ONLY:-False}"
PROJECT="${PROJECT:-True}"
SN_ITERS="${SN_ITERS:-32}"
CLIP_NORM_SCALE="${CLIP_NORM_SCALE:-True}"
NORM_SCALE_LO="${NORM_SCALE_LO:-0.0}"
SN_PRIOR="${SN_PRIOR:-False}"
SN_POST="${SN_POST:-True}"

decay_args() {   # shared by every lambda-based arm
  local P="$1"
  case "$DECAY_TYPE" in
    none)                     echo "${P}.decay none" ;;
    linear|exponential|cosine) echo "${P}.decay ${DECAY_TYPE} ${P}.decay_steps ${DECAY_STEPS} ${P}.min_lam ${MIN_LAM}" ;;
    step)                     echo "${P}.decay step ${P}.decay_interval ${DECAY_INTERVAL} ${P}.decay_factor ${DECAY_FACTOR} ${P}.min_lam ${MIN_LAM}" ;;
    sqrt_time)                echo "${P}.decay sqrt_time ${P}.min_lam ${MIN_LAM}" ;;
    *) echo "Invalid DECAY_TYPE=${DECAY_TYPE}" >&2; exit 1 ;;
  esac
}

case "$ARM" in
  baseline)
    SUFFIX="baseline"
    ARM_ARGS="--agent.dyn.rssm.reg.typ none"
    ;;
  gpld)
    P="--agent.dyn.rssm.gp"
    SUFFIX="gpld_prior${PRIOR_LAM}_post${POST_LAM}_rows${GP_ROWS}_${DECAY_TYPE}"
    ARM_ARGS="--agent.dyn.rssm.reg.typ gp \
      ${P}.prior_lam ${PRIOR_LAM} ${P}.post_lam ${POST_LAM} \
      ${P}.sample_frac ${SAMPLE_FRAC} ${P}.gp_rows ${GP_ROWS} \
      ${P}.gp_rows_random ${GP_ROWS_RANDOM} ${P}.start_step ${START_STEP} \
      $(decay_args "$P")"
    ;;
  fisher)
    P="--agent.dyn.rssm.fisher"
    SUFFIX="fisher_${FISHER_ESTIMATOR}_prior${PRIOR_LAM}_post${POST_LAM}_rows${FISHER_ROWS}_${DECAY_TYPE}"
    ARM_ARGS="--agent.dyn.rssm.reg.typ fisher \
      ${P}.prior_lam ${PRIOR_LAM} ${P}.post_lam ${POST_LAM} \
      ${P}.sample_frac ${SAMPLE_FRAC} ${P}.estimator ${FISHER_ESTIMATOR} \
      ${P}.rows ${FISHER_ROWS} ${P}.probes ${FISHER_PROBES} \
      ${P}.weight_grad ${FISHER_WEIGHT_GRAD} ${P}.start_step ${START_STEP} \
      $(decay_args "$P")"
    ;;
  vat)
    P="--agent.dyn.rssm.vat"
    SUFFIX="vat_prior${PRIOR_LAM}_post${POST_LAM}_eps${VAT_EPS}_xi${VAT_XI}_${DECAY_TYPE}"
    ARM_ARGS="--agent.dyn.rssm.reg.typ vat \
      ${P}.prior_lam ${PRIOR_LAM} ${P}.post_lam ${POST_LAM} \
      ${P}.eps ${VAT_EPS} ${P}.eps_mode relative ${P}.mode ${VAT_MODE} \
      ${P}.xi ${VAT_XI} ${P}.xi_mode ${VAT_XI_MODE} \
      ${P}.power_iters ${POWER_ITERS} ${P}.sample_frac ${SAMPLE_FRAC} \
      ${P}.start_step ${START_STEP} $(decay_args "$P")"
    ;;
  noisec)
    P="--agent.dyn.rssm.noise"
    SUFFIX="noisec_prior${PRIOR_LAM}_post${POST_LAM}_sigma${NOISE_SIGMA}_${DECAY_TYPE}"
    ARM_ARGS="--agent.dyn.rssm.reg.typ noise ${P}.mode consistency \
      ${P}.prior_lam ${PRIOR_LAM} ${P}.post_lam ${POST_LAM} \
      ${P}.sigma ${NOISE_SIGMA} ${P}.sigma_mode ${NOISE_SIGMA_MODE} \
      ${P}.sample_frac ${SAMPLE_FRAC} ${P}.start_step ${START_STEP} \
      $(decay_args "$P")"
    ;;
  noisei)
    P="--agent.dyn.rssm.noise"
    SUFFIX="noisei_sigma${NOISE_SIGMA}_prior${NOISE_PRIOR}_post${NOISE_POST}"
    # Injection perturbs the forward pass, so it has no lambda and no schedule.
    ARM_ARGS="--agent.dyn.rssm.reg.typ noise ${P}.mode injection \
      ${P}.sigma ${NOISE_SIGMA} ${P}.sigma_mode ${NOISE_SIGMA_MODE} \
      ${P}.prior ${NOISE_PRIOR} ${P}.post ${NOISE_POST}"
    ;;
  sn)
    P="--agent.dyn.rssm.sn"
    [[ "$PROJECT" == "True" ]] && PTAG="proj" || PTAG="miyato"
    SUFFIX="sn_co${COEFF_OUT}_c${COEFF}_${PTAG}_it${SN_ITERS}"
    # SN is a reparameterization: no lambda, no schedule.
    ARM_ARGS="--agent.dyn.rssm.reg.typ sn \
      ${P}.coeff_out ${COEFF_OUT} ${P}.coeff ${COEFF} \
      ${P}.allow_hidden_only ${ALLOW_HIDDEN_ONLY} ${P}.project ${PROJECT} \
      ${P}.iters ${SN_ITERS} ${P}.clip_norm_scale ${CLIP_NORM_SCALE} \
      ${P}.norm_scale_lo ${NORM_SCALE_LO} \
      ${P}.prior ${SN_PRIOR} ${P}.post ${SN_POST}"
    ;;
  *)
    echo "Unknown ARM=${ARM}. Use: baseline | gpld | fisher | sn | vat | noisec | noisei" >&2
    exit 1
    ;;
esac

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"

echo "========================================"
echo "Arm    : ${ARM}"
echo "Task   : ${ENV_NAME}"
echo "Seeds  : ${SEEDS}"
echo "Steps  : ${STEPS} agent steps ($((STEPS * REPEAT)) env steps)"
echo "Suffix : ${SUFFIX}"
echo "Logdir : ${LOGDIR_ROOT}"
echo "========================================"

mkdir -p "$LOGDIR_ROOT"

LOGGER_ARGS=""
if [[ "$WANDB" == "1" ]]; then LOGGER_ARGS="--logger.outputs jsonl,scope,wandb"; fi

for seed in $SEEDS; do
  echo "=== ${ARM} | ${ENV_NAME} | seed ${seed} ==="
  export PYTHONHASHSEED="${seed}"
  CMD=(python -m dreamerv3.main
    --logdir "${LOGDIR_ROOT}/{timestamp}_${ENV_NAME}_${SUFFIX}_h${IMAG_LEN}_seed${seed}_tr${TRAIN_RATIO}"
    --script train_eval
    --configs ${CONFIGS}
    --task "${ENV_NAME}"
    --agent.imag_length "${IMAG_LEN}"
    --run.envs "${ENVS}"
    --run.eval_envs "${EVAL_ENVS}"
    --run.steps "${STEPS}"
    --run.train_ratio "${TRAIN_RATIO}"
    --run.save_on_eval False
    --run.save_every_steps "${SAVE_EVERY}"
    --run.keep_checkpoints "${KEEP_CKPTS}"
    --env.dmc.repeat "${REPEAT}"
    --seed "${seed}"
    --jax.platform "${PLATFORM}"
    --jax.compute_dtype "${COMPUTE_DTYPE}"
    --jax.prealloc "${PREALLOC}"
    ${ARM_ARGS}
    ${LOGGER_ARGS}
    ${EXTRA_ARGS})
  if [[ "$DRY_RUN" == "1" ]]; then
    printf '%q ' "${CMD[@]}"; echo; continue
  fi
  "${CMD[@]}"
done

echo "All seeds completed: ${SUFFIX}"
