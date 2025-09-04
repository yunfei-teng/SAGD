#!/usr/bin/env bash
set -euo pipefail

# -------- Required Info --------
num_groups=${num_groups:-1}

if [[ "${num_groups}" -eq 1 ]]; then
  cur_group=0
  my_ip="$(hostname -I | awk '{print $1}')"
  ip_addr="${my_ip}"
else
  cur_group="${1:-0}"             # allow passing cur_group as $1
  ip_addr="${ip_addr:-master_ip_address}"
fi

DATE="$(date +%Y-%m-%d)"
datadir="${datadir:-./dataset}"

# Ensure we clean up child procs on exit
cleanup() {
  pkill -9 -f "python .*./codes/main.py" || true
}
trap cleanup EXIT

# -------- Helpers --------

# run_main: common wrapper around python invocation
# Args:
#   $1  dist_optimizer
#   $2  l_comm
#   $3  g_comm
#   $4  dataset
#   $5  model
#   $6  batch_size
#   $7  lr
#   $8  m (momentum)
#   $9  minutes
#   $10 epochs
#   $11 exp_name
#   ... extra args (as: --flag value ...)
run_main() {
  local dist_op="$1"; shift
  local l_comm="$1"; shift
  local g_comm="$1"; shift
  local dataset="$1"; shift
  local model="$1"; shift
  local batch_size="$1"; shift
  local lr="$1"; shift
  local mom="$1"; shift
  local minutes="$1"; shift
  local epochs="$1"; shift
  local exp_name="$1"; shift
  local check_dir="one_results/${dataset}-${model}-w${num_groups}-${cur_group}-${DATE}"

  echo "STARTING ${dist_op} | lr=${lr} | comm=${g_comm} | model=${model} | dataset=${dataset}"
  python ./codes/main.py \
    --distributed \
    --dist_optimizer "${dist_op}" \
    --l_comm "${l_comm}" \
    --g_comm "${g_comm}" \
    --datadir "${datadir}" \
    --dataset "${dataset}" \
    --model "${model}" \
    --batch_size "${batch_size}" \
    --lr "${lr}" \
    --mom "${mom}" \
    --dist_ip "${ip_addr}" \
    --dist_port 2432 \
    --num_groups "${num_groups}" \
    --cur_group "${cur_group}" \
    --exp_name "${exp_name}" \
    --checkpoints_dir "${check_dir}" \
    --minutes "${minutes}" \
    --epochs "${epochs}" \
    --use_epochs \
    "$@"

  echo "FINISHED ${dist_op} | lr=${lr} | comm=${g_comm}"
  wait
}

# doubles a floating number using bc (more portable than awk BEGIN blocks)
double_minutes() {
  awk -v m="$1" 'BEGIN { printf "%.10g", m * 2.0 }'
}

# -------- Experiment Sweep --------

for exp in 0 1 2 3 4 5 6 7 8; do
  for batch_size in 128; do

    # Set hyperparameters based on exp
    case "${exp}" in
      0)  lr=0.02; m=0.9; epochs=150; minutes=2.5;   dataset='SVHN';     model='cnn5';;
      1)  lr=0.2;  m=0.9; epochs=150; minutes=2.5;   dataset='SVHN';     model='resnet18';;
      2)  lr=0.2;  m=0.9; epochs=150; minutes=6.5;   dataset='cifar';    model='resnet20';  cp=0.9;;
      3)  lr=0.2;  m=0.9; epochs=150; minutes=16.5;  dataset='cifar';    model='wrn16x10'; cp=0.1;;
      4)  lr=0.2;  m=0.9; epochs=150; minutes=6.5;   dataset='cifar';    model='vgg16';    cp=0.9;;
      5)  lr=0.2;  m=0.9; epochs=150; minutes=7.5;   dataset='cifar100'; model='resnet34'; cp=0.1;;
      6)  lr=0.2;  m=0.9; epochs=150; minutes=18.5;  dataset='cifar100'; model='wrn28x10'; cp=0.1;;
      7)  lr=0.2;  m=0.9; epochs=150; minutes=30.5;  dataset='cifar100'; model='wrn40x10'; cp=0.1;;
      8)  lr=0.2;  m=0.9; epochs=100; minutes=1000.5;dataset='ImageNet'; model='resnet50'; cp=0.9;;
      *)  echo "Unknown exp ${exp}"; exit 1;;
    esac

    # Kill any straggler python processes from prior runs (non-fatal)
    pkill -9 -f "python .*./codes/main.py" || true

    # --- LSAM ---
    {
      dist_op='LSAM'
      scaled_minutes="$(double_minutes "${minutes}")"   # LSAM scales runtime minutes by 2×
      for g_comm in 16; do
        l_comm="${g_comm}"
        avg_size="${l_comm}"
        for cp in 0.1 0.2 0.5 0.9; do
          # Fixed knobs per your script
          sp=0.0; mu=0.0; la=0.0; c2="${cp}"; p2="${cp}"; division='model'
          exp_name="${dist_op}-${division}-lr-${lr}-comm-${g_comm}-c2-${c2}-p2-${p2}-mu-${mu}-la-${la}-sp-${sp}-m-${m}-b-${batch_size}-V12"
          run_main "${dist_op}" "${l_comm}" "${g_comm}" "${dataset}" "${model}" "${batch_size}" "${lr}" "${m}" "${scaled_minutes}" "${epochs}" "${exp_name}" \
            --p2 "${p2}" --c2 "${c2}" --sp "${sp}" --division "${division}" \
            --space_la "${la}" --time_la "${la}" --space_mu "${mu}" --time_mu "${mu}" \
            --train_batch_size 4096
        done
      done
    }

    # --- ESGD ---
    {
      dist_op='ESGD'
      for g_comm in 16; do
        l_comm="${g_comm}"
        c1=0.0; p1=0.0; p2=0.0; c2=0.43
        exp_name="${dist_op}-lr-${lr}-comm-${g_comm}-c2-${c2}-m-${m}-b-${batch_size}-V12"
        run_main "${dist_op}" "${l_comm}" "${g_comm}" "${dataset}" "${model}" "${batch_size}" "${lr}" "${m}" "${minutes}" "${epochs}" "${exp_name}" \
          --c1 "${c1}" --c2 "${c2}" --p1 "${p1}" --p2 "${p2}" \
          --train_batch_size 4096
      done
    }

    # --- LSGD ---
    {
      dist_op='LSGD'
      for g_comm in 16; do
        l_comm="${g_comm}"
        avg_size="${l_comm}"
        c1=0.1; c2=0.1; p1=0.1; p2=0.1
        exp_name="${dist_op}-lr-${lr}-l_comm-${l_comm}-g_comm-${g_comm}-c-${c1}-p-${p1}-a-${avg_size}-m-${m}-b-${batch_size}-V12"
        run_main "${dist_op}" "${l_comm}" "${g_comm}" "${dataset}" "${model}" "${batch_size}" "${lr}" "${m}" "${minutes}" "${epochs}" "${exp_name}" \
          --c1 "${c1}" --c2 "${c2}" --p1 "${p1}" --p2 "${p2}" --avg_size "${avg_size}" \
          --train_batch_size 4096
      done
    }

    # --- DataParallel SAM ---
    {
      dist_op='DataParallelSAM'
      l_comm=1
      g_comm=1
      exp_name="${dist_op}-lr-${lr}-m-${m}-b-${batch_size}-V12"
      run_main "${dist_op}" "${l_comm}" "${g_comm}" "${dataset}" "${model}" "${batch_size}" "${lr}" "${m}" "${minutes}" "${epochs}" "${exp_name}" \
        --l_comm "${l_comm}" --g_comm "${g_comm}"
    }

    # --- DataParallel SGD ---
    {
      dist_op='DataParallel'
      l_comm=1
      g_comm=1
      exp_name="${dist_op}-lr-${lr}-m-${m}-b-${batch_size}-V12"
      run_main "${dist_op}" "${l_comm}" "${g_comm}" "${dataset}" "${model}" "${batch_size}" "${lr}" "${m}" "${minutes}" "${epochs}" "${exp_name}" \
        --l_comm "${l_comm}" --g_comm "${g_comm}"
    }
  done
done

echo "All done..."
exit 0